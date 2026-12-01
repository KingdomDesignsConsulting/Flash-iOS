#!/usr/bin/env python3
"""Actual-model qualification only; explicit exclusive window and fixture approval.
Never installs production. Run only against a fresh private staged installation.
"""
import argparse,fcntl,hashlib,json,os,shutil,pathlib,signal,socket,sqlite3,subprocess,sys,threading,time,urllib.request,urllib.error,uuid
from service_journal import require,atomic_json
from persistent_service import require_port_free
from supervise_qualified_serve import LOCK
P=pathlib.Path

def validate_resource_resume(previous,policy,current_state,current_count,memory_ready):
 require(memory_ready,'new explicit memory-ready confirmation required')
 require(previous.get('installation')==policy['installation'] and previous.get('native_binary_sha256')==policy['binary_sha256'] and previous.get('native_source')==policy['native_source'],'resume installation/native identity mismatch')
 require(previous.get('status')=='FAIL_OR_BLOCKED' and not previous.get('cases') and 'REAL_RESOURCE_FAILURE' in previous.get('error',''),'resume only initial resource refusal; do not repeat passed groups')
 require(not previous.get('cleanup_error') and current_state=='FAULTED' and current_count==len(previous.get('launch_reservations',[])),'resume state/count/cleanup mismatch')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--runtime',type=P,required=True);ap.add_argument('--root',type=P,required=True);ap.add_argument('--out',type=P,required=True);ap.add_argument('--operator-exclusive-model',action='store_true',required=True);ap.add_argument('--approve-isolated-fixture',action='store_true',required=True);ap.add_argument('--resume-resource-report',type=P);ap.add_argument('--resume-after-checkpoint-report',type=P);ap.add_argument('--resume-after-telemetry-report',type=P);ap.add_argument('--operator-memory-ready',action='store_true');a=ap.parse_args();os.umask(0o077);a.out.mkdir(parents=True,mode=0o700,exist_ok=False)
 require(a.operator_exclusive_model and a.approve_isolated_fixture,'explicit isolated qualification authorization required')
 policy_path=a.root/'qualification-policy.approved.json';policy=json.loads((a.root/'qualification-policy.unapproved.json').read_text());require(policy['port']==11251,'isolated port only')
 cli_path=a.runtime/'tools/persistent_service.py';env=dict(PATH='/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin',HOME=str(P.home()),LANG='en_US.UTF-8',PYTHONPYCACHEPREFIX=str(a.root/'pycache'));report={'status':'INCOMPLETE','production_access':False,'cases':[],'started':time.time(),'native_source':policy['native_source'],'native_binary_sha256':policy['binary_sha256'],'probe_sha256':policy['probe_sha256'],'coordinator_source':policy['coordinator_source'],'installation':policy['installation'],'driver_sha256':hashlib.sha256(P(__file__).read_bytes()).hexdigest()};owned=[];label=None;prior_results={str(f.resolve()) for f in (a.root/'runs').glob('*/generation-*/result.json')} if (a.resume_resource_report or a.resume_after_checkpoint_report or a.resume_after_telemetry_report) else set()
 def save():atomic_json(a.out/'result.json',report)
 def record(name,**v):report['cases'].append(dict(case=name,status='PASS',at=time.time(),**v));save();print('PASS',name,flush=True)
 def sql(query,args=()):
  c=sqlite3.connect((a.root/'journal.sqlite3').as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
  try:return [dict(x) for x in c.execute(query,args)]
  finally:c.close()
 def count():return sql('SELECT count(*) AS n FROM launches')[0]['n']
 def state():return sql('SELECT state FROM meta')[0]['state']
 def command(cmd,*extra):return ['/usr/bin/python3','-E','-s',str(cli_path),'--root',str(a.root),'--policy',str(policy_path),cmd,*extra]
 def cli(cmd,*extra,expected=0,timeout=300):
  r=subprocess.run(command(cmd,*extra),env=env,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=timeout)
  with (a.out/'commands.jsonl').open('a') as f:f.write(json.dumps(dict(command=cmd,args=extra,exit=r.returncode,stdout=r.stdout,stderr=r.stderr))+'\n')
  require(r.returncode==expected,'CLI failed '+cmd+': '+r.stdout[-1000:]);return json.loads(r.stdout)
 def spawn(name,generations=1):
  log=(a.out/(name+'.log')).open('x');p=subprocess.Popen(command('start','--foreground','--qualification-generations',str(generations)),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();owned.append(p);return p
 def wait(predicate,timeout=240):
  end=time.monotonic()+timeout
  while not predicate():
   require(time.monotonic()<end,'qualification wait timeout');time.sleep(.2)
 def status():return cli('status',timeout=15)
 def ready(p=None):
  value={}
  def check():
   if p is not None:require(p.poll() is None,'coordinator stopped before ready')
   value.update(status());return value.get('ready') is True and value.get('ownership_verified') is True
  wait(check);return value
 def wait_interval():
  rows=sql('SELECT max(wall) AS last FROM launches');last=rows[0]['last']
  if last:wait(lambda:time.time()>=last+policy['minimum_interval']+.1,120)
 def require_free():
  require_port_free(11251)
  fd=os.open(LOCK,os.O_RDWR|os.O_NOFOLLOW)
  try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  finally:os.close(fd)
 def acknowledge(note):
  before=count();cli('acknowledge-fault','--note',note);require(count()==before and state()=='STOPPED','ack reset allowance or launched');require_free();record('ack_without_launch',launches=before)
 def post(body):
  opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));req=urllib.request.Request('http://127.0.0.1:11251/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
  try:
   with opener.open(req,timeout=150) as f:return f.status,json.load(f)
  except urllib.error.HTTPError as e:return e.code,json.load(e)
 def stream(seen,result):
  body=dict(model='qwen3.5',messages=[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':'Count from 1 to 1000, one number per line. Do not stop early.'}],max_tokens=512,temperature=0,reasoning_effort='off',stream=True,stream_options={'include_usage':True},session_id='persistent-qualification-stream',flash_session_create=True)
  events=[]
  try:
   opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));req=urllib.request.Request('http://127.0.0.1:11251/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
   with opener.open(req,timeout=150) as f:
    for line in f:
     if not line.startswith(b'data:'):continue
     raw=line[5:].strip()
     if raw==b'[DONE]':events.append('DONE');result['done_at']=time.time();break
     event=json.loads(raw);events.append(event)
     if any(c.get('delta',{}).get('content') or c.get('delta',{}).get('reasoning_content') for c in event.get('choices',[])) and not seen.is_set():result['first_delta_at']=time.time();seen.set()
   result['events']=events;result['done']=bool(events and events[-1]=='DONE')
  except Exception as e:result.update(error=str(e),events=events,done=False)
 def forbid_resource_retry():
  for f in (a.root/'runs').glob('*/generation-*/result.json'):
   if str(f.resolve()) in prior_results:continue
   r=json.loads(f.read_text());require(r.get('stop_reason') not in ('host_reserve','process_rss'),'REAL_RESOURCE_FAILURE; operator memory-ready confirmation required')
 try:
  require(sum(bool(v) for v in (a.resume_resource_report,a.resume_after_checkpoint_report,a.resume_after_telemetry_report))<=1,'select one resume phase')
  if a.resume_after_telemetry_report:
   previous=json.loads(a.resume_after_telemetry_report.read_text());require(previous['installation']==policy['installation'] and previous['native_binary_sha256']==policy['binary_sha256'],'telemetry resume identity')
   require(previous['status']=='FAIL_OR_BLOCKED' and not previous.get('cleanup_error') and count()==len(previous['launch_reservations']) and state() in ('STOPPED','FAULTED'),'telemetry resume accounting/cleanup')
   require([c['case'] for c in previous['cases']]==['ack_without_launch','four_generations_three_automatic_renewals_and_stream','stale_session_and_full_history','coordinator_crash_restart_blocks','ack_without_launch','persistent_fault_telemetry','ack_without_launch'],'telemetry resume phase mismatch')
   require(json.loads((a.root/'fault.blocked').read_text())['reason']=='database is locked','unexpected pending journal fault')
   report['resume']={'prior_report_sha256':hashlib.sha256(a.resume_after_telemetry_report.read_bytes()).hexdigest(),'charged_reservations_retained':count(),'completed_A_B_C_telemetry_not_repeated':True};require_free()
  elif a.resume_after_checkpoint_report:
   previous=json.loads(a.resume_after_checkpoint_report.read_text());require(previous['installation']==policy['installation'] and previous['native_binary_sha256']==policy['binary_sha256'],'checkpoint resume identity')
   require(previous['status']=='FAIL_OR_BLOCKED' and previous.get('cleanup_error') in (None,'[Errno 48] Address already in use') and all(r.get('reaped')==1 for r in previous['launch_reservations']) and state()=='FAULTED' and count()==len(previous['launch_reservations']),'checkpoint resume accounting/cleanup')
   require([c['case'] for c in previous['cases']]==['resource_fault_survives_coordinator_restart','ack_without_launch','relocated_checkpoint_rejected_and_naturally_rebuilt'] and 'Address already in use' in previous['error'],'checkpoint resume phase mismatch')
   require(sql('SELECT reason FROM faults ORDER BY id DESC LIMIT 1')[0]['reason']=='checkpoint restore/reuse failed','unexpected pending fault')
   report['resume']={'prior_report_sha256':hashlib.sha256(a.resume_after_checkpoint_report.read_bytes()).hexdigest(),'charged_reservations_retained':count(),'completed_checkpoint_stage_not_repeated':True};require_free()
  elif a.resume_resource_report:
   previous=json.loads(a.resume_resource_report.read_text());validate_resource_resume(previous,policy,state(),count(),a.operator_memory_ready)
   report['resume']={'prior_report_sha256':hashlib.sha256(a.resume_resource_report.read_bytes()).hexdigest(),'charged_reservations_retained':count(),'historical_run_evidence':{f:hashlib.sha256(P(f).read_bytes()).hexdigest() for f in prior_results}}
   require_free()
  else:require(count()==0 and state()=='STOPPED','fresh journal required; never reset an earlier attempt')
  # Metadata-only production listener check, never a production HTTP request.
  r=subprocess.run(['lsof','-nP','-iTCP:11241','-sTCP:LISTEN'],capture_output=True,text=True);require(not r.stdout.strip(),'production listener exists; exclusive window not established')
  if policy_path.exists():shutil.copy2(policy_path,a.out/'prior-qualification-approval.json')
  policy.update(approved=True,valid_from=time.time()-1,valid_until=time.time()+7190,renew_seconds=60,minimum_interval=60,max_launches=30,rolling_seconds=7200,rolling_launches=30,qualification_faults=['telemetry','child-exit']);atomic_json(policy_path,policy);report['policy_sha256']=hashlib.sha256(policy_path.read_bytes()).hexdigest()
  cli('check')
  if a.resume_resource_report:
   charged=count();blocked=spawn('resource-fault-restart-refusal');blocked.wait(timeout=30);require(blocked.returncode==3 and count()==charged,'durable resource fault cleared or count reset');record('resource_fault_survives_coordinator_restart',launches=charged);acknowledge('Qualification owner confirmed new memory-ready window and verified owned resource-stop cleanup')
  if not a.resume_after_telemetry_report:
   if not a.resume_after_checkpoint_report:
    seed=spawn('relocation-seed');seed.wait(timeout=240);forbid_resource_retry();require(seed.returncode==3 and state()=='FAULTED','relocation must refuse old checkpoint naturally')
    faults=sql('SELECT * FROM faults');require('checkpoint restore/reuse failed' in faults[-1]['reason'],'unexpected seed failure');record('relocated_checkpoint_rejected_and_naturally_rebuilt')
   acknowledge('Qualification owner reviewed expected relocation rebuild and verified no orphan');wait_interval()
   before=count();steady=spawn('four-generations',4);first=ready(steady);target=first['expected_renewal_time'];wait(lambda:time.time()>=target-5,180)
   seen=threading.Event();stream_result={};reader=threading.Thread(target=stream,args=(seen,stream_result));reader.start();require(seen.wait(150),'no stream delta');reader.join(150);require(not reader.is_alive() and stream_result.get('done'),'scheduled renewal interrupted SSE')
   finish=[c.get('finish_reason') for e in stream_result['events'] if isinstance(e,dict) for c in e.get('choices',[]) if c.get('finish_reason')];usage=[e['usage'] for e in stream_result['events'] if isinstance(e,dict) and e.get('usage')];require(finish and usage,'stream finish/usage missing');atomic_json(a.out/'steady-stream.json',stream_result)
   current=ready(steady);wait(lambda:status().get('generation')!=first['generation'],180);current=ready(steady)
   req=json.loads(P(policy['assets']['ready_request']['path']).read_text());code,_=post(dict(req,session_id='persistent-qualification-stream',flash_session_create=False,messages=[{'role':'user','content':'Continue.'}]));require(code==409,'old session survived renewal');code,_=post(dict(req,session_id='resubmit-'+uuid.uuid4().hex,flash_session_create=True));require(code==200,'full history resubmission failed')
   steady.wait(timeout=600);forbid_resource_retry();require(steady.returncode==0 and count()==before+4 and state()=='STOPPED','three renewals failed');require_free();record('four_generations_three_automatic_renewals_and_stream',launches=count(),first_generation=first['generation'],stream_usage=usage[-1]);record('stale_session_and_full_history')
   # Deliberately kill only our Popen coordinator; worker must release its own child.
   wait_interval();crash=spawn('coordinator-crash',1);ready(crash);n=count();crash.kill();crash.wait();wait(lambda:all(json.loads(f.read_text()).get('ended') for f in (a.root/'runs').glob('*/generation-*/result.json')),30);require_free()
   blocked=spawn('restart-after-crash',1);blocked.wait(timeout=30);require(blocked.returncode==3 and count()==n,'crash restarted or reset count');record('coordinator_crash_restart_blocks',launches=n);acknowledge('Qualification owner reviewed coordinator crash and independently verified port and model lock')
  else:acknowledge('Qualification owner reviewed bounded SQLite initialization repair and verified no orphan or new launch')
  for kind in (['child-exit'] if a.resume_after_telemetry_report else ['telemetry','child-exit']):
   wait_interval();p=spawn('fault-'+kind,1);ready(p);n=count();seen=threading.Event();observed={};reader=threading.Thread(target=stream,args=(seen,observed));reader.start();require(seen.wait(150),'no admitted request for fault');cli('qualify-fault','--fault-kind',kind);p.wait(timeout=60);reader.join(30);forbid_resource_retry();require(p.returncode==3 and state()=='FAULTED' and not observed.get('done'),'fault falsely completed/restarted');require_free();blocked=spawn('fault-restart-'+kind,1);blocked.wait(timeout=30);require(blocked.returncode==3 and count()==n,'durable fault cleared or reservation reset');record('persistent_fault_'+kind,launches=n);acknowledge('Qualification owner reviewed controlled '+kind+' fault and verified resources and ownership')
  # Manager phase uses a longer test renewal interval so manual restart is distinct.
  policy['renew_seconds']=180;atomic_json(policy_path,policy);wait_interval();enabled=cli('enable','--bootstrap-qualification');label=enabled['label'];ready();record('isolated_launchagent_enable_start_status_logs',logs=cli('logs')['events'][:2]);cli('disable');require(status()['ownership_verified'],'disable stopped active model');cli('enable')
  wait_interval();manager_before=status()['generation']
  # Proven accepted incomplete HTTP body; never complete a valid inference request.
  raw=socket.create_connection(('127.0.0.1',11251),timeout=5);raw.settimeout(40);raw.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1000\r\n\r\n{');port=raw.getsockname()[1];pid=status()['owned_model_identity'][0]
  wait(lambda:(':'+str(port)) in subprocess.run(['lsof','-nP','-a','-p',str(pid),'-iTCP','-sTCP:ESTABLISHED'],capture_output=True,text=True).stdout,5)
  restarted={}
  def restart():
   try:restarted['status']=cli('restart',timeout=240)
   except Exception as e:restarted['error']=str(e)
  began=time.time();thread=threading.Thread(target=restart);thread.start();response=raw.recv(4096);raw.close();thread.join(240);require(not thread.is_alive() and 'error' not in restarted and b'408' in response,'partial-body drain did not complete safely');require(restarted['status']['generation']!=manager_before,'manager restart failed');record('accepted_incomplete_body_deadline_and_manager_restart',elapsed=time.time()-began)
  cli('stop',timeout=240);require_free();wait_interval();cli('start',timeout=240);ready();cli('stop',timeout=240);cli('disable');require_free();record('manager_stop_start_disable')
  report['status']='PASS_PERSISTENT_ISOLATED_QUALIFICATION';save()
 except BaseException as e:report.update(status='FAIL_OR_BLOCKED',error=str(e));save();raise
 finally:
  # Never repeat a launch here. Cleanup only this owned qualification service.
  try:
   active=any(p.poll() is None for p in owned)
   if active or label:
    try:cli('stop',timeout=90)
    except Exception:
     try:cli('stop','--emergency',timeout=30)
     except Exception:pass
   for p in owned:
    if p.poll() is None:p.wait(timeout=60)
   if label:subprocess.run(['launchctl','bootout','gui/'+str(os.getuid())+'/'+label],capture_output=True,text=True)
   require_free()
  except Exception as e:report.update(status='FAIL_OR_BLOCKED',cleanup_error=str(e))
  try:
   report['launch_reservations']=sql('SELECT * FROM launches ORDER BY id');report['fault_records']=sql('SELECT * FROM faults ORDER BY id');report['events']=sql('SELECT wall,kind,payload FROM events ORDER BY id')
  except Exception as e:report['journal_evidence_error']=str(e)
  report['ended']=time.time();save()
 print(report['status'],flush=True)
if __name__=='__main__':main()
