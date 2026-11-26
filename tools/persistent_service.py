#!/usr/bin/env python3
"""Persistent isolated coordinator. Production installation remains RN-12 gated."""
import argparse,contextlib,fcntl,json,os,pathlib,plistlib,queue,signal,socket,sqlite3,sys,threading,time,uuid
from service_journal import Journal,ServiceFault,require,private_dir,atomic_json
from service_policy import load,verify,template,BINARY,SOURCE
from supervised_renewal import coordinator_lock,owned_json
P=pathlib.Path
VERSION='persistent-service-0.1'
DEFAULT=P.home()/'Library/Application Support/Flash-iOS/Service'

def local_root(root):
 root=private_dir(root);resolved=root.resolve()
 require(resolved.is_relative_to(P.home()/'Library/Application Support/Flash-iOS'),'service state must be under local user Application Support/Flash-iOS')
 require(not any(resolved==x or resolved.is_relative_to(x) for x in [P('/private/tmp'),P('/tmp'),P(__file__).resolve().parents[1]]),'operational state cannot live in tmp/source tree')
 require('My Drive' not in str(resolved) and 'GoogleDrive' not in str(resolved),'operational state must be local, not Drive')
 return root

def control(root,command,**fields):
 private_dir(root)
 with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
  s.settimeout(5);s.connect(str(root/'control.sock'));s.sendall((json.dumps(dict(command=command,**fields))+'\n').encode());f=s.makefile('rb');raw=f.readline(65537);require(len(raw)<=65536 and raw.endswith(b'\n'),'partial control response');return json.loads(raw)
def wait_for_change(root,previous=None,stopping=False,timeout=21620):
 end=time.monotonic()+timeout
 while time.monotonic()<end:
  try:result=control(root,'status')
  except (OSError,ServiceFault):result=readonly(root)
  if stopping and result.get('state')=='STOPPED':return result
  if result.get('state') in ('FAULTED','BLOCKED'):raise ServiceFault('control operation faulted: '+str(result.get('fault_reason',result.get('state'))))
  if not stopping and result.get('ready') and result.get('generation')!=previous:return result
  time.sleep(.2)
 raise ServiceFault('control operation deadline; inspect ownership, do not signal saved PID')

class Control:
 def __init__(self,root,status,commands):self.root=root;self.status=status;self.commands=commands;self.closed=threading.Event();self.path=root/'control.sock';self.s=None
 def start(self):
  # Never replace an unexplained socket. Startup reconciliation is explicit.
  require(not self.path.exists() and not self.path.is_symlink(),'unresolved prior control socket')
  self.s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.s.bind(str(self.path));os.chmod(self.path,0o600);self.s.listen(4);self.s.settimeout(.2)
  self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
 def loop(self):
  while not self.closed.is_set():
   try:c,_=self.s.accept()
   except socket.timeout:continue
   except OSError:return
   with c:
    try:
     c.settimeout(2);raw=c.makefile('rb').readline(65537);require(len(raw)<=65536 and raw.endswith(b'\n'),'invalid control framing');q=json.loads(raw);cmd=q.get('command')
     if cmd=='status':reply=self.status()
     else:
      require(cmd in ('stop','restart','emergency-stop'),'invalid control command');self.commands.put(cmd);reply={'accepted':cmd}
     c.sendall((json.dumps(reply)+'\n').encode())
    except Exception as e:
     try:c.sendall((json.dumps({'error':str(e)})+'\n').encode())
     except OSError:pass
 def close(self):
  self.closed.set()
  if self.s:self.s.close();self.thread.join(3)
  if self.path.exists():self.path.unlink()
class Coordinator:
 def __init__(self,journal,policy_path,backend_factory,clock=time.monotonic,wall=time.time):
  self.j=journal;self.path=P(policy_path);self.factory=backend_factory;self.clock=clock;self.wall=wall;self.commands=queue.Queue();self.b=None;self.gen=None;self.identity=None;self.snapshot={'state':'STARTING','ownership_verified':False};self.policy_hash=None;self.expected_hash=None
 def read(self,full=False):
  now=self.wall()
  require(not hasattr(self,'lastwall') or now>=self.lastwall,'wall clock moved backward')
  self.lastwall=now
  self.j.clock(now)
  p,h=load(self.path,self.j.meta()['installation'],now=now)
  require(self.expected_hash is None or h==self.expected_hash,'policy replaced/modified; explicit revalidation required')
  if full:verify(p);require(owned_json(self.path)[1]==h,'policy replaced during verification')
  return p,h
 def current_status(self):
  result=dict(self.snapshot)
  if result.get('state') in ('RUNNING','DRAINING'):
   try:
    require(self.b is not None and self.b.alive() and self.b.identity()==self.identity,'owned process no longer matches');result['memory']=self.b.resources();result['ownership_verified']=True
   except Exception as e:
    result.update(state='FAULTED',ownership_verified=False,fault_reason=str(e));self.commands.put(('fault',str(e)))
  return result
 def publish(self,state,**extra):
  m=self.j.meta();p=getattr(self,'p',{});now=self.wall()
  self.snapshot=dict(state=state,generation=m['current'],prior_generation=m['prior'],ready=state=='RUNNING',ownership_verified=False,checkpoint_restored=bool(getattr(self,'restored',False)),previous_resident_sessions_valid=False,endpoint='127.0.0.1:'+str(p.get('port',11251)),model='qwen3.5',binary_sha256=BINARY,automatic_renewal=state in ('RUNNING','DRAINING') and not (self.j.root/'disabled').exists(),remaining_lifetime=max(0,21600-(self.clock()-self.started)) if hasattr(self,'started') else 0,next_renewal=p.get('renew_seconds'),authorization_remaining=max(0,p.get('valid_until',0)-now),remaining_launches=max(0,p.get('max_launches',0)-self.j.status()['launches']),resource_limits={'host_min':6*1024**3,'rss_max':16*1024**3},recovery_verified=getattr(self,'recovery_verified',False))
  self.snapshot.update(startup_timestamp=getattr(self,'started_wall',None),expected_renewal_time=(self.started_wall+p['renew_seconds']) if hasattr(self,'started_wall') else None,owned_model_identity=self.identity,supervisor_identity=getattr(self.b,'worker_identity',None))
  self.snapshot.update(extra)
  atomic_json(self.j.root/'status.json',self.snapshot)
 def launch(self):
  require(not (self.j.root/'disabled').exists(),'automatic startup disabled');self.p,h=self.read(full=True);self.expected_hash=h;require(self.p['port']==11251,'production launch remains RN-12 gated');self.recovery_verified=True
  self.gen=self.j.reserve(self.p,h,self.wall());self.started_wall=self.wall();self.started=self.clock();self.restored=False;self.publish('STARTING')
  if self.b is None:self.b=self.factory(self.p,self.j.root/'runs',lambda:self.read(full=True),self.path)
  if hasattr(self.b,'worker_identity'):
   self.j.transition('STARTING','supervisor_owned',identity=self.b.worker_identity)
  self.identity=self.b.start(21600);self.j.child(self.gen,self.identity);self.b.ready(self.identity)
  log=(self.b.run_dir/'child.log').read_text(errors='replace');readiness=json.loads((self.b.run_dir/'readiness.json').read_text());timings=readiness['response']['flash_timings'];require('valid snapshot:' in log and timings.get('warm_prefix_reused') is True,'checkpoint restore/reuse failed');self.restored=True
  self.read();self.j.ready(self.gen,{'identity':self.identity,'checkpoint_restored':True,'evidence':str(self.b.run_dir),'usage':readiness['response']['usage']});self.publish('RUNNING',ownership_verified=True)
 def drain(self,reason):
  self.j.transition('DRAINING','drain_requested',generation=self.gen,reason=reason);self.publish('DRAINING',ownership_verified=True);self.b.close_admission(self.identity)
  while not self.b.idle(self.identity):
   self.b.resources();require(self.clock()-self.started<21600,'hard deadline without drain ACK');time.sleep(.1)
   try:
    command=self.commands.get_nowait()
    require(command!='emergency-stop','explicit emergency shutdown')
   except queue.Empty:pass
  require(self.clock()-self.started<21600,'hard deadline after drain ACK');self.j.transition('DRAINING','drain_acknowledged',generation=self.gen);self.b.stop_owned(self.identity);require(self.b.exited(self.identity) and self.b.port_free() and self.b.lock_released(),'unresolved owned exit/port/lock');self.j.reaped(self.gen,{'identity':self.identity,'reason':reason});self.identity=None
 def run(self,max_generations=None):
  # max_generations is only a bounded qualification stop, never a safety bypass.
  self.j.claim({'pid':os.getpid(),'instance':str(uuid.uuid4()),'started':self.wall()});count=0
  if (self.j.root/'disabled').exists():self.j.transition('STOPPED','startup_disabled');self.publish('STOPPED');return
  try:
   while True:
    self.launch();count+=1;reason='scheduled';stop=False;authorization_fault=None
    while True:
     self.b.resources();require(self.b.identity()==self.identity and self.b.alive(),'unexpected child/ownership change');require(self.clock()-self.started<21600,'hard lifetime expired')
     try:self.read()
     except Exception as e:authorization_fault=str(e);reason='authorization';stop=True;break
     try:
      cmd=self.commands.get(timeout=1)
      if isinstance(cmd,tuple) and cmd[0]=='fault':raise ServiceFault(cmd[1])
      if cmd=='emergency-stop':raise ServiceFault('explicit emergency shutdown')
      if cmd in ('stop','restart'):reason='operator';stop=cmd=='stop';break
     except queue.Empty:pass
     self.publish('RUNNING',ownership_verified=True,memory=self.b.resources())
     if self.clock()-self.started>=self.p['renew_seconds']:break
    self.drain(reason)
    if authorization_fault:raise ServiceFault(authorization_fault)
    if stop or (max_generations is not None and count>=max_generations) or (self.j.root/'disabled').exists():
     self.b.cleanup();self.j.transition('STOPPED','operator_stopped',generation=self.gen);self.publish('STOPPED');return
  except BaseException as e:
   try:
    if self.b:self.b.cleanup()
   finally:
    category='AUTHORIZATION' if any(k in str(e).lower() for k in ('budget','authorization','policy','revoked')) else 'SAFETY'
    self.j.fault(str(e),category);self.publish('FAULTED',fault_reason=str(e),fault_category=category)
   raise

def backend_factory(p,runs,verify_launch,policy_path):
 from service_backend import ProcessBackend
 runs.mkdir(mode=0o700,exist_ok=True);out=runs/('run-'+str(time.time_ns())+'-'+uuid.uuid4().hex);out.mkdir(mode=0o700)
 request=json.loads(P(p['assets']['ready_request']['path']).read_text())
 return ProcessBackend(p,out,request,verify_launch,policy_path)

def provision(root):
 require(not root.exists(),'refuse to overwrite service state');root.mkdir(mode=0o700,parents=True);local_root(root);j=Journal(root,create=True);installation=j.meta()['installation'];j.close();atomic_json(root/'policy.unapproved.json',template(installation));return {'installation':installation,'policy':str(root/'policy.unapproved.json'),'approved':False}
def readonly(root):
 private_dir(root);db=root/'journal.sqlite3';require(db.is_file() and not db.is_symlink(),'missing journal');c=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
 try:
  require(c.execute('PRAGMA quick_check').fetchone()[0]=='ok','journal corrupt');m=dict(c.execute('SELECT * FROM meta').fetchone());m['ownership_verified']=False;m['coordinator_reachable']=False;m['note']='Saved state is not proof of running ownership'
  if m['state']!='STOPPED':m['last_recorded_state']=m['state'];m['state']='BLOCKED'
  return m
 finally:c.close()
def plist(root,policy):
 # Staged only: never write ~/Library/LaunchAgents or invoke launchctl here.
 return {'Label':'net.kingdomdesigns.flash-ios.qualification.'+readonly(root)['installation'],'ProgramArguments':['/usr/bin/env','-i','PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin','HOME='+str(P.home()),'LANG=en_US.UTF-8','PYTHONPYCACHEPREFIX='+str(root/'pycache'),sys.executable,'-E','-s',str(P(__file__).resolve()),'--root',str(root),'--policy',str(policy),'start','--foreground'],'RunAtLoad':True,'KeepAlive':False,'EnvironmentVariables':{'PATH':'/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin','LANG':'en_US.UTF-8'},'StandardOutPath':str(root/'coordinator.stdout.log'),'StandardErrorPath':str(root/'coordinator.stderr.log')}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=P,default=DEFAULT);p.add_argument('--policy',type=P);p.add_argument('--json',action='store_true');p.add_argument('command',choices=['prepare','start','stop','restart','status','logs','enable','disable','check','acknowledge-fault','version']);p.add_argument('--foreground',action='store_true');p.add_argument('--emergency',action='store_true');p.add_argument('--note');p.add_argument('--qualification-generations',type=int);p.add_argument('--bootstrap-qualification',action='store_true');a=p.parse_args();os.umask(0o077);root=a.root.absolute();j=None
 try:
  if a.command=='version':result={'version':VERSION,'native_source':SOURCE,'binary_sha256':BINARY,'coordinator_sha256':__import__('hashlib').sha256(P(__file__).read_bytes()).hexdigest()}
  elif a.command=='prepare':result=provision(root)
  else:
   local_root(root)
   if a.command in ('stop','restart'):
    previous=control(root,'status');require(a.command!='restart' or previous.get('ready'),'restart requires a ready generation');result=control(root,'emergency-stop' if a.emergency else a.command)
    if not a.emergency:result=wait_for_change(root,previous.get('generation'),stopping=a.command=='stop')
   elif a.command=='status':
    try:result=control(root,'status');result['coordinator_reachable']=True
    except (OSError,ServiceFault):result=readonly(root)
   elif a.command=='start' and not a.foreground:
    import subprocess
    require(a.policy is not None,'policy required');m=readonly(root);policy,h=load(a.policy,m['installation']);verify(policy);require(policy['port']==11251,'production startup remains RN-12 gated')
    receipt,_=owned_json(root/'qualification-launchagent.json');staged=root/'LaunchAgent.staged.plist';expected=plist(root,a.policy)
    require(receipt['uid']==os.getuid() and receipt['installation']==m['installation'] and receipt['label']==expected['Label'],'foreign service manager receipt')
    require(receipt['plist_sha256']==__import__('hashlib').sha256(staged.read_bytes()).hexdigest() and plistlib.loads(staged.read_bytes())==expected,'LaunchAgent configuration changed')
    require(not (root/'disabled').exists(),'automatic startup disabled')
    require(m['state']=='STOPPED' and not (root/'fault.blocked').exists(),'prior state requires explicit reconciliation/acknowledgment')
    subprocess.run(['launchctl','kickstart','gui/'+str(os.getuid())+'/'+receipt['label']],check=True)
    result=wait_for_change(root,timeout=240)
   elif a.command=='check':
    m=readonly(root);require(a.policy is not None,'policy required');policy,h=load(a.policy,m['installation']);verify(policy);require(owned_json(a.policy)[1]==h,'concurrent policy edit');result={'identities_verified':True,'journal':m,'policy_sha256':h,'production_installation_authorized':False}
   elif a.command=='disable':atomic_json(root/'disabled',{'uid':os.getuid(),'at':time.time()});result={'startup_disabled':True,'current_model_stopped':False}
   elif a.command=='enable':
    require(a.policy is not None,'policy required');m=readonly(root);policy,h=load(a.policy,m['installation']);verify(policy);require(policy['port']==11251,'production enable/install requires RN-12 authorization')
    staged=root/'LaunchAgent.staged.plist';data=plistlib.dumps(plist(root,a.policy));temp=root/('plist-'+uuid.uuid4().hex)
    with temp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(temp,staged)
    if (root/'disabled').exists():(root/'disabled').unlink()
    directory=os.open(root,os.O_RDONLY);os.fsync(directory);os.close(directory)
    result={'prepared':str(root/'LaunchAgent.staged.plist'),'installed':False}
    if a.bootstrap_qualification:
     import subprocess
     require(policy['port']==11251,'only isolated LaunchAgent allowed');label=plist(root,a.policy)['Label'];domain='gui/'+str(os.getuid())
     probe=subprocess.run(['launchctl','print',domain+'/'+label],capture_output=True,text=True);require(probe.returncode!=0,'qualification label already registered; no takeover')
     subprocess.run(['launchctl','bootstrap',domain,str(staged)],check=True);atomic_json(root/'qualification-launchagent.json',{'label':label,'uid':os.getuid(),'installation':m['installation'],'plist_sha256':__import__('hashlib').sha256(staged.read_bytes()).hexdigest()});result.update(installed=True,label=label,production=False)
   elif a.command=='logs':
    c=sqlite3.connect((root/'journal.sqlite3').as_uri()+'?mode=ro',uri=True);result={'events':[{'wall':w,'kind':k} for w,k in c.execute('SELECT wall,kind FROM events ORDER BY id DESC LIMIT 100')]};c.close()
   elif a.command=='acknowledge-fault':
    with coordinator_lock(root/'coordinator.lock'):
     j=Journal(root)
     def fresh():
      require(a.policy is not None,'policy required');policy,h=load(a.policy,j.meta()['installation']);verify(policy)
      from native_drain_backend import NativeDrainBackend
      from supervise_qualified_serve import LOCK
      with socket.socket() as s:s.bind(('127.0.0.1',policy['port']))
      with coordinator_lock(LOCK):pass
      require(owned_json(a.policy)[1]==h,'policy modified')
     j.acknowledge(a.note,fresh)
     # Only after independent port/model-lock verification; no PID adoption.
     if (root/'control.sock').exists():require((root/'control.sock').is_socket(),'foreign control object');(root/'control.sock').unlink()
     result={'acknowledged':True,'model_started':False}
   else:
    require(a.qualification_generations is None or a.qualification_generations>=1,'invalid qualification stop count');require(a.foreground,'start must be owned foreground/LaunchAgent; no silent detach');require(a.policy is not None,'policy required')
    with coordinator_lock(root/'coordinator.lock'):
     j=Journal(root);co=Coordinator(j,a.policy,backend_factory);server=Control(root,co.current_status,co.commands);server.start()
     for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:co.commands.put('stop'))
     try:co.run(a.qualification_generations)
     finally:server.close()
     result={'state':'STOPPED'}
  print(json.dumps(result,indent=2));return 0
 except Exception as e:
  if a.command=='start' and j is not None:
   try:
    if j.meta()['state']!='FAULTED':j.fault(str(e))
   except Exception:pass
  print(json.dumps({'state':'BLOCKED','error':str(e)}));return 3
 finally:
  if j:j.close()
if __name__=='__main__':raise SystemExit(main())
