#!/usr/bin/env python3
"""Persistent isolated coordinator. Production installation remains RN-12 gated."""
import argparse,contextlib,fcntl,json,os,pathlib,plistlib,queue,signal,socket,sqlite3,sys,threading,time,uuid
from service_journal import Journal,ServiceFault,require,private_dir,atomic_json,check_database_files
from service_policy import load,verify,template,BINARY,SOURCE,installation_gate
from supervised_renewal import coordinator_lock,owned_json
from supervise_qualified_serve import require_port_free
P=pathlib.Path
VERSION='persistent-service-0.1'
DEFAULT=P.home()/'Library/Application Support/Flash-iOS/Service'

def local_root(root):
 root=private_dir(root);resolved=root.resolve()
 require(resolved.is_relative_to(P.home()/'Library/Application Support/Flash-iOS'),'service state must be under local user Application Support/Flash-iOS')
 require(not any(resolved==x or resolved.is_relative_to(x) for x in [P('/private/tmp'),P('/tmp'),P(__file__).resolve().parents[1]]),'operational state cannot live in tmp/source tree')
 require(not any(ord(c)<32 for c in str(root)),'control characters in service path');require(len(str(root/'control.sock').encode())<104,'service control path too long for macOS AF_UNIX')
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

def peer_uid(sock):
 if sys.platform=='darwin':
  import ctypes
  uid=ctypes.c_uint();gid=ctypes.c_uint();lib=ctypes.CDLL(None,use_errno=True);function=lib.getpeereid;function.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_uint),ctypes.POINTER(ctypes.c_uint)];function.restype=ctypes.c_int
  require(function(sock.fileno(),ctypes.byref(uid),ctypes.byref(gid))==0,'cannot authenticate local peer');return uid.value
 import struct
 require(hasattr(socket,'SO_PEERCRED'),'peer authentication unsupported');return struct.unpack('3i',sock.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))[1]

class Control:
 def __init__(self,root,status,commands,qualification=lambda kind:False):self.qualification=qualification;self.root=root;self.status=status;self.commands=commands;self.closed=threading.Event();self.path=root/'control.sock';self.s=None
 def start(self):
  # Never replace an unexplained socket. Startup reconciliation is explicit.
  require(not self.path.exists() and not self.path.is_symlink(),'unresolved prior control socket')
  self.s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.s.bind(str(self.path));os.chmod(self.path,0o600);self.s.listen(4);self.s.settimeout(.2);self.inode=self.path.lstat().st_ino
  self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
 def loop(self):
  while not self.closed.is_set():
   try:c,_=self.s.accept()
   except socket.timeout:continue
   except OSError:return
   with c:
    try:
     c.settimeout(2);private_dir(self.root);require(peer_uid(c)==os.getuid(),'foreign control peer');raw=c.makefile('rb').readline(65537);require(len(raw)<=65536 and raw.endswith(b'\n'),'invalid control framing');q=json.loads(raw);cmd=q.get('command')
     if cmd=='status':reply=self.status()
     elif cmd=='qualification-fault':
      kind=q.get('kind');require(self.qualification(kind),'qualification fault not authorized');self.commands.put(('qualification-fault',kind));reply={'accepted':kind}
     elif cmd=='restart':
      status=self.status()
      require(status.get('ready'),'restart requires a ready generation')
      deadline=status['operator_restart_not_before']
      require(time.time()>=deadline,'restart too early; service remains running until at least '+str(deadline))
      self.commands.put(('restart',status['generation']));reply={'accepted':cmd}
     else:
      require(cmd in ('stop','restart','emergency-stop'),'invalid control command');self.commands.put(cmd);reply={'accepted':cmd}
     c.sendall((json.dumps(reply)+'\n').encode())
    except Exception as e:
     try:c.sendall((json.dumps({'error':str(e)})+'\n').encode())
     except OSError:pass
 def close(self):
  self.closed.set()
  if self.s:self.s.close();self.thread.join(3)
  if self.path.exists() or self.path.is_symlink():
   require(self.path.is_socket() and self.path.lstat().st_ino==self.inode and self.path.lstat().st_uid==os.getuid(),'control path replaced; preserving unknown object');self.path.unlink()
class Coordinator:
 def __init__(self,journal,policy_path,backend_factory,clock=time.monotonic,wall=time.time):
  self.j=journal;self.path=P(policy_path);self.factory=backend_factory;self.clock=clock;self.wall=wall;self.commands=queue.Queue();self.b=None;self.gen=None;self.identity=None;self.snapshot={'state':'STARTING','ownership_verified':False};self.policy_hash=None;self.expected_hash=None;self.ownership=threading.RLock()
 def read(self,full=False):
  now=self.wall()
  require(not hasattr(self,'lastwall') or now>=self.lastwall,'wall clock moved backward')
  self.lastwall=now
  self.j.clock(now)
  p,h=load(self.path,self.j.meta()['installation'],now=now)
  require(self.expected_hash is None or h==self.expected_hash,'policy replaced/modified; explicit revalidation required')
  installation_hash=installation_gate(self.j.root,p)
  require(not hasattr(self,'expected_installation') or installation_hash==self.expected_installation,'installation record changed')
  self.expected_installation=installation_hash
  if full:verify(p);require(owned_json(self.path)[1]==h,'policy replaced during verification')
  return p,h
 def current_status(self):
  with self.ownership:
   result=dict(self.snapshot)
   if result.get('state') in ('RUNNING','DRAINING') and not result.get('shutdown_in_progress'):
    try:
     require(self.b is not None and self.b.alive() and self.b.identity()==self.identity,'owned process no longer matches');result['memory']=self.b.resources();result['ownership_verified']=True
    except Exception as e:
     result.update(state='FAULTED',ready=False,ownership_verified=False,fault_reason=str(e));self.commands.put(('fault',str(e)))
   return result
 def publish(self,state,**extra):
  m=self.j.meta();p=getattr(self,'p',{});now=self.wall()
  self.snapshot=dict(state=state,generation=m['current'],prior_generation=m['prior'],ready=state=='RUNNING',ownership_verified=False,checkpoint_restored=bool(getattr(self,'restored',False)),previous_resident_sessions_valid=False,endpoint='127.0.0.1:'+str(p.get('port',11251)),model='qwen3.5',binary_sha256=BINARY,automatic_renewal=state in ('RUNNING','DRAINING') and not (self.j.root/'disabled').exists(),remaining_lifetime=max(0,21600-(self.clock()-self.started)) if hasattr(self,'started') else 0,next_renewal=p.get('renew_seconds'),authorization_remaining=max(0,p.get('valid_until',0)-now),remaining_launches=max(0,p.get('max_launches',0)-self.j.status()['launches']),resource_limits={'host_min':6*1024**3,'rss_max':16*1024**3},recovery_verified=getattr(self,'recovery_verified',False))
  self.snapshot.update(startup_timestamp=getattr(self,'started_wall',None),expected_renewal_time=(self.started_wall+p['renew_seconds']) if hasattr(self,'started_wall') else None,operator_restart_not_before=(self.started_wall+p['minimum_interval']) if hasattr(self,'started_wall') else None,owned_model_identity=self.identity,supervisor_identity=getattr(self.b,'worker_identity',None),coordinator_identity=getattr(self.b,'coordinator_identity',None))
  self.snapshot.update(extra)
  atomic_json(self.j.root/'status.json',self.snapshot)
 def launch(self):
  require(not (self.j.root/'disabled').exists(),'automatic startup disabled');self.p,h=self.read(full=True);self.expected_hash=h;installation_gate(self.j.root,self.p);self.recovery_verified=True
  # A stop may arrive after reaping while verifying the next launch.
  if self.gen is not None and self.drain_commands():return False
  reservation_time=self.wall()
  self.gen=self.j.reserve(self.p,h,reservation_time);self.started_wall=reservation_time;self.started=self.clock();self.restored=False;self.publish('STARTING')
  if self.b is None:self.b=self.factory(self.p,self.j.root/'runs',lambda:self.read(full=True),self.path,self.j.root)
  if hasattr(self.b,'worker_identity'):
   self.j.transition('STARTING','supervisor_owned',identity=self.b.worker_identity,coordinator=getattr(self.b,'coordinator_identity',None))
  self.identity=self.b.start(21600);self.j.child(self.gen,self.identity);self.b.ready(self.identity)
  log=(self.b.run_dir/'child.log').read_text(errors='replace');readiness=json.loads((self.b.run_dir/'readiness.json').read_text());timings=readiness['response']['flash_timings'];require('valid snapshot:' in log and timings.get('warm_prefix_reused') is True,'checkpoint restore/reuse failed');self.restored=True
  self.read();self.j.ready(self.gen,{'identity':self.identity,'checkpoint_restored':True,'evidence':str(self.b.run_dir),'usage':readiness['response']['usage']});self.publish('RUNNING',ownership_verified=True)
  return True
 def drain_commands(self):
  stop_requested=False
  while True:
   try:command=self.commands.get_nowait()
   except queue.Empty:return stop_requested
   if command=='stop':stop_requested=True
   if command=='emergency-stop':raise ServiceFault('explicit emergency shutdown')
   if isinstance(command,tuple) and command[0]=='fault':raise ServiceFault(command[1])
   # A restart already in progress satisfies restart intent. Stop takes priority.

 def drain(self,reason):
  self.j.transition('DRAINING','drain_requested',generation=self.gen,reason=reason);self.publish('DRAINING',ownership_verified=True);self.b.close_admission(self.identity)
  stop_requested=False
  while not self.b.idle(self.identity):
   self.b.resources();require(self.clock()-self.started<21600,'hard deadline without drain ACK');time.sleep(.1)
   stop_requested=self.drain_commands() or stop_requested
  stop_requested=self.drain_commands() or stop_requested
  require(self.clock()-self.started<21600,'hard deadline after drain ACK')
  with self.ownership:
   self.j.transition('DRAINING','drain_acknowledged',generation=self.gen);self.publish('DRAINING',ownership_verified=False,shutdown_in_progress=True);self.b.stop_owned(self.identity);require(self.b.exited(self.identity) and self.b.port_free() and self.b.lock_released(),'unresolved owned exit/port/lock');self.j.reaped(self.gen,{'identity':self.identity,'reason':reason});self.identity=None
  return self.drain_commands() or stop_requested
 def stop_after_drain(self):
  self.b.cleanup()
  self.j.transition('STOPPED','operator_stopped',generation=self.gen)
  self.publish('STOPPED')

 def run(self,max_generations=None):
  # max_generations is only a bounded qualification stop, never a safety bypass.
  self.j.claim({'pid':os.getpid(),'instance':str(uuid.uuid4()),'started':self.wall()});count=0
  if (self.j.root/'disabled').exists():self.j.transition('STOPPED','startup_disabled');self.publish('STOPPED');return
  try:
   while True:
    if not self.launch():
     self.stop_after_drain();return
    count+=1;reason='scheduled';stop=False;authorization_fault=None
    while True:
     self.b.resources();require(self.b.identity()==self.identity and self.b.alive(),'unexpected child/ownership change');require(self.clock()-self.started<21600,'hard lifetime expired')
     try:self.read()
     except Exception as e:authorization_fault=str(e);reason='authorization';stop=True;break
     try:
      cmd=self.commands.get(timeout=1)
      if isinstance(cmd,tuple) and cmd[0]=='fault':raise ServiceFault(cmd[1])
      if isinstance(cmd,tuple) and cmd[0]=='qualification-fault':
       require(self.p['port']==11251 and cmd[1] in self.p['qualification_faults'],'test fault not authorized');fault_result=self.b.qualification_fault(cmd[1],self.identity);raise ServiceFault('qualification '+cmd[1]+' fault: '+json.dumps(fault_result))
      if cmd=='emergency-stop':raise ServiceFault('explicit emergency shutdown')
      if cmd=='stop':reason='operator';stop=True;break
      if cmd==('restart',self.gen) and self.wall()>=self.started_wall+self.p['minimum_interval']:
       reason='operator';break
     except queue.Empty:pass
     self.publish('RUNNING',ownership_verified=True,memory=self.b.resources())
     if self.clock()-self.started>=self.p['renew_seconds']:break
    stop=self.drain(reason) or stop
    if authorization_fault:raise ServiceFault(authorization_fault)
    if stop or (max_generations is not None and count>=max_generations) or (self.j.root/'disabled').exists():
     self.stop_after_drain();return
  except BaseException as e:
   try:
    if self.b:
     evidence=self.b.cleanup()
     if evidence and evidence.get('child_reaped') and self.gen:self.j.cleanup_record(self.gen,evidence)
   finally:
    category='AUTHORIZATION' if any(k in str(e).lower() for k in ('budget','authorization','policy','revoked')) else 'SAFETY'
    self.j.fault(str(e),category);self.publish('FAULTED',fault_reason=str(e),fault_category=category)
   raise

def backend_factory(p,runs,verify_launch,policy_path,state_root):
 from service_backend import ProcessBackend
 runs.mkdir(mode=0o700,exist_ok=True);out=runs/('run-'+str(time.time_ns())+'-'+uuid.uuid4().hex);out.mkdir(mode=0o700)
 request=json.loads(P(p['assets']['ready_request']['path']).read_text())
 return ProcessBackend(p,out,request,verify_launch,policy_path,state_root)

def provision(root):
 require(not root.exists(),'refuse to overwrite service state');root.mkdir(mode=0o700,parents=True);local_root(root);j=Journal(root,create=True);installation=j.meta()['installation'];j.close();atomic_json(root/'policy.unapproved.json',template(installation));return {'installation':installation,'policy':str(root/'policy.unapproved.json'),'approved':False}
def readonly(root):
 private_dir(root);db=root/'journal.sqlite3';check_database_files(db);c=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
 try:
  require(c.execute('PRAGMA quick_check').fetchone()[0]=='ok','journal corrupt');m=dict(c.execute('SELECT * FROM meta').fetchone());launches=c.execute('SELECT count(*) FROM launches').fetchone()[0];fault=c.execute('SELECT reason,category FROM faults WHERE acknowledged IS NULL ORDER BY id DESC LIMIT 1').fetchone()
  try:cached=json.loads((root/'status.json').read_text())
  except (OSError,ValueError):cached={}
  result={k:cached.get(k) for k in ['endpoint','model','binary_sha256','startup_timestamp','expected_renewal_time','resource_limits','recovery_verified','memory']};result.update(m)
  result.update(ownership_verified=False,coordinator_reachable=False,ready=False,generation=m['current'],prior_generation=m['prior'],automatic_renewal=False,remaining_lifetime=None,remaining_launches=None,authorization_remaining=None,checkpoint_restored=None,launches_consumed=launches,note='Saved state is not proof of running ownership',fault_reason=fault['reason'] if fault else None,fault_category=fault['category'] if fault else None)
  if m['state']!='STOPPED':result['last_recorded_state']=m['state'];result['state']='FAULTED' if fault else 'BLOCKED'
  return result
 finally:c.close()
def plist(root,policy,port=11251):
 # Staged only: never write ~/Library/LaunchAgents or invoke launchctl here.
 return {'Label':('net.kingdomdesigns.flash-ios.service' if port==11241 else 'net.kingdomdesigns.flash-ios.qualification.'+readonly(root)['installation']),'ProgramArguments':['/usr/bin/env','-i','PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin','HOME='+str(P.home()),'LANG=en_US.UTF-8','PYTHONPYCACHEPREFIX='+str(root/'pycache'),sys.executable,'-E','-s',str(P(__file__).resolve()),'--root',str(root),'--policy',str(policy),'start','--foreground','--launchagent'],'RunAtLoad':True,'KeepAlive':False,'EnvironmentVariables':{'PATH':'/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin','LANG':'en_US.UTF-8'},'StandardOutPath':str(root/'coordinator.stdout.log'),'StandardErrorPath':str(root/'coordinator.stderr.log')}
def manager_receipt_path(root,port):
 return root/('production-launchagent.json' if port==11241 else 'qualification-launchagent.json')

def validate_receipt(root,policy,port=11251):
 receipt,_=owned_json(manager_receipt_path(root,port));expected=plist(root,policy,port);staged=root/'LaunchAgent.staged.plist'
 require(receipt.get('phase')=='COMMITTED' and receipt['uid']==os.getuid() and receipt['installation']==readonly(root)['installation'],'partial/unowned LaunchAgent installation')
 require(receipt['label']==expected['Label'] and receipt['plist_sha256']==__import__('hashlib').sha256(staged.read_bytes()).hexdigest() and plistlib.loads(staged.read_bytes())==expected,'LaunchAgent receipt/configuration mismatch')
 return receipt

def prove_unreaped_models_gone(policy,rows):
 import subprocess
 for row in rows:
  require(bool(row['identity']),'unresolved reservation without child identity; manual ownership evidence required')
  identity=json.loads(row['identity']);require(isinstance(identity,list) and len(identity)==3 and all(type(x) is int and x>0 for x in identity),'corrupt saved identity')
  pid,birth,_=identity
  try:os.kill(pid,0) # existence only; never signal/adopt a saved PID
  except ProcessLookupError:continue
  except PermissionError:raise ServiceFault('cannot reconcile prior process ownership')
  result=subprocess.run([policy['assets']['probe']['path'],str(pid)],capture_output=True,text=True,check=True,timeout=3);data=json.loads(result.stdout);current=data.get('start_abstime')
  require(type(current) is int and current>0,'unavailable birth identity for existing PID')
  require(current!=birth,'original unreaped model still alive; no adoption or restart permitted')

def verify_registered_job(text,expected):
 import re
 args=expected['ProgramArguments'];require(all(isinstance(x,str) and not any(ord(c)<32 for c in x) for x in args),'unsafe launch argument')
 program=re.search(r'^\tprogram = (.+)$',text,re.M);block=re.search(r'^\targuments = \{\n(.*?)\n\t\}',text,re.M|re.S)
 require(program is not None and program.group(1)==args[0] and block is not None,'unrecognized/foreign service-manager configuration')
 actual=[x.strip() for x in block.group(1).splitlines()];require(actual==args,'registered LaunchAgent arguments differ')
 require(not any(x in text.lower() for x in ['keepalive','keep-alive','keep alive']),'unreviewed KeepAlive service')
 return True

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=P,default=DEFAULT);p.add_argument('--policy',type=P);p.add_argument('--json',action='store_true');p.add_argument('command',choices=['prepare','start','stop','restart','status','logs','enable','disable','check','acknowledge-fault','version','qualify-fault']);p.add_argument('--foreground',action='store_true');p.add_argument('--emergency',action='store_true');p.add_argument('--note');p.add_argument('--qualification-generations',type=int);p.add_argument('--bootstrap-qualification',action='store_true');p.add_argument('--launchagent',action='store_true');p.add_argument('--fault-kind',choices=['telemetry','child-exit']);a=p.parse_args();os.umask(0o077);root=a.root.absolute();j=None;owned_lock=False
 try:
  if a.command=='version':result={'version':VERSION,'native_source':SOURCE,'binary_sha256':BINARY,'binary_identity_kind':'qualified expected; run check for current observation','coordinator_sha256':__import__('hashlib').sha256(P(__file__).read_bytes()).hexdigest()}
  elif a.command=='prepare':result=provision(root)
  else:
   local_root(root)
   if a.command=='qualify-fault':
    require(a.fault_kind is not None,'fault kind required');result=control(root,'qualification-fault',kind=a.fault_kind)
   elif a.command in ('stop','restart'):
    previous=control(root,'status');require(a.command!='restart' or previous.get('ready'),'restart requires a ready generation');result=control(root,'emergency-stop' if a.emergency else a.command)
    require('error' not in result,result.get('error'))
    if not a.emergency:result=wait_for_change(root,previous.get('generation'),stopping=a.command=='stop')
   elif a.command=='status':
    try:result=control(root,'status');result['coordinator_reachable']=True
    except (OSError,ServiceFault):result=readonly(root)
   elif a.command=='start' and not a.foreground:
    import subprocess
    require(a.policy is not None,'policy required');m=readonly(root);policy,h=load(a.policy,m['installation']);verify(policy);installation_gate(root,policy)
    receipt=validate_receipt(root,a.policy,policy['port']);expected=plist(root,a.policy,policy['port'])
    require(not (root/'disabled').exists(),'automatic startup disabled')
    require(m['state']=='STOPPED' and not (root/'fault.blocked').exists(),'prior state requires explicit reconciliation/acknowledgment')
    registered=subprocess.run(['launchctl','print','gui/'+str(os.getuid())+'/'+receipt['label']],capture_output=True,text=True,check=True);verify_registered_job(registered.stdout,expected)
    subprocess.run(['launchctl','kickstart','gui/'+str(os.getuid())+'/'+receipt['label']],check=True)
    result=wait_for_change(root,timeout=240)
   elif a.command=='check':
    m=readonly(root);require(a.policy is not None,'policy required');policy,h=load(a.policy,m['installation']);verify(policy);require(owned_json(a.policy)[1]==h,'concurrent policy edit');result={'identities_verified':True,'journal':m,'policy_sha256':h,'production_installation_authorized':False}
   elif a.command=='disable':atomic_json(root/'disabled',{'uid':os.getuid(),'at':time.time()});result={'startup_disabled':True,'current_model_stopped':False}
   elif a.command=='enable':
    require(a.policy is not None,'policy required');m=readonly(root);policy,h=load(a.policy,m['installation']);verify(policy);installation_gate(root,policy)
    staged=root/'LaunchAgent.staged.plist';data=plistlib.dumps(plist(root,a.policy,policy['port']));temp=root/('plist-'+uuid.uuid4().hex)
    with temp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(temp,staged)
    if (root/'disabled').exists():(root/'disabled').unlink()
    directory=os.open(root,os.O_RDONLY);os.fsync(directory);os.close(directory)
    result={'prepared':str(root/'LaunchAgent.staged.plist'),'installed':False}
    if a.bootstrap_qualification:
     import subprocess
     require(policy['port']==11251,'only isolated LaunchAgent allowed');label=plist(root,a.policy,policy['port'])['Label'];domain='gui/'+str(os.getuid())
     probe=subprocess.run(['launchctl','print',domain+'/'+label],capture_output=True,text=True);require(probe.returncode!=0,'qualification label already registered; no takeover')
     receipt={'label':label,'uid':os.getuid(),'installation':m['installation'],'plist_sha256':__import__('hashlib').sha256(staged.read_bytes()).hexdigest(),'phase':'PREPARED'};atomic_json(root/'qualification-launchagent.json',receipt)
     subprocess.run(['launchctl','bootstrap',domain,str(staged)],check=True);receipt['phase']='COMMITTED';atomic_json(root/'qualification-launchagent.json',receipt)
     # First RunAtLoad may have refused the deliberately pending receipt.
     kicked=subprocess.run(['launchctl','kickstart',domain+'/'+label],capture_output=True,text=True)
     result.update(installed=True,label=label,production=False,kickstart_exit=kicked.returncode)
   elif a.command=='logs':
    readonly(root)
    c=sqlite3.connect((root/'journal.sqlite3').as_uri()+'?mode=ro',uri=True);result={'events':[{'wall':w,'kind':k} for w,k in c.execute('SELECT wall,kind FROM events ORDER BY id DESC LIMIT 100')]};c.close()
   elif a.command=='acknowledge-fault':
    with coordinator_lock(root/'coordinator.lock'):
     j=Journal(root)
     def fresh():
      require(a.policy is not None,'policy required');policy,h=load(a.policy,j.meta()['installation']);verify(policy)
      from supervise_qualified_serve import LOCK
      require_port_free(policy['port'])
      with coordinator_lock(LOCK):pass
      prove_unreaped_models_gone(policy,[dict(x) for x in j.db.execute('SELECT identity FROM launches WHERE reaped=0')])
      require(owned_json(a.policy)[1]==h,'policy modified')
     j.acknowledge(a.note,fresh)
     # Only after independent port/model-lock verification; no PID adoption.
     if (root/'control.sock').exists():require((root/'control.sock').is_socket(),'foreign control object');(root/'control.sock').unlink()
     result={'acknowledged':True,'model_started':False}
   else:
    require(a.qualification_generations is None or a.qualification_generations>=1,'invalid qualification stop count');require(a.foreground,'start must be owned foreground/LaunchAgent; no silent detach');require(a.policy is not None,'policy required')
    if a.launchagent:
     install_policy,_=load(a.policy,readonly(root)['installation']);installation_gate(root,install_policy);validate_receipt(root,a.policy,install_policy['port'])
    with coordinator_lock(root/'coordinator.lock'):
     owned_lock=True
     j=Journal(root);co=Coordinator(j,a.policy,backend_factory);server=Control(root,co.current_status,co.commands,lambda kind:getattr(co,'p',{}).get('port')==11251 and kind in getattr(co,'p',{}).get('qualification_faults',[]));server.start()
     for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:co.commands.put('stop'))
     try:co.run(a.qualification_generations)
     finally:server.close()
     result={'state':'STOPPED'}
  print(json.dumps(result,indent=2));return 0
 except Exception as e:
  if a.command=='start' and owned_lock and j is None:
   try:atomic_json(root/'fault.blocked',{'reason':str(e),'category':'JOURNAL','at':time.time()})
   except Exception:pass
  if a.command=='start' and j is not None:
   try:
    if j.meta()['state']!='FAULTED':j.fault(str(e))
   except Exception:pass
  print(json.dumps({'state':'BLOCKED','error':str(e)}));return 3
 finally:
  if j:j.close()
if __name__=='__main__':raise SystemExit(main())
