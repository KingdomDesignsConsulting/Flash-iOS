"""Owned supervisor worker process; no PID-file adoption or arbitrary signals."""
import multiprocessing,pathlib,threading,time
from service_journal import require

def worker(conn,policy,out,request,policy_path,policy_hash,state_root,installation_hash):
 b=None
 try:
  from native_drain_backend import NativeDrainBackend
  from service_policy import verify,load,installation_gate
  def verify_current():
   require(installation_gate(state_root,policy)==installation_hash,'installation record changed in worker');current,h=load(policy_path,policy['installation']);require(h==policy_hash and current==policy,'policy changed/expired in worker');verify(policy);require(load(policy_path,policy['installation'])[1]==policy_hash,'policy changed during worker verification')
  import native_drain_backend as native_module
  installation_gate(state_root,policy);native_module.PORT=policy['port']
  def permit_current():
   current,h=load(policy_path,policy['installation']);require(h==policy_hash and current==policy,'policy changed/expired immediately before spawn');require(installation_gate(state_root,policy)==installation_hash,'installation changed before spawn')
  b=NativeDrainBackend(policy['runtime_root'],policy['model_root'],out,policy['binary_sha256'],policy['probe_sha256'],request,verify_current,admission_check=permit_current)
  while True:
   method,args=conn.recv()
   require(method in ('start','ready','identity','alive','resources','close_admission','idle','stop_owned','exited','port_free','lock_released','cleanup','qualification_fault'),'invalid worker command')
   try:
    if method=='qualification_fault':
     kind,identity=args;require(policy['port']==11251 and kind in policy['qualification_faults'],'qualification fault not approved');b._require_identity(identity)
     if kind=='child-exit':b.channel.child.terminate()
     else:
      import native_drain_backend as module
      original=module.telemetry
      def failure(probe,pid):
       data=original(probe,pid)
       if pid and data['host_available_bytes']>=6*1024**3 and data['rss_bytes']<16*1024**3:raise RuntimeError('CONTROLLED_TELEMETRY_LOSS')
       return data
      module.telemetry=failure
     b.thread.join(12);require(not b.thread.is_alive(),'qualification fault did not stop owned supervisor');result=b.result
    else:result=getattr(b,method)(*args)
    if method=='cleanup':result={'child_reaped':b.channel is None or b.channel.child is None or b.channel.child.poll() is not None,'supervisor_result':b.result,'identity':b.ident}
    conn.send({'ok':True,'value':result,'run_dir':str(b.run_dir) if b.run_dir else None})
   except BaseException as e:conn.send({'ok':False,'error':str(e)})
   if method=='cleanup':break
 except (EOFError,BrokenPipeError):pass
 finally:
  try:
   if b:b.cleanup()
  finally:conn.close()

class ProcessBackend:
 def __init__(self,policy,out,request,verify_launch,policy_path,state_root=None):
  self.policy=policy;self.out=pathlib.Path(out);self.verify_launch=verify_launch;self.run_dir=None;self.lock=threading.RLock();self.identity_value=None
  from service_policy import load,installation_gate
  installation_hash=installation_gate(state_root,policy)
  current,h=load(policy_path,policy['installation']);require(current==policy,'policy changed before supervisor creation')
  context=multiprocessing.get_context('spawn');self.conn,other=context.Pipe();self.process=context.Process(target=worker,args=(other,policy,str(out),request,str(policy_path),h,str(state_root) if state_root else None,installation_hash),name='flash-qualified-supervisor');self.process.start();other.close()
  from supervise_qualified_serve import telemetry
  try:
   self.coordinator_identity={'pid':__import__('os').getpid(),'uid':__import__('os').getuid(),'birth':telemetry(pathlib.Path(policy['assets']['probe']['path']),__import__('os').getpid())['start_abstime']}
   self.worker_identity={'pid':self.process.pid,'birth':telemetry(pathlib.Path(policy['assets']['probe']['path']),self.process.pid)['start_abstime']}
  except BaseException:
   self.conn.close();self.process.join(5);raise
 def call(self,method,*args,timeout=20):
  with self.lock:
   require(self.process.is_alive(),'supervisor worker absent/exited')
   self.conn.send((method,args));require(self.conn.poll(timeout),'supervisor control deadline')
   r=self.conn.recv();require(r['ok'],r.get('error','worker failed'))
   if r.get('run_dir'):self.run_dir=pathlib.Path(r['run_dir'])
   return r.get('value')
 def start(self,max_seconds):
  self.verify_launch();self.identity_value=tuple(self.call('start',max_seconds,timeout=200));return self.identity_value
 def ready(self,i):return self.call('ready',i,timeout=150)
 def identity(self):return tuple(self.call('identity'))
 def alive(self):return self.process.is_alive() and self.call('alive')
 def resources(self):return self.call('resources')
 def close_admission(self,i):return self.call('close_admission',i)
 def idle(self,i):return self.call('idle',i)
 def stop_owned(self,i):return self.call('stop_owned',i)
 def exited(self,i):return self.call('exited',i)
 def port_free(self):return self.call('port_free')
 def lock_released(self):return self.call('lock_released')
 def qualification_fault(self,kind,identity):return self.call('qualification_fault',kind,identity)
 def cleanup(self):
  evidence=None
  if self.process.is_alive():evidence=self.call('cleanup',timeout=30)
  self.process.join(5);require(not self.process.is_alive(),'supervisor worker not reaped; manual recovery required');self.conn.close()
  require(self.process.exitcode==0,'supervisor worker exited unexpectedly; unresolved child ownership')
  return evidence
