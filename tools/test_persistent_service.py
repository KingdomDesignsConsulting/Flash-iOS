import contextlib,json,os,pathlib,queue,sqlite3,subprocess,sys,tempfile,time,unittest
from unittest.mock import patch
from service_journal import Journal,ServiceFault,atomic_json
from service_policy import template,validate
P=pathlib.Path
class JournalTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=P(self.tmp.name).resolve();self.root.chmod(0o700);self.j=Journal(self.root,create=True);self.addCleanup(lambda:self.j.close() if self.j else None);self.policy=template(self.j.meta()['installation']);self.policy.update(coordinator_source='a'*40,approved=True,valid_from=time.time()-100,valid_until=time.time()+1000,minimum_interval=60,max_launches=10,rolling_launches=5)
 def claim(self):self.j.claim({'pid':os.getpid(),'instance':'test'})
 def test_schema_durability(self):self.assertEqual(self.j.db.execute('PRAGMA synchronous').fetchone()[0],2);self.assertEqual(self.j.db.execute('PRAGMA journal_mode').fetchone()[0],'wal')
 def test_reservation_survives_restart(self):
  self.claim();g=self.j.reserve(self.policy,'a');self.j.close();self.j=None;k=Journal(self.root)
  try:
   self.assertEqual(k.status()['launches'],1)
   with self.assertRaises(ServiceFault):k.claim({'pid':99})
  finally:k.close()
 def test_rate_not_reset_by_policy_rename(self):
  self.claim();self.j.reserve(self.policy,'old-path-content');self.j.transition('VERIFYING','reaped')
  with self.assertRaises(ServiceFault):self.j.reserve(self.policy,'new-path-content')
 def test_persistent_budget(self):
  self.claim();self.policy['max_launches']=1;self.j.reserve(self.policy,'a');self.j.transition('VERIFYING','reaped')
  with self.assertRaises(ServiceFault):self.j.reserve(self.policy,'b',wall=time.time()+61)
 def test_rolling_budget(self):
  self.claim();self.policy['rolling_launches']=1;self.j.reserve(self.policy,'a');self.j.transition('VERIFYING','reaped')
  with self.assertRaises(ServiceFault):self.j.reserve(self.policy,'a',wall=time.time()+61)
 def test_backward_clock(self):
  self.claim()
  with self.assertRaises(ServiceFault):self.j.reserve(self.policy,'a',wall=time.time()-100)
 def test_forward_clock_expiry(self):
  self.claim()
  with self.assertRaises(ServiceFault):self.j.reserve(self.policy,'a',wall=time.time()+1001)
 def test_fault_survives_restart_ack_does_not_reset_budget(self):
  self.claim();self.j.reserve(self.policy,'a');self.j.fault('CONTROLLED_TELEMETRY_LOSS');self.j.close();self.j=None;k=Journal(self.root)
  try:
   with self.assertRaises(ServiceFault):k.claim({'pid':1})
   k.acknowledge('operator inspected orphan ownership',lambda:None);self.assertEqual(k.status()['launches'],1);self.assertEqual(len(k.status()['faults']),1);self.assertIsNotNone(k.status()['faults'][0]['acknowledged']);self.assertEqual(k.meta()['state'],'STOPPED')
  finally:k.close()
 def test_ack_requires_fresh_verification(self):
  self.j.fault('x')
  def fail():raise ServiceFault('lock occupied')
  with self.assertRaises(ServiceFault):self.j.acknowledge('operator test ack',fail)
  self.assertTrue(self.j.marker.exists())
 def test_missing_journal_not_recreated(self):
  self.j.close();self.j=None;(self.root/'journal.sqlite3').unlink()
  with self.assertRaises(ServiceFault):Journal(self.root)
 def test_corrupt_journal_blocks(self):
  self.j.close();self.j=None;(self.root/'journal.sqlite3').write_bytes(b'CORRUPTED')
  with self.assertRaises((sqlite3.DatabaseError,ServiceFault)):Journal(self.root)
 def test_query_only_write_failure_latches_marker(self):
  self.claim();self.j.db.execute('PRAGMA query_only=ON')
  with self.assertRaises(sqlite3.OperationalError):self.j.transition('STARTING','controlled_write_failure')
  with self.assertRaises(sqlite3.OperationalError):self.j.fault('write failure')
  self.assertTrue(self.j.marker.exists());self.j.db.execute('PRAGMA query_only=OFF')
  with self.assertRaises(ServiceFault):self.j.claim({'pid':1})
 def test_actual_sqlite_full_not_disk_oom(self):
  self.claim();n=self.j.db.execute('PRAGMA page_count').fetchone()[0];self.j.db.execute('PRAGMA max_page_count='+str(n))
  with self.assertRaises(sqlite3.OperationalError):self.j.transition('STARTING','full',data='x'*1000000)
  self.assertEqual(self.j.meta()['state'],'VERIFYING')
 def test_concurrent_writer_refused(self):
  k=Journal(self.root)
  try:
   with self.j.tx():
    with self.assertRaises(sqlite3.OperationalError):k.transition('STARTING','competing')
  finally:k.close()
 def test_failed_transaction_rolls_back(self):
  with self.assertRaises(RuntimeError):
   with self.j.tx():self.j.db.execute("UPDATE meta SET state='STARTING'");raise RuntimeError('commit interrupted')
  self.assertEqual(self.j.meta()['state'],'STOPPED')
 def test_atomic_status_interrupted(self):
  path=self.root/'status.json';atomic_json(path,{'generation':'old'})
  with patch('service_journal.os.replace',side_effect=OSError('CONTROLLED_FULL_DISK')):
   with self.assertRaises(OSError):atomic_json(path,{'generation':'new'})
  self.assertEqual(json.loads(path.read_text())['generation'],'old')
 def test_symlink_journal_and_permissions(self):
  self.j.close();self.j=None;p=self.root/'journal.sqlite3';p.rename(self.root/'real');p.symlink_to(self.root/'real')
  with self.assertRaises(ServiceFault):Journal(self.root)
 def test_service_directory_mode_changed(self):
  self.root.chmod(0o755)
  try:
   with self.assertRaises(ServiceFault):self.j.transition('STARTING','unsafe')
  finally:self.root.chmod(0o700)
 def test_reaped_before_next_publication_is_ambiguous(self):
  self.claim();g=self.j.reserve(self.policy,'a');self.j.child(g,(123,456,1));self.j.ready(g,{});self.j.reaped(g,{})
  with self.assertRaises(ServiceFault):self.j.claim({'pid':1})
 def test_crash_windows_real_subprocess(self):
  self.j.close();self.j=None
  phases=['claim','reservation','child','drain','ack','reaped','uncommitted']
  for phase in phases:
   with self.subTest(phase=phase):
    root=self.root/phase;root.mkdir(mode=0o700);j=Journal(root,create=True);j.close()
    script="""import os,sys,time;from service_journal import Journal
j=Journal(sys.argv[1]);j.claim({'pid':os.getpid()});p={'valid_from':0,'valid_until':time.time()+1000,'revoked':False,'max_launches':5,'minimum_interval':60,'rolling_seconds':86400,'rolling_launches':5}
phase=sys.argv[2]
if phase!='claim':
 g=j.reserve(p,'fixture')
 if phase not in ('claim','reservation'):j.child(g,(100,200,1))
 if phase in ('drain','ack','reaped'):j.ready(g,{})
 if phase in ('drain','ack','reaped'):j.transition('DRAINING',phase)
 if phase=='reaped':j.reaped(g,{})
 if phase=='uncommitted':j.db.execute('BEGIN IMMEDIATE');j.db.execute("UPDATE meta SET state='STOPPED'")
os._exit(17)
"""
    r=subprocess.run([sys.executable,'-c',script,str(root),phase]);self.assertEqual(r.returncode,17);k=Journal(root)
    try:
     with self.assertRaises(ServiceFault):k.claim({'pid':1})
    finally:k.close()
class PolicyTests(unittest.TestCase):
 def setUp(self):self.p=template('test-install');self.p.update(coordinator_source='a'*40,approved=True,valid_from=100,valid_until=100+30*86400)
 def test_finite_30days(self):validate(self.p,'test-install',now=200)
 def test_policy_matrix(self):
  for k,v in [('approved',False),('revoked',True),('uid',os.getuid()+1),('installation','other'),('native_source','other'),('binary_sha256','other'),('probe_sha256','other'),('host_min',1),('rss_max',999999999999),('max_process_seconds',21601),('valid_until',99),('valid_until',float('nan')),('valid_until',100+32*86400),('minimum_interval',0),('max_launches',True),('restart_reasons',['crash']),('assets',{})]:
   with self.subTest(k=k):
    p=dict(self.p);p[k]=v
    with self.assertRaises(ServiceFault):validate(p,'test-install',now=200)
 def test_qualification_fault_cannot_authorize_production(self):
  p=dict(self.p);p.update(valid_until=100+3600,qualification_faults=['telemetry']);validate(p,'test-install',now=200)
  p['port']=11241
  with self.assertRaises(ServiceFault):validate(p,'test-install',now=200)
 def test_unapproved_template(self):
  with self.assertRaises(ServiceFault):validate(template('test-install'),'test-install',now=200)

class CoordinatorTests(unittest.TestCase):
 setUp=JournalTests.setUp
 claim=JournalTests.claim
 # Reuse a real SQLite authority, injected deterministic backend only.
 def fixture(self):
  import persistent_service as svc
  self.t=0;self.base=time.time();self.policy.update(valid_from=self.base-1,valid_until=self.base+5000,renew_seconds=60,minimum_interval=60,max_launches=10)
  self.path=self.root/'policy';self.path.write_text(json.dumps(self.policy));self.path.chmod(0o600);outer=self
  class Backend:
   def __init__(self):self.g=0;self.live=False;self.cleaned=False
   def start(self,limit):
    outer.assertEqual(limit,21600);self.g+=1;self.live=True;self.run_dir=outer.root/('gen'+str(self.g));self.run_dir.mkdir();(self.run_dir/'child.log').write_text('valid snapshot:');return self.identity()
   def ready(self,i):(self.run_dir/'readiness.json').write_text(json.dumps({'response':{'flash_timings':{'warm_prefix_reused':True},'usage':{'prompt_tokens':1}}}))
   def identity(self):return (100+self.g,200+self.g,self.g)
   def resources(self):
    outer.t+=10
    if getattr(outer,'fault',False):raise ServiceFault('CONTROLLED_TELEMETRY_LOSS')
    return {'host_available_bytes':9*1024**3,'rss_bytes':1024}
   def alive(self):return self.live
   def close_admission(self,i):self.drain_checks=0;return True
   def idle(self,i):self.drain_checks+=1;return self.drain_checks>2
   def stop_owned(self,i):self.live=False
   def exited(self,i):return not self.live
   def port_free(self):return not self.live
   def lock_released(self):return not self.live
   def cleanup(self):self.live=False;self.cleaned=True
  self.b=Backend();self.co=svc.Coordinator(self.j,self.path,lambda *args:self.b,clock=lambda:self.t,wall=lambda:self.base+self.t)
  return svc
 def test_four_generations_three_renewals_persistent(self):
  svc=self.fixture()
  with patch.object(svc,'verify',return_value=True),patch.object(svc.time,'sleep',return_value=None):self.co.run(max_generations=4)
  self.assertEqual(self.j.status()['launches'],4);self.assertEqual(self.j.meta()['state'],'STOPPED');self.assertTrue(self.b.cleaned);self.assertNotEqual(self.j.meta()['current'],self.j.meta()['prior'])
 def test_stop_during_scheduled_drain_survives_until_ack(self):
  svc=self.fixture()
  idle=self.b.idle
  def request_stop_while_busy(identity):
   result=idle(identity)
   if self.b.drain_checks==1:self.co.commands.put('stop')
   return result
  self.b.idle=request_stop_while_busy
  with patch.object(svc,'verify'),patch.object(svc.time,'sleep'):
   self.co.run(max_generations=2)
  self.assertEqual(self.b.drain_checks,3)
  self.assertEqual(self.j.status()['launches'],1)
  self.assertEqual(self.j.meta()['state'],'STOPPED')

 def test_stop_on_ack_or_during_owned_shutdown_blocks_relaunch(self):
  for moment in ('ack','reap'):
   with self.subTest(moment=moment),tempfile.TemporaryDirectory() as temp:
    self.root=P(temp).resolve()
    self.root.chmod(0o700)
    original_journal=self.j
    self.j=Journal(self.root,create=True)
    try:
     self.policy['installation']=self.j.meta()['installation']
     svc=self.fixture()
     idle=self.b.idle
     stop_owned=self.b.stop_owned
     def ack(identity):
      result=idle(identity)
      if result and moment=='ack':self.co.commands.put('stop')
      return result
     def reap(identity):
      stop_owned(identity)
      if moment=='reap':self.co.commands.put('stop')
     self.b.idle=ack
     self.b.stop_owned=reap
     with patch.object(svc,'verify'),patch.object(svc.time,'sleep'):
      self.co.run(max_generations=2)
     self.assertEqual(self.j.status()['launches'],1)
     self.assertEqual(self.j.meta()['state'],'STOPPED')
    finally:
     self.j.close()
     self.j=original_journal

 def test_early_restart_is_refused_without_sending_drain(self):
  svc=self.fixture()
  original=self.b.ready
  def queue_commands(identity):
   original(identity)
   self.co.commands.put(('restart',self.co.gen))
   self.co.commands.put('stop')
  self.b.ready=queue_commands
  close_admission=self.b.close_admission
  def close_after_stop(identity):
   self.assertTrue(self.co.commands.empty(),'early restart initiated drain before explicit stop')
   return close_admission(identity)
  self.b.close_admission=close_after_stop
  with patch.object(svc,'verify'),patch.object(svc.time,'sleep'):
   self.co.run(max_generations=2)
  self.assertEqual(self.j.status()['launches'],1)
  self.assertEqual(self.j.meta()['state'],'STOPPED')

 def test_backend_fault_latches_no_relaunch(self):
  svc=self.fixture();self.fault=True
  with patch.object(svc,'verify',return_value=True):
   with self.assertRaises(ServiceFault):self.co.run(max_generations=4)
  self.assertEqual(self.j.status()['launches'],1);self.assertTrue(self.j.marker.exists());self.assertTrue(self.b.cleaned)
 def test_unexpected_restart_after_crash_blocked(self):
  svc=self.fixture();self.claim()
  with patch.object(svc,'verify',return_value=True):
   with self.assertRaises(ServiceFault):self.co.run(max_generations=1)
  self.assertEqual(self.j.status()['launches'],0)
 def test_status_publication_failure_consumes_reservation(self):
  svc=self.fixture()
  with patch.object(svc,'verify',return_value=True),patch.object(svc,'atomic_json',side_effect=OSError('CONTROLLED_STATUS_FAILURE')):
   with self.assertRaises(OSError):self.co.run(max_generations=1)
  self.assertEqual(self.j.status()['launches'],1);self.assertTrue(self.j.marker.exists());self.assertEqual(self.b.g,0)
 def test_revocation_drains_then_latches(self):
  svc=self.fixture();original=self.b.resources
  def resource():
   data=original()
   if self.t>=20:
    p=dict(self.policy);p['revoked']=True;self.path.write_text(json.dumps(p));self.path.chmod(0o600)
   return data
  self.b.resources=resource
  with patch.object(svc,'verify',return_value=True),patch.object(svc.time,'sleep',return_value=None):
   with self.assertRaises(ServiceFault):self.co.run(max_generations=4)
  self.assertEqual(self.j.status()['launches'],1);self.assertTrue(self.b.cleaned);self.assertTrue(self.j.marker.exists())
 def test_status_during_owned_shutdown_does_not_false_fault(self):
  self.fixture();self.co.snapshot={'state':'DRAINING','shutdown_in_progress':True,'ownership_verified':False};self.co.b=self.b
  self.assertEqual(self.co.current_status()['state'],'DRAINING');self.assertTrue(self.co.commands.empty())
 def test_status_is_not_pidfile_proof(self):
  svc=self.fixture();self.co.snapshot={'state':'RUNNING'};self.co.identity=(9,9,9);self.co.b=self.b
  self.assertFalse(self.co.current_status()['ownership_verified'])


class ControlTests(unittest.TestCase):
 def test_real_private_socket_commands(self):
  import queue
  from persistent_service import Control,control
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();root.chmod(0o700);q=queue.Queue();server=Control(root,lambda:{'state':'RUNNING','generation':'fixture','ownership_verified':True},q);server.start()
   try:
    self.assertEqual(control(root,'status')['generation'],'fixture');self.assertEqual(control(root,'stop')['accepted'],'stop');self.assertEqual(q.get(timeout=1),'stop')
    self.assertIn('error',control(root,'arbitrary-signal',pid=1));self.assertIn('error',control(root,'qualification-fault',kind='child-exit'));self.assertTrue(q.empty())
   finally:server.close()
 def test_early_restart_gets_explicit_error_and_no_command(self):
  from persistent_service import Control,control
  with tempfile.TemporaryDirectory() as temp:
   root=P(temp).resolve()
   commands=queue.Queue()
   state={'ready':True,'generation':'fixture','operator_restart_not_before':time.time()+60}
   server=Control(root,lambda:state,commands)
   server.start()
   try:
    self.assertIn('restart too early',control(root,'restart')['error'])
    self.assertTrue(commands.empty())
    state['operator_restart_not_before']=time.time()-1
    self.assertEqual(control(root,'restart'),{'accepted':'restart'})
    self.assertEqual(commands.get(timeout=1),('restart','fixture'))
   finally:
    server.close()

 def test_stale_socket_never_silently_replaced(self):
  import queue,socket
  from persistent_service import Control
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();root.chmod(0o700)
   with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
    s.bind(str(root/'control.sock'));server=Control(root,lambda:{},queue.Queue())
    with self.assertRaises(ServiceFault):server.start()
 def test_readonly_state_not_pid_proof(self):
  from persistent_service import readonly
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();root.chmod(0o700);j=Journal(root,create=True);j.claim({'pid':os.getpid()});j.close();r=readonly(root);self.assertFalse(r['ownership_verified']);self.assertEqual(r['state'],'BLOCKED')


class WorkerTransportTests(unittest.TestCase):
 def test_owned_worker_rpc_cleanup_without_model(self):
  from service_backend import ProcessBackend
  root=P(__file__).resolve().parents[1]
  for name in ['warm-state','warm-tools-cache']:(root/name).mkdir(exist_ok=True)
  with tempfile.TemporaryDirectory() as t:
   out=P(t).resolve();out.chmod(0o700);probe=out/'synthetic-probe';probe.write_text('#!/usr/bin/python3\nimport json\nprint(json.dumps(dict(host_available_bytes=12884901888,rss_bytes=0,start_abstime=1)))\n');probe.chmod(0o700)
   p=template('synthetic-worker-no-model');p.update(coordinator_source='a'*40,approved=True,valid_from=time.time()-1,valid_until=time.time()+1000,runtime_root=str(root),model_root='/SYNTHETIC_NO_MODEL');p['assets']['probe']['path']=str(probe)
   path=out/'policy.json';path.write_text(json.dumps(p));path.chmod(0o600)
   b=ProcessBackend(p,out,{},lambda:None,path)
   try:
    self.assertTrue(b.process.is_alive());self.assertFalse(b.call('alive'));self.assertEqual(b.worker_identity['birth'],1)
   finally:b.cleanup()
   self.assertFalse(b.process.is_alive());self.assertEqual(b.process.exitcode,0)


class InstallationTests(unittest.TestCase):
 def test_partial_receipt_and_wrong_configuration_refused(self):
  import plistlib,hashlib
  from persistent_service import plist,validate_receipt
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();root.chmod(0o700);j=Journal(root,create=True);installation=j.meta()['installation'];j.close();policy=root/'policy';policy.write_text('{}');expected=plist(root,policy);staged=root/'LaunchAgent.staged.plist';staged.write_bytes(plistlib.dumps(expected));record={'phase':'PREPARED','uid':os.getuid(),'installation':installation,'label':expected['Label'],'plist_sha256':hashlib.sha256(staged.read_bytes()).hexdigest()};atomic_json(root/'qualification-launchagent.json',record)
   with self.assertRaises(ServiceFault):validate_receipt(root,policy)
   record['phase']='COMMITTED';atomic_json(root/'qualification-launchagent.json',record);validate_receipt(root,policy)
   expected['KeepAlive']=True;staged.write_bytes(plistlib.dumps(expected));record['plist_sha256']=hashlib.sha256(staged.read_bytes()).hexdigest();atomic_json(root/'qualification-launchagent.json',record)
   with self.assertRaises(ServiceFault):validate_receipt(root,policy)


class ManagerIdentityTests(unittest.TestCase):
 def test_registered_arguments_and_no_keepalive(self):
  from persistent_service import verify_registered_job
  expected={'ProgramArguments':['/usr/bin/env','-i','/usr/bin/python3','/PRIVATE/known.py']};text='\tprogram = /usr/bin/env\n\targuments = {\n\t\t/usr/bin/env\n\t\t-i\n\t\t/usr/bin/python3\n\t\t/PRIVATE/known.py\n\t}\n'
  self.assertTrue(verify_registered_job(text,expected))
  with self.assertRaises(ServiceFault):verify_registered_job(text.replace('known.py','foreign.py'),expected)
  with self.assertRaises(ServiceFault):verify_registered_job(text+'\tkeepalive = true\n',expected)


class AdditionalBoundaryTests(unittest.TestCase):
 def test_sqlite_companion_symlink_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();root.chmod(0o700);j=Journal(root,create=True);j.close();wal=root/'journal.sqlite3-wal'
   if wal.exists():wal.unlink()
   wal.symlink_to(root/'elsewhere')
   with self.assertRaises(ServiceFault):Journal(root)
 def test_production_installation_requires_distinct_receipt(self):
  from service_policy import installation_gate,BINARY,SOURCE
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();root.chmod(0o700);p=template('fixture');p.update(port=11241,coordinator_source='a'*40)
   with self.assertRaises(FileNotFoundError):installation_gate(root,p)
   record=dict(kind='flash-production-installation-v1',approved=False,complete=True,uid=os.getuid(),installation='fixture',state_root=str(root),runtime_root=str(P(p['runtime_root']).resolve()),native_source=SOURCE,native_binary_sha256=BINARY,coordinator_source=p['coordinator_source'],label='net.kingdomdesigns.flash-ios.service',port=11241);atomic_json(root/'production-installation.json',record)
   with self.assertRaises(ServiceFault):installation_gate(root,p)
   record['approved']=True;atomic_json(root/'production-installation.json',record);self.assertIsInstance(installation_gate(root,p),str) # synthetic receipt only; no port/process/launchd operation


class SpawnBoundaryTests(unittest.TestCase):
 def test_authorization_expires_before_spawn_no_child(self):
  from supervise_qualified_serve import supervise,HOST_MIN
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve()
   def expired():raise ServiceFault('policy expired at spawn boundary')
   r=supervise([sys.executable,'-c','raise RuntimeError("must not run")'],os.environ.copy(),root/'run',lambda pid:{'host_available_bytes':HOST_MIN,'rss_bytes':0,'start_abstime':1},lock_path=root/'lock',pre_spawn=expired)
   self.assertFalse(r['model_started']);self.assertIn('policy expired',r['detail'])
 def test_fresh_memory_after_authorization(self):
  from supervise_qualified_serve import supervise,HOST_MIN
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();calls=[]
   def sample(pid):calls.append(pid);return {'host_available_bytes':HOST_MIN if len(calls)==1 else HOST_MIN-1,'rss_bytes':0,'start_abstime':1}
   r=supervise([sys.executable,'-c','pass'],os.environ.copy(),root/'run',sample,lock_path=root/'lock',pre_spawn=lambda:None)
   self.assertFalse(r['model_started']);self.assertEqual(calls,[0,0])


class ReconciliationTests(unittest.TestCase):
 def test_unidentified_reservation_cannot_be_acknowledged_automatically(self):
  from persistent_service import prove_unreaped_models_gone
  with self.assertRaises(ServiceFault):prove_unreaped_models_gone({},[{'identity':None}])
 def test_saved_pid_birth_is_only_a_refusal_not_adoption(self):
  from persistent_service import prove_unreaped_models_gone
  import subprocess
  policy={'assets':{'probe':{'path':'/SYNTHETIC_PROBE'}}};row={'identity':json.dumps([os.getpid(),123,1])}
  with patch('subprocess.run',return_value=subprocess.CompletedProcess([],0,stdout=json.dumps({'start_abstime':123}))),patch('os.kill') as exists:
   with self.assertRaises(ServiceFault):prove_unreaped_models_gone(policy,[row])
   exists.assert_called_once_with(os.getpid(),0)


class CorruptionLatchTests(unittest.TestCase):
 def test_corrupt_start_creates_marker_without_model(self):
  import persistent_service as service
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();root.chmod(0o700);(root/'journal.sqlite3').write_bytes(b'CORRUPT');(root/'journal.sqlite3').chmod(0o600)
   with patch('sys.argv',['flash-service','--root',str(root),'--policy',str(root/'NO_APPROVAL'),'start','--foreground']),patch.object(service,'local_root',return_value=root),contextlib.redirect_stdout(__import__('io').StringIO()):
    self.assertEqual(service.main(),3)
   self.assertTrue((root/'fault.blocked').exists())


class ReadonlyIdentityTests(unittest.TestCase):
 def test_check_status_rejects_wrong_journal_mode(self):
  from persistent_service import readonly
  with tempfile.TemporaryDirectory() as t:
   root=P(t).resolve();root.chmod(0o700);j=Journal(root,create=True);j.close();(root/'journal.sqlite3').chmod(0o644)
   with self.assertRaises(ServiceFault):readonly(root)

if __name__=='__main__':unittest.main()
