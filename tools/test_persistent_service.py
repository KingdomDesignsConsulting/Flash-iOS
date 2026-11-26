import contextlib,json,os,pathlib,sqlite3,subprocess,sys,tempfile,time,unittest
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
    self.assertIn('error',control(root,'arbitrary-signal',pid=1))
   finally:server.close()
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

if __name__=='__main__':unittest.main()
