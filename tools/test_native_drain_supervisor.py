"""Real C barrier + existing supervisor, tiny processes only, no model files."""
import os,pathlib,tempfile,threading,time,unittest
from test_native_drain import DrainTests
from native_drain_channel import DrainChannel,DrainError
from supervise_qualified_serve import supervise,HOST_MIN,RSS_MAX
class SupervisedDrainTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):DrainTests.setUpClass.__func__(cls)
 @classmethod
 def tearDownClass(cls):DrainTests.tearDownClass.__func__(cls)
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.out=pathlib.Path(self.temp.name);self.c=DrainChannel();self.addCleanup(self.c.close);self.stop=threading.Event();self.r={}
 def launch(self,sample=None,max_seconds=3):
  def good(pid):return dict(host_available_bytes=HOST_MIN,rss_bytes=1,start_abstime=1)
  def run():self.r.update(supervise([str(self.exe)],os.environ.copy(),self.out/'run',sample or good,interval=.05,max_seconds=max_seconds,lock_path=self.out/'lock',stop=self.stop,drain_channel=self.c))
  self.t=threading.Thread(target=run);self.t.start()
  def cleanup():self.stop.set();self.t.join(5)
  self.addCleanup(cleanup)
 def test_clean_ack_owned_stop(self):
  self.launch();self.c.ready(3);self.c.request();end=time.monotonic()+3
  while not self.c.idle():
   if time.monotonic()>end:self.fail('ACK timeout')
   time.sleep(.01)
  self.stop.set();self.t.join(5);self.assertFalse(self.t.is_alive());self.assertEqual(self.r['stop_reason'],'drained_renewal');self.assertIsNotNone(self.c.child.poll())
 def test_resource_failure_no_ack_or_restart(self):
  def sample(pid):return dict(host_available_bytes=HOST_MIN-(pid!=0),rss_bytes=1,start_abstime=1)
  self.launch(sample);self.t.join(5);self.assertFalse(self.t.is_alive());self.assertEqual(self.r['stop_reason'],'host_reserve');self.assertFalse(self.c.acknowledged());self.assertIsNotNone(self.c.child.poll())
 def test_telemetry_failure_no_ack_or_restart(self):
  def sample(pid):
   if pid:raise RuntimeError('CONTROLLED_TELEMETRY_LOSS')
   return dict(host_available_bytes=HOST_MIN,rss_bytes=0,start_abstime=0)
  self.launch(sample);self.t.join(5);self.assertEqual(self.r['stop_reason'],'telemetry_unavailable');self.assertFalse(self.c.acknowledged())
 def test_hard_deadline_without_ack(self):
  self.launch(max_seconds=.1);self.t.join(5);self.assertEqual(self.r['stop_reason'],'lifetime_deadline');self.assertFalse(self.c.acknowledged());self.assertIsNotNone(self.c.child.poll())
if __name__=='__main__':unittest.main()
