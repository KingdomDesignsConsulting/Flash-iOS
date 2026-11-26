"""No-model adapter refusal checks; never use production or actual model locks."""
import contextlib,io,json,os,pathlib,socket,tempfile,time,unittest
from unittest.mock import patch
import native_drain_backend as nb
import supervised_renewal as renewal
class GuardTests(unittest.TestCase):
 def backend(self):
  b=object.__new__(nb.NativeDrainBackend);b.thread=None;b.lock_released=lambda:True;b.verify_launch=lambda:None;return b
 def test_unexpected_listener_refused_without_launch(self):
  with socket.socket() as s:
   s.bind(('127.0.0.1',0));s.listen(1)
   with patch.object(nb,'PORT',s.getsockname()[1]):
    b=self.backend()
    with self.assertRaises(renewal.Blocked):b.start(21600)
 def test_wrong_binary_refused_without_gpu_or_launch(self):
  with tempfile.TemporaryDirectory() as t:
   b=self.backend();b.port_free=lambda:True;b.binary=pathlib.Path(t)/'fake';b.binary.write_text('synthetic');b.binary_sha='0'*64
   with patch.object(nb,'wait_gpu',side_effect=AssertionError('GPU gate must not be reached')):
    with self.assertRaises(renewal.Blocked):b.start(21600)
 def test_production_run_and_stop_remain_blocked(self):
  with tempfile.TemporaryDirectory() as t:
   root=pathlib.Path(t);policy=root/'p.json';d=renewal.example();d.update(approved=True,valid_from=time.time()-1,valid_until=time.time()+1000,candidate_manifest_sha256='a'*64,model_manifest_sha256='b'*64);policy.write_text(json.dumps(d));policy.chmod(0o600)
   for mode in ['--run','--stop-owned']:
    out=root/mode[2:]
    with patch('sys.argv',['renewal',mode,'--policy',str(policy),'--out',str(out)]),patch.object(renewal,'artifacts',return_value=True),contextlib.redirect_stdout(io.StringIO()):
     self.assertEqual(renewal.main(),3)
    result=json.loads((out/'result.json').read_text());self.assertFalse(result['native_model_started']);self.assertIn('no model start/stop',result['reason'])
if __name__=='__main__':unittest.main()
