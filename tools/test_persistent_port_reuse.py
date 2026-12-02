"""No-model regression: TIME_WAIT is not a listener or ownership proof."""
import socket,unittest
from unittest.mock import patch
from native_drain_backend import NativeDrainBackend
from persistent_service import require_port_free
from service_journal import ServiceFault

class PortReuseTests(unittest.TestCase):
 def test_recently_closed_accepted_connection(self):
  with socket.socket() as listener:
   listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
   listener.bind(('127.0.0.1',0));port=listener.getsockname()[1];listener.listen()
   with socket.create_connection(('127.0.0.1',port)) as client:
    accepted,_=listener.accept()
    accepted.shutdown(socket.SHUT_WR)
    self.assertEqual(client.recv(1),b'')
    accepted.close()
  require_port_free(port)
  with patch('native_drain_backend.PORT',port):self.assertTrue(NativeDrainBackend.port_free(None))
 def test_live_exact_listener_refused(self):
  with socket.socket() as listener:
   listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
   listener.bind(('127.0.0.1',0));listener.listen()
   port=listener.getsockname()[1]
   with self.assertRaises((OSError,ServiceFault)):require_port_free(port)
   with patch('native_drain_backend.PORT',port):self.assertFalse(NativeDrainBackend.port_free(None))
 def test_live_wildcard_listener_refused(self):
  with socket.socket() as listener:
   listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
   listener.bind(('0.0.0.0',0));listener.listen()
   port=listener.getsockname()[1]
   with self.assertRaises((OSError,ServiceFault)):require_port_free(port)
   with patch('native_drain_backend.PORT',port):self.assertFalse(NativeDrainBackend.port_free(None))

if __name__=='__main__':unittest.main()
