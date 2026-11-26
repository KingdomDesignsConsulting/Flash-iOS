"""Compile the actual C barrier without Metal; test real socket/process races.
Never opens production or model files. Each fixture owns and reaps its child.
"""
import os,pathlib,select,shutil,socket,subprocess,tempfile,time,unittest
from native_drain_channel import DrainChannel,DrainError
ROOT=pathlib.Path(__file__).resolve().parents[1]

class DrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.exe=pathlib.Path(cls.tmp.name)/'drain-harness'
        cc=shutil.which('clang') or shutil.which('cc')
        if not cc:raise RuntimeError('C compiler required')
        subprocess.run([cc,'-std=c11','-D_POSIX_C_SOURCE=200809L','-Wall','-Wextra','-Werror',
                        '-I',str(ROOT/'metal_infer'),str(ROOT/'tools/native_drain_harness.c'),
                        '-o',str(cls.exe)],check=True)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def spawn(self):
        channel=DrainChannel()
        self.addCleanup(channel.close)
        fd=channel.child_fd()
        p=subprocess.Popen([str(self.exe)],env={**os.environ,'FLASH_SERVE_DRAIN_FD':str(fd)},
                           pass_fds=(fd,),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        def reap():
            if p.poll() is None:
                p.terminate()
                try:p.wait(3)
                except subprocess.TimeoutExpired:p.kill();p.wait(3)
            p.stdout.close();p.stderr.close()
        self.addCleanup(reap)
        channel.attach(p)
        self.assertTrue(select.select([p.stdout],[],[],3)[0],'listener did not report port')
        port=int(p.stdout.readline())
        channel.ready(3)
        return p,channel,port

    def connect(self,port):
        sock=socket.create_connection(('127.0.0.1',port),timeout=3)
        self.addCleanup(sock.close);return sock

    def ack(self,c,port):
        end=time.monotonic()+3
        while time.monotonic()<end:
            if c.idle():break
            time.sleep(.01)
        else:self.fail('no native ACK')
        self.assertTrue(c.acknowledged())
        with self.assertRaises(OSError):
            with socket.create_connection(('127.0.0.1',port),timeout=.3):pass

    def test_idle(self):
        p,c,port=self.spawn()
        c.request();c.request();self.ack(c,port)
        self.assertIsNone(p.poll(),'ACK must park until owned stop')

    def test_active_and_queued(self):
        p,c,port=self.spawn();active=self.connect(port)
        active.sendall(b'P');self.assertEqual(active.recv(1),b'B')
        queued=self.connect(port);queued.sendall(b'P')
        c.request();self.assertFalse(c.idle(),'ACK while admitted request active')
        active.sendall(b'F');self.assertEqual(active.recv(1),b'C')
        self.assertEqual(active.recv(1),b'');self.ack(c,port)
        try:data=queued.recv(1)
        except ConnectionResetError:data=b''
        self.assertNotEqual(data,b'B','queued request admitted after drain')
        self.assertIsNone(p.poll())

    def test_incomplete_request_refused(self):
        p,c,port=self.spawn();sock=self.connect(port)
        # Race deliberately allowed: if the listener has already closed,
        # reset is safe too. No request may enter the handler after D.
        c.request()
        try:
            sock.sendall(b'P')
            got=sock.recv(1)
            self.assertIn(got,(b'X',b''))
        except (BrokenPipeError,ConnectionResetError):pass
        self.ack(c,port)

    def test_simultaneous_control_and_listener_readiness(self):
        import signal
        p,c,port=self.spawn()
        os.kill(p.pid,signal.SIGSTOP)
        try:
            queued=self.connect(port);queued.sendall(b'P');c.request()
        finally:os.kill(p.pid,signal.SIGCONT)
        self.ack(c,port)
        try:data=queued.recv(1)
        except ConnectionResetError:data=b''
        self.assertNotEqual(data,b'B')

    def test_invalid_command_no_ack(self):
        p,c,port=self.spawn();c._parent.sendall(b'Z')
        self.assertEqual(p.wait(3),7)
        with self.assertRaises(DrainError):c.request()
        self.assertFalse(c.acknowledged())

    def test_peer_lost(self):
        p,c,port=self.spawn();c.close()
        self.assertEqual(p.wait(3),7)
        self.assertFalse(c.acknowledged())

    def test_missing_or_malformed_descriptor(self):
        for value in (None,'','0','-1','3x','99999999'):
            with self.subTest(value=value):
                env=dict(os.environ);env.pop('FLASH_SERVE_DRAIN_FD',None)
                if value is not None:env['FLASH_SERVE_DRAIN_FD']=value
                self.assertEqual(subprocess.run([str(self.exe)],env=env,timeout=3).returncode,2)

    def test_child_exits_before_ack(self):
        p,c,port=self.spawn();c.request();p.terminate();p.wait(3)
        with self.assertRaises(DrainError):c.idle()

    def test_child_exits_after_ack(self):
        p,c,port=self.spawn();c.request();self.ack(c,port);p.terminate();p.wait(3)
        with self.assertRaises(DrainError):c.idle()

    def test_unexpected_child_control_byte(self):
        c=DrainChannel();self.addCleanup(c.close)
        class Owned:
            def poll(self):return None
        # A connected unrelated endpoint cannot manufacture valid readiness.
        c._child.sendall(b'X');c.attach(Owned())
        with self.assertRaises(DrainError):c.ready(1)

    def test_no_drain_without_ready(self):
        c=DrainChannel();self.addCleanup(c.close)
        with self.assertRaises(DrainError):c.request()
        with self.assertRaises(DrainError):c.idle()

if __name__=='__main__':unittest.main()
