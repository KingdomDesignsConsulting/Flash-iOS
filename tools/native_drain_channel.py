"""Private inherited AF_UNIX drain capability. No HTTP or PID signaling.
One instance per owned supervisor generation. No ACK inferred from HTTP,
timeouts, socket closure, or model log messages.
"""
import math,select,socket,threading,time

class DrainError(RuntimeError): pass

class DrainChannel:
    def __init__(self):
        self._parent,self._child=socket.socketpair(socket.AF_UNIX,socket.SOCK_STREAM)
        self._parent.setblocking(False)
        self._lock=threading.RLock()
        self._state='STARTING'
        self.child=None

    def child_fd(self):
        with self._lock:
            if self.child is not None or self._child.fileno()<0:
                raise DrainError('descriptor already consumed')
            return self._child.fileno()

    def attach(self,child):
        with self._lock:
            if self.child is not None:raise DrainError('channel already attached')
            self.child=child
            self._child.close()

    def close_child(self):
        with self._lock:self._child.close()

    def _read(self,expected):
        if self.child is None or self.child.poll() is not None:
            self._state='FAILED';raise DrainError('owned child absent or exited')
        try:data=self._parent.recv(2)
        except BlockingIOError:return False
        except OSError as e:
            self._state='FAILED';raise DrainError('control receive failed') from e
        if data!=expected:
            self._state='FAILED';raise DrainError('invalid or closed control channel')
        return True

    def ready(self,timeout):
        if not math.isfinite(timeout) or timeout<=0:raise DrainError('invalid timeout')
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            with self._lock:
                if self._state!='STARTING':raise DrainError('invalid ready state')
                if self.child is not None and self._read(b'R'):
                    self._state='READY';return
            time.sleep(min(.025,max(0,deadline-time.monotonic())))
        raise DrainError('listener readiness deadline')

    def request(self):
        with self._lock:
            if self._state in ('DRAINING','ACK'):return
            if self._state!='READY' or self.child is None or self.child.poll() is not None:
                raise DrainError('drain requires live ready child')
            readable,_,_=select.select([self._parent],[],[],0)
            if readable:
                self._state='FAILED';raise DrainError('unexpected control data before drain')
            try:
                if self._parent.send(b'D')!=1:raise DrainError('short control write')
            except Exception:
                self._state='FAILED';raise
            self._state='DRAINING'

    def idle(self):
        with self._lock:
            if self._state=='ACK':
                if self.child.poll() is not None:raise DrainError('child exited after ACK')
                return True
            if self._state!='DRAINING':raise DrainError('drain not requested')
            if not self._read(b'A'):return False
            self._state='ACK';return True

    def acknowledged(self):
        with self._lock:return self._state=='ACK'

    def close(self):
        with self._lock:
            self._child.close();self._parent.close()
            self._state='CLOSED'
