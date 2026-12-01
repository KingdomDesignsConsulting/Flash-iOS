"""Real SQLite locks: bounded opening tolerance, fail-closed write contention."""
import pathlib,sqlite3,tempfile,threading,time,unittest
from service_journal import Journal

class JournalOpenTests(unittest.TestCase):
 def test_short_initialization_lock_and_zero_write_wait(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=pathlib.Path(tmp).resolve();root.chmod(0o700)
   first=Journal(root,create=True);first.close()
   lock=sqlite3.connect(str(root/'journal.sqlite3'),check_same_thread=False,isolation_level=None)
   lock.execute('PRAGMA locking_mode=EXCLUSIVE');lock.execute('BEGIN EXCLUSIVE')
   def release():
    time.sleep(.1);lock.execute('ROLLBACK');lock.close()
   t=threading.Thread(target=release);t.start()
   try:
    j=Journal(root)
    try:self.assertEqual(j.db.execute('PRAGMA busy_timeout').fetchone()[0],0)
    finally:j.close()
   finally:t.join()
 def test_persistent_initialization_lock_refused(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=pathlib.Path(tmp).resolve();root.chmod(0o700)
   first=Journal(root,create=True);first.close()
   lock=sqlite3.connect(str(root/'journal.sqlite3'),isolation_level=None)
   lock.execute('PRAGMA locking_mode=EXCLUSIVE');lock.execute('BEGIN EXCLUSIVE')
   try:
    with self.assertRaises(sqlite3.OperationalError):Journal(root)
   finally:lock.execute('ROLLBACK');lock.close()

if __name__=='__main__':unittest.main()
