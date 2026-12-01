"""Private SQLite/FULL operational authority. Never signal from saved PIDs."""
import contextlib,json,os,pathlib,sqlite3,stat,subprocess,sys,time,uuid
P=pathlib.Path
_acl_cache={}
class ServiceFault(RuntimeError):pass
def require(v,why):
 if not v:raise ServiceFault(why)
def private_dir(root):
 root=P(root).absolute();require(not root.is_symlink(),'symlink service root');s=root.stat();require(stat.S_ISDIR(s.st_mode) and s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o700,'service directory must be owner0700')
 for parent in root.parents:require(not parent.is_symlink(),'symlink ancestor')
 identity=(s.st_ino,s.st_ctime_ns,s.st_mode,s.st_uid)
 if sys.platform=='darwin' and _acl_cache.get(str(root))!=identity:
  acl=subprocess.run(['/bin/ls','-lde',str(root)],capture_output=True,text=True,check=True).stdout.splitlines()[1:]
  require(not any(' allow ' in line for line in acl),'unexpected allow ACL on private service directory');_acl_cache[str(root)]=identity
 return root

def atomic_json(path,data):
 path=P(path);root=private_dir(path.parent);tmp=root/('.status-'+uuid.uuid4().hex)
 def destination():
  if path.exists() or path.is_symlink():
   s=path.lstat();require(stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o600,'unsafe atomic state target')
 destination()
 fd=os.open(tmp,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
 try:
  with os.fdopen(fd,'w') as f:json.dump(data,f);f.write('\n');f.flush();os.fsync(f.fileno())
  destination();os.replace(tmp,path);d=os.open(root,os.O_RDONLY)
  try:os.fsync(d)
  finally:os.close(d)
 finally:
  if tmp.exists():tmp.unlink()
def check_database_files(path):
 path=P(path)
 for index,p in enumerate([path,P(str(path)+'-wal'),P(str(path)+'-shm')]):
  if p.exists() or p.is_symlink():
   s=p.lstat();require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o600,'unsafe SQLite file ownership/type/mode')
  else:require(index!=0,'missing journal')

class Journal:
 def __init__(self,root,create=False):
  self.root=private_dir(root);self.path=self.root/'journal.sqlite3';self.marker=self.root/'fault.blocked'
  if create:
   fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_NOFOLLOW,0o600);os.close(fd)
  require(self.path.exists() and not self.path.is_symlink(),'missing/unsafe journal; explicit provisioning required')
  s=self.path.stat();require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o600,'unsafe journal ownership/mode/type');self.inode=s.st_ino;self.companions()
  self.db=sqlite3.connect(str(self.path),timeout=1,isolation_level=None);self.db.row_factory=sqlite3.Row
  try:
   require(self.db.execute('PRAGMA quick_check').fetchone()[0]=='ok','journal corruption')
   self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL');self.db.execute('PRAGMA fullfsync=ON')
   if create:
    self.db.executescript('''BEGIN IMMEDIATE;
CREATE TABLE meta(id INTEGER PRIMARY KEY CHECK(id=1), installation TEXT NOT NULL, state TEXT NOT NULL, policy TEXT, highwall REAL NOT NULL, current TEXT, prior TEXT, owner TEXT);
CREATE TABLE launches(id INTEGER PRIMARY KEY, generation TEXT UNIQUE NOT NULL, wall REAL NOT NULL, policy TEXT NOT NULL, identity TEXT, ready INTEGER NOT NULL DEFAULT 0, reaped INTEGER NOT NULL DEFAULT 0);
CREATE TABLE events(id INTEGER PRIMARY KEY, wall REAL NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE faults(id INTEGER PRIMARY KEY, wall REAL NOT NULL, reason TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'SAFETY', acknowledged REAL);
COMMIT;''')
    self.db.execute('INSERT INTO meta VALUES(1,?,\'STOPPED\',NULL,?,NULL,NULL,NULL)',(str(uuid.uuid4()),time.time()))
   require(self.db.execute('SELECT count(*) FROM meta').fetchone()[0]==1,'journal schema/installation missing')
   # Opening/last-reader WAL recovery may briefly race read-only status clients.
   # Only initialization waits; competing authority writes still fail closed.
   self.db.execute('PRAGMA busy_timeout=0')
  except Exception:
   self.db.close();raise
 def close(self):self.db.close()
 def companions(self):check_database_files(self.path)
 def guard(self):
  private_dir(self.root);self.companions();require(not self.path.is_symlink() and self.path.stat().st_ino==self.inode,'journal replaced');require(self.path.stat().st_uid==os.getuid() and stat.S_IMODE(self.path.stat().st_mode)==0o600,'journal ownership changed')
 @contextlib.contextmanager
 def tx(self):
  self.guard();self.db.execute('BEGIN IMMEDIATE')
  try:yield;self.guard();self.db.execute('COMMIT')
  except BaseException:
   if self.db.in_transaction:self.db.execute('ROLLBACK')
   raise
 def clock(self,now):
  with self.tx():
   require(now>=self.meta()['highwall'],'persistent wall clock moved backward');self.db.execute('UPDATE meta SET highwall=? WHERE id=1',(now,))
 def meta(self):return dict(self.db.execute('SELECT * FROM meta').fetchone())
 def event(self,kind,payload):self.db.execute('INSERT INTO events(wall,kind,payload) VALUES(?,?,?)',(time.time(),kind,json.dumps(payload)))
 def transition(self,state,kind,**payload):
  with self.tx():self.db.execute('UPDATE meta SET state=? WHERE id=1',(state,));self.event(kind,payload)
 def claim(self,owner):
  require(not (self.marker.exists() or self.marker.is_symlink()),'durable fault marker; operator acknowledgment required')
  with self.tx():
   m=self.meta();require(m['state']=='STOPPED' and not self.db.execute('SELECT 1 FROM faults WHERE acknowledged IS NULL').fetchone(),'unclean/faulted prior state: '+m['state'])
   self.db.execute('UPDATE meta SET state=\'VERIFYING\',owner=? WHERE id=1',(json.dumps(owner),));self.event('coordinator_claimed',owner)
 def fault(self,reason,category='SAFETY'):
  # A secondary durable marker also covers corrupt/unwritable SQLite. No retry.
  try:atomic_json(self.marker,{'reason':str(reason),'category':category,'at':time.time()})
  finally:
   with self.tx():self.db.execute('UPDATE meta SET state=\'FAULTED\' WHERE id=1');self.db.execute('INSERT INTO faults(wall,reason,category) VALUES(?,?,?)',(time.time(),str(reason),category));self.event('fault',{'reason':str(reason),'category':category})
 def acknowledge(self,note,verify):
  require(isinstance(note,str) and len(note.strip())>=8,'explicit acknowledgment note required');verify()
  with self.tx():
   # Acknowledgment cannot adopt or reset launch history, and never launches.
   self.db.execute('UPDATE faults SET acknowledged=? WHERE acknowledged IS NULL',(time.time(),));self.db.execute("UPDATE meta SET state='STOPPED',owner=NULL WHERE id=1");self.event('operator_acknowledged',{'uid':os.getuid(),'note':note})
  if self.marker.exists():self.marker.unlink();d=os.open(self.root,os.O_RDONLY);os.fsync(d);os.close(d)
 def reserve(self,policy,policy_hash,wall=None):
  now=time.time() if wall is None else wall
  with self.tx():
   m=self.meta();require(not (self.marker.exists() or self.marker.is_symlink()) and m['state'] in ('VERIFYING','STOPPED'),'not launchable')
   require(now>=m['highwall'],'wall clock moved backward')
   require(policy['valid_from']<=now<policy['valid_until'] and not policy['revoked'],'authorization expired/revoked')
   n,last=self.db.execute('SELECT count(*),max(wall) FROM launches').fetchone();require(n<policy['max_launches'],'persistent launch budget exhausted')
   if last is not None:require(now-last>=policy['minimum_interval'],'launch frequency exceeded')
   rolling=self.db.execute('SELECT count(*) FROM launches WHERE wall>?',(now-policy['rolling_seconds'],)).fetchone()[0];require(rolling<policy['rolling_launches'],'rolling launch budget exhausted')
   gen=str(uuid.uuid4());self.db.execute('INSERT INTO launches(generation,wall,policy) VALUES(?,?,?)',(gen,now,policy_hash));self.db.execute("UPDATE meta SET state='STARTING',policy=?,highwall=? WHERE id=1",(policy_hash,now));self.event('launch_reserved',{'generation':gen,'policy_sha256':policy_hash,'authorization':policy});return gen
 def child(self,gen,identity):
  with self.tx():
   row=self.db.execute('SELECT ready,reaped FROM launches WHERE generation=?',(gen,)).fetchone();require(row is not None and not row['ready'] and not row['reaped'] and self.meta()['state']=='STARTING','invalid child transition');require(isinstance(identity,(tuple,list)) and len(identity)==3 and all(type(x) is int and x>0 for x in identity),'invalid child identity')
   self.db.execute('UPDATE launches SET identity=? WHERE generation=?',(json.dumps(identity),gen));self.event('child_identified',{'generation':gen,'identity':identity})
 def ready(self,gen,details):
  with self.tx():
   m=self.meta();row=self.db.execute('SELECT identity,ready,reaped FROM launches WHERE generation=?',(gen,)).fetchone();require(m['state']=='STARTING' and row is not None and row['identity'] is not None and not row['ready'] and not row['reaped'],'invalid readiness transition');self.db.execute('UPDATE launches SET ready=1 WHERE generation=?',(gen,));self.db.execute("UPDATE meta SET state='RUNNING',prior=current,current=? WHERE id=1",(gen,));self.event('generation_ready',dict(generation=gen,**details))
 def reaped(self,gen,details):
  with self.tx():self.db.execute('UPDATE launches SET reaped=1 WHERE generation=?',(gen,));self.db.execute("UPDATE meta SET state='VERIFYING' WHERE id=1");self.event('child_reaped',dict(generation=gen,**details))
 def cleanup_record(self,gen,evidence):
  with self.tx():self.db.execute('UPDATE launches SET reaped=1 WHERE generation=?',(gen,));self.event('fault_cleanup_reaped',dict(generation=gen,evidence=evidence))
 def status(self):
  self.guard();m=self.meta();m['launches']=self.db.execute('SELECT count(*) FROM launches').fetchone()[0];m['faults']=[dict(x) for x in self.db.execute('SELECT * FROM faults ORDER BY id')];m['fault_marker']=self.marker.exists();return m
