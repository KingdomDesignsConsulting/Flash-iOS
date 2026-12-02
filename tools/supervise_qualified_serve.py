#!/usr/bin/env python3
"""Opt-in candidate-only supervisor. Never inventories/kills unrelated processes."""
import argparse,errno,fcntl,hashlib,json,math,os,pathlib,re,signal,socket,stat,subprocess,threading,time
GIB=1024**3
HOST_MIN=6*GIB
RSS_MAX=16*GIB
LOCK=pathlib.Path('/private/tmp')/f'flash-ios-qualified-model-{os.getuid()}.lock'
def require_port_free(port):
    """Require a free loopback listener while allowing recently closed TCP connections."""
    address = ('127.0.0.1', port)
    # On macOS a reusable specific-address bind can coexist with a wildcard
    # listener. The connect check detects that listener before binding.
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(address) != errno.ECONNREFUSED:
            raise OSError(errno.EADDRINUSE, 'port occupied or listener absence unverified')
    with socket.socket() as candidate:
        candidate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        candidate.bind(address)

def telemetry(probe,pid):
    result=subprocess.run([str(probe),str(pid)],capture_output=True,text=True,timeout=3,check=True)
    data=json.loads(result.stdout)
    for k in ['host_available_bytes','rss_bytes','start_abstime']:
        if type(data.get(k)) is not int or data[k]<0:raise ValueError('invalid '+k)
    if pid and not data['start_abstime']:raise ValueError('missing process birth identity')
    return data

def supervise(command,env,out,sample,*,interval=0.5,max_seconds=21600,lock_path=LOCK,stop=None,cwd=None,drain_channel=None,pre_spawn=None):
    """sample(pid) injection exists for no-model tests, never a CLI bypass."""
    if not math.isfinite(interval) or not 0.05<=interval<=1:raise ValueError('interval must be0.05..1s')
    if not math.isfinite(max_seconds) or not 0<max_seconds<=21600:raise ValueError('invalid lifetime')
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    report=dict(status='BLOCKED',model_started=False,command=command,started=time.time(),samples=0,cwd=str(pathlib.Path(cwd).resolve()) if cwd else str(pathlib.Path.cwd()))
    child=None;lockfd=None;stop=stop or threading.Event()
    def save():
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        lockfd=os.open(lock_path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        info=os.fstat(lockfd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid():raise ValueError('unsafe lock owner/type')
        fcntl.flock(lockfd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        first=sample(0)
        if first['host_available_bytes']<HOST_MIN:raise ValueError('prelaunch host reserve')
        report['prelaunch']=first
        # The child inherits the same lock: parent death does not release it
        # while the model is still alive. The supervisor never unlinks the lock.
        with (out/'child.log').open('x') as log,(out/'telemetry.jsonl').open('x') as trace:
            child_env=dict(env)
            child_env.pop("FLASH_SERVE_DRAIN_FD",None)
            child_fds=(lockfd,)
            if drain_channel is not None:
                fd=drain_channel.child_fd()
                child_env["FLASH_SERVE_DRAIN_FD"]=str(fd)
                child_fds+=(fd,)
            if pre_spawn is not None:
                pre_spawn()
                current=sample(0)
                if current['host_available_bytes']<HOST_MIN:raise ValueError('prelaunch host reserve after authorization')
                report['prelaunch']=current
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   env=child_env,start_new_session=True,pass_fds=child_fds,cwd=cwd)
            if drain_channel is not None:drain_channel.attach(child)
            report.update(model_started=True,pid=child.pid,status='RUNNING');save()
            begin=time.monotonic();birth=None
            while child.poll() is None:
                if time.monotonic()-begin>=max_seconds:report['stop_reason']='lifetime_deadline';break
                if stop.is_set():
                    report['stop_reason']='drained_renewal' if drain_channel is not None and drain_channel.acknowledged() else 'operator_cancel'
                    break
                try:
                    data=sample(child.pid)
                    if birth is None:birth=data['start_abstime']
                    if birth!=data['start_abstime']:raise ValueError('child identity changed')
                    trace.write(json.dumps(dict(at=time.time(),**data))+'\n');trace.flush();report['samples']+=1
                    if data['host_available_bytes']<HOST_MIN:report['stop_reason']='host_reserve';break
                    if data['rss_bytes']>=RSS_MAX:report['stop_reason']='process_rss';break
                except Exception as e:
                    if child.poll() is not None:break
                    report['stop_reason']='telemetry_unavailable';report['detail']=str(e);break
                stop.wait(interval)
            if child.poll() is None:
                # Only our Popen child/new process group. No discovery or takeover.
                try:os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:os.killpg(child.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    child.wait(timeout=3)
            report['exit']=child.returncode
            report['status']='STOPPED' if report.get('stop_reason') else ('EXITED' if child.returncode==0 else 'CHILD_FAILED')
    except Exception as e:
        report['detail']=str(e)
        if child is not None and child.poll() is None:
            try:os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            child.wait(timeout=3)
    finally:
        try:
            report['ended']=time.time();save()
        finally:
            if drain_channel is not None:drain_channel.close_child()
            if lockfd is not None:os.close(lockfd)
    return report

def validate_production_plan(path,binary,model,root,now=None):
    """Explicit operator authorization record, not independent release qualification.
    Preparation never creates an authorized record. No process/endpoint access.
    """
    path=pathlib.Path(path);now=time.time() if now is None else now
    info=path.lstat()
    if path.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode&0o022:
        raise ValueError('unsafe production authorization file')
    data=json.loads(path.read_text())
    required=['production_cutover_authorized','recovery_policy_accepted','complete_backup_verified','canary_accepted']
    if not all(data.get(k) is True for k in required):raise ValueError('unaccepted production gate')
    if data.get('port')!=11241 or data.get('operator_uid')!=os.getuid():raise ValueError('production ownership/port')
    expires=data.get('expires_unix')
    if type(expires) not in [int,float] or not math.isfinite(expires) or not now<expires<=now+21600:raise ValueError('expired/unbounded authorization')
    if not re.fullmatch('[0-9a-f]{40}',str(data.get('candidate_source_sha',''))):raise ValueError('source identity missing')
    if data.get('model_path')!=str(pathlib.Path(model).resolve()):raise ValueError('model mismatch')
    digest=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
    if data.get('candidate_binary_sha256')!=digest(binary):raise ValueError('binary mismatch')
    for role in ['candidate_manifest','recovery_manifest']:
        record=data.get(role,{})
        if not pathlib.Path(record.get('path','')).is_absolute() or digest(record['path'])!=record.get('sha256'):raise ValueError('manifest binding '+role)
    manifest=json.loads(pathlib.Path(data['candidate_manifest']['path']).read_text())
    if manifest.get('candidate_source_sha')!=data['candidate_source_sha'] or manifest.get('binary_sha256')!=data['candidate_binary_sha256']:raise ValueError('candidate binding')
    sources=manifest.get('source_sha256')
    if not isinstance(sources,dict) or not sources:raise ValueError('no runtime source binding')
    for name,expected in sources.items():
        p=pathlib.Path(name)
        if p.is_absolute() or '..' in p.parts or (root/p).resolve().is_relative_to(root.resolve()) is False:raise ValueError('source traversal')
        if digest(root/p)!=expected:raise ValueError('runtime source changed')
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=pathlib.Path,required=True);p.add_argument('--model',required=True)
    p.add_argument('--probe',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True)
    p.add_argument('--port',type=int,default=11248);p.add_argument('--max-seconds',type=float,default=21600)
    p.add_argument('--operator-exclusive-model',action='store_true');p.add_argument('--production-plan',type=pathlib.Path);p.add_argument('--authorize-production-cutover',action='store_true');p.add_argument('engine_args',nargs=argparse.REMAINDER)
    a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1]
    if not a.operator_exclusive_model:p.error('operator must confirm no other heavyweight model; no process inventory is performed')
    if not 1024<=a.port<=65535:p.error('valid server port required')
    if a.port==11241 and (not a.authorize_production_cutover or not a.production_plan):p.error('production port requires explicit cutover authorization and bound plan')
    if a.port!=11241 and (a.authorize_production_cutover or a.production_plan):p.error('production authorization applies only to production port')
    binary=a.binary.resolve();probe=a.probe.resolve()
    if binary.parent!=(root/'metal_infer').resolve() or binary.name=='infer':p.error('separately named candidate binary in this isolated checkout required')
    if not binary.is_file() or not probe.is_file():p.error('build candidate and probe first')
    if a.port==11241:
        try:validate_production_plan(a.production_plan,binary,a.model,root)
        except Exception as e:p.error('production authorization rejected: '+str(e))
    args=a.engine_args[1:] if a.engine_args[:1]==['--'] else a.engine_args
    if any(x.startswith('--serve') or x.startswith('-s') for x in args):p.error('server port is owned by supervisor')
    env=os.environ.copy();env['FLASH_SERVE_QUALIFIED_GPU_ONLY']='1';env['FLASH_FE027_NUMERICS']='63'
    # Existing safeguard: three low GPU samples before any model launch.
    from run_session_state_mission import gpu
    readings=[gpu() for _ in range(3)]
    if any(x is None or x>=30 for x in readings):p.error('GPU admission unavailable: '+str(readings))
    stop=threading.Event()
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *_:stop.set())
    report=supervise([str(binary),'--model',a.model,'--tiered','--prefill-nrow','--serve',str(a.port),*args],env,a.out,
        lambda pid:telemetry(probe,pid),max_seconds=a.max_seconds,stop=stop)
    print(json.dumps(report,indent=2))
    return 0 if report['status']=='EXITED' else 1
if __name__=='__main__':raise SystemExit(main())
