"""Owned native drain adapter for isolated qualification ONLY (port 11251).
No production port, recurring-policy bypass, launchd, arbitrary signals or rollback.
The existing supervisor owns every model child and its resource/lifetime limits.
"""
import fcntl,json,os,pathlib,signal,socket,stat,threading,time,urllib.request
from native_drain_channel import DrainChannel,DrainError
from supervised_renewal import Blocked,need,digest
from supervise_qualified_serve import supervise,telemetry,HOST_MIN,RSS_MAX,LOCK
from qualify_mask63_missing import wait_gpu

P=pathlib.Path
PORT=11251

class NativeDrainBackend:
    def __init__(self,root,model,out,binary_sha,probe_sha,ready_request,verify_launch,admission_check=None):
        self.root=P(root).resolve();self.model=P(model).resolve();self.out=P(out).resolve()
        self.binary=self.root/'metal_infer/infer-mask63-drain-20261126'
        self.probe=self.root/'metal_infer/flash-serve-resource-probe'
        self.binary_sha=binary_sha;self.probe_sha=probe_sha
        self.ready_request=dict(ready_request);self.verify_launch=verify_launch;self.admission_check=admission_check
        self.generation=0;self.channel=None;self.thread=None;self.stop=None
        self.result=None;self.error=None;self.ident=None;self.run_dir=None
        need(self.root==P(__file__).resolve().parents[1],'run adapter from isolated source checkout')
        forbidden=[P('/Users/Shared/Main Hard Drive/AI Storage/Apps/Flash-iOS'),
                   P('/Users/Shared/Main Hard Drive/AI Storage/Apps/Flash-iOS-bak'),
                   P('/Users/knagel/Flash-iOS-Release/2026-11-17/candidate-source')]
        for p in forbidden:
            p=p.resolve()
            need(self.root!=p and not self.root.is_relative_to(p),'protected runtime root')
            need(self.out!=p and not self.out.is_relative_to(p),'protected output root')
        need(self.out.is_dir() and not self.out.is_symlink(),'private evidence directory required')
        s=self.out.stat()
        need(s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o700,'output must be owner0700')
        for name in ('warm-state','warm-tools-cache'):
            p=self.root/name
            need(p.is_dir() and not p.is_symlink(),'isolated copied profile/cache required: '+name)
            for child in p.rglob('*'):
                need(not child.is_symlink(),'cache symlink not allowed: '+str(child))
                if child.is_file():need(child.stat().st_nlink==1,'cache hardlink not allowed')
        self.home=self.out/'home';self.home.mkdir(mode=0o700)
        self.env=dict(PATH='/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin',
                      HOME=str(self.home),LANG='en_US.UTF-8',
                      PYTHONPYCACHEPREFIX=str(self.out/'pycache'),
                      FLASH_SERVE_QUALIFIED_GPU_ONLY='1',FLASH_FE027_NUMERICS='63')

    def _event(self,kind,**fields):
        with (self.run_dir/'drain-events.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=kind,at=time.time(),monotonic=time.monotonic(),generation=self.generation,**fields))+'\n')

    def port_free(self):
        try:
            with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                s.bind(('127.0.0.1',PORT))
            return True
        except OSError:return False

    def lock_released(self):
        try:
            fd=os.open(LOCK,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
            try:
                info=os.fstat(fd)
                need(stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid()
                     and not info.st_mode&0o022,'unsafe shared supervisor lock')
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                return True
            finally:os.close(fd)
        except BlockingIOError:return False

    def start(self,max_seconds):
        need(max_seconds==21600,'six-hour hard cap required')
        need(self.thread is None or not self.thread.is_alive(),'previous supervisor alive')
        need(self.port_free() and self.lock_released(),'isolated port or shared model lock occupied')
        self.verify_launch()
        need(self.binary.is_file() and not self.binary.is_symlink()
             and digest(self.binary)==self.binary_sha,'candidate changed')
        need(self.probe.is_file() and not self.probe.is_symlink()
             and digest(self.probe)==self.probe_sha,'resource probe changed')
        readings=wait_gpu()
        need(self.port_free() and self.lock_released(),'port/model ownership changed')
        self.generation+=1;self.run_dir=self.out/('generation-%02d'%self.generation)
        self.channel=DrainChannel();self.stop=threading.Event();self.result=None;self.error=None
        self.ident=None
        command=[str(self.binary),'--model',str(self.model),'--tiered','--prefill-nrow',
                 '--serve',str(PORT),'--flash-profile','main-agent']
        channel=self.channel;stop=self.stop;run_dir=self.run_dir
        def run():
            try:
                self.result=supervise(command,self.env,run_dir,lambda pid:telemetry(self.probe,pid),
                    max_seconds=max_seconds,stop=stop,cwd=self.root/'metal_infer',drain_channel=channel,pre_spawn=self.admission_check)
            except Exception as e:self.error=str(e)
        self.thread=threading.Thread(target=run,name='owned-native-supervisor')
        self.thread.start()
        try:
            deadline=time.monotonic()+180
            while channel.child is None:
                need(self.thread.is_alive(),'supervisor blocked before spawn: '+str(self.result or self.error))
                need(time.monotonic()<deadline,'spawn timeout')
                time.sleep(.025)
            channel.ready(max(.001,deadline-time.monotonic()))
            self.ident=self.identity()
            self._ack_recorded=False
            self._event('R_observed',identity=self.ident)
            self.resources()
            (run_dir/'drain-generation.json').write_text(json.dumps({
                'generation':self.generation,'identity':self.ident,
                'binary_sha256':self.binary_sha,'gpu_before':readings,
                'port':PORT,'started':time.time()},indent=2)+'\n')
            return self.ident
        except BaseException:
            self.cleanup();raise

    def alive(self):
        return bool(self.thread and self.thread.is_alive() and self.channel
                    and self.channel.child is not None and self.channel.child.poll() is None)

    def identity(self):
        need(self.alive(),'owned generation absent or exited')
        pid=self.channel.child.pid
        d=telemetry(self.probe,pid)
        return (pid,d['start_abstime'],self.generation)

    def resources(self):
        need(self.alive(),'owned generation absent or exited')
        d=telemetry(self.probe,self.channel.child.pid)
        need(self.ident is not None and d['start_abstime']==self.ident[1],'child birth identity changed')
        need(d['host_available_bytes']>=HOST_MIN and d['rss_bytes']<RSS_MAX,'resource guard')
        log=self.run_dir/'child.log'
        if log.exists():
            need('[serve-resource] request aborted reason=' not in log.read_text(errors='replace'),
                 'native resource abort')
        return d

    def _require_identity(self,i):
        need(i==self.ident and self.identity()==i,'wrong generation or birth identity')

    def http_json(self,path,body=None,timeout=120):
        req=urllib.request.Request('http://127.0.0.1:'+str(PORT)+path,
            None if body is None else json.dumps(body).encode(),
            {'Content-Type':'application/json','Connection':'close'})
        # Explicit loopback connection; ignore inherited proxy environment.
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req,timeout=timeout) as res:
            need(res.status==200,'unexpected readiness HTTP status')
            return json.load(res)

    def ready(self,i):
        self._require_identity(i)
        health=self.http_json('/health',timeout=5)
        need(health.get('status')=='ok' and health.get('model')=='qwen3.5','health/model mismatch')
        models=self.http_json('/v1/models',timeout=5)
        need(any(m.get('id')=='qwen3.5' for m in models.get('data',[])),'model listing mismatch')
        reply=self.http_json('/v1/chat/completions',self.ready_request)
        choice=reply['choices'][0];usage=reply['usage']
        need(choice['message'].get('content','').strip()=='READY'
             and choice['finish_reason']=='stop' and not choice['message'].get('tool_calls'),'READY/EOS failed')
        need(usage['prompt_tokens']>0 and usage['completion_tokens']>0
             and usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens'],'usage mismatch')
        self.resources()
        # The worker must independently check restore and reuse evidence.
        (self.run_dir/'readiness.json').write_text(json.dumps({
            'health':health,'model':reply.get('model'),'response':reply},indent=2)+'\n')

    def close_admission(self,i):
        self._require_identity(i)
        self.channel.request()
        self._event('D_sent',identity=i)
        return True # intent only: idle() is the actual barrier proof

    def idle(self,i):
        self._require_identity(i)
        ack=self.channel.idle()
        if ack and not self._ack_recorded:
            self._event('A_observed',identity=i)
            self._ack_recorded=True
        return ack

    def stop_owned(self,i):
        self._require_identity(i)
        need(self.channel.idle(),'no native drain ACK')
        self.resources()
        self.stop.set()
        self.thread.join(15)
        need(not self.thread.is_alive() and self.error is None,'owned supervisor cleanup failed')
        need(self.result is not None and self.result.get('status')=='STOPPED'
             and self.result.get('stop_reason')=='drained_renewal'
             and self.result.get('exit')==-signal.SIGTERM,'not a clean drained renewal: '+str(self.result))
        need(self.channel.child.poll() is not None,'child not reaped')
        self._event('owned_child_reaped',identity=i,result=self.result)
        self.channel.close()

    def exited(self,i):
        return (i==self.ident and self.thread is not None and not self.thread.is_alive()
                and self.channel.child is not None and self.channel.child.poll() is not None)

    def cleanup(self):
        # Operator/test failure cleanup only. No new launch follows this path.
        if self.thread is not None and self.thread.is_alive():
            self.stop.set();self.thread.join(15)
            need(not self.thread.is_alive(),'owned supervisor did not reap; manual investigation required')
        if self.channel is not None:self.channel.close()
