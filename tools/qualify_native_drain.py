#!/usr/bin/env python3
"""Two isolated real-model renewals, one across an admitted SSE request.
Operator exclusive-model window required. Never launches on production 11241.
No approved recurring policy is created, refreshed or consumed by this test.
"""
import argparse,json,os,pathlib,re,signal,subprocess,threading,time,urllib.request
from native_drain_backend import NativeDrainBackend,PORT
from supervised_renewal import Cycle,coordinator_lock,digest,need,SOURCE,BINARY
P=pathlib.Path
ROOT=P(__file__).resolve().parents[1]
CHANGED={'metal_infer/infer.m','metal_infer/Makefile','metal_infer/flash_serve_drain.h',
         'tools/supervise_qualified_serve.py','tools/supervised_renewal.py'}

def bound_json(p,want):
    need(re.fullmatch('[0-9a-f]{64}',want or '') is not None,'missing SHA256')
    need(digest(p)==want,'manifest/request hash changed: '+str(p))
    data=json.loads(p.read_text())
    need(digest(p)==want,'manifest/request changed during read')
    return data

def relative(root,name):
    p=P(name)
    need(not p.is_absolute() and '..' not in p.parts,'manifest traversal')
    target=(root/p).resolve()
    need(target.is_relative_to(root),'manifest escape')
    return target

def verify_inputs(a):
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    need(head==a.source_commit and re.fullmatch('[0-9a-f]{40}',head),'wrong reviewed checkout')
    subprocess.run(['git','diff','--quiet','HEAD','--','metal_infer','tools'],cwd=ROOT,check=True)
    subprocess.run(['git','ls-files','--error-unmatch','metal_infer/flash_serve_drain.h'],
                   cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    baseline=bound_json(a.baseline_binding,a.baseline_binding_sha256)
    need(baseline.get('candidate_source_sha')==SOURCE and baseline.get('binary_sha256')==BINARY,
         'wrong baseline source/binary')
    sources=baseline.get('source_sha256',{})
    need(len(sources)==47,'expected frozen 47 runtime bindings')
    for name,h in sources.items():
        if name not in CHANGED:need(digest(relative(ROOT,name))==h,'unexpected runtime change '+name)
    m=bound_json(a.model_manifest,a.model_manifest_sha256)
    model=a.model.resolve()
    need(P(m['root']).resolve()==model and len(m['files'])==49,'wrong model manifest')
    for name,row in m['files'].items():
        p=relative(model,name);s=p.stat()
        need(s.st_size==row['bytes'] and digest(p)==row['sha256'],'model changed '+name)
        t=p.stat()
        need((s.st_ino,s.st_size,s.st_mtime_ns)==(t.st_ino,t.st_size,t.st_mtime_ns),
             'model changed during hashing '+name)
    need(digest(ROOT/'warm-tools-cache/flash-main-agent-warm.json')==a.profile_source_sha256,
         'isolated main-agent profile source changed')
    bound_json(a.ready_request,a.ready_request_sha256)

def stream_across_boundary(b,seen,state):
    messages=[{'role':'system','content':'You are a helpful assistant.'},
              {'role':'user','content':'Count from 1 to 1000, one number per line. Do not stop early.'}]
    body=dict(model='qwen3.5',messages=messages,max_tokens=512,temperature=0,
              reasoning_effort='off',stream=True,stream_options={'include_usage':True},
              session_id='drain-qualification-stream',flash_session_create=True)
    req=urllib.request.Request('http://127.0.0.1:'+str(PORT)+'/v1/chat/completions',
              json.dumps(body).encode(),{'Content-Type':'application/json','Connection':'close'})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        events=[];finish=None;usage=None;done=False
        with opener.open(req,timeout=120) as res:
            need(res.status==200,'stream HTTP status')
            for line in res:
                if not line.startswith(b'data:'):continue
                raw=line[5:].strip()
                if raw==b'[DONE]':
                    need(finish is not None and usage is not None,'DONE before finish/usage')
                    events.append('DONE');done=True;break
                e=json.loads(raw);events.append(e)
                for choice in e.get('choices',[]):
                    delta=choice.get('delta',{})
                    if delta.get('content') or delta.get('reasoning_content'):seen.set()
                    if choice.get('finish_reason'):finish=choice['finish_reason']
                if e.get('usage') is not None:
                    need(finish is not None,'usage before finish')
                    usage=e['usage']
        need(seen.is_set() and done and finish in ('stop','length'),'incomplete SSE stream')
        need(usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens'],'SSE usage mismatch')
        state.update(events=events,finish=finish,usage=usage,done=True,done_observed_at=time.time(),done_observed_monotonic=time.monotonic())
    except Exception as e:state['error']=str(e)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ('out','model','baseline-binding','model-manifest','ready-request'):
        ap.add_argument('--'+flag,type=P,required=True)
    for flag in ('source-commit','binary-sha256','probe-sha256','baseline-binding-sha256',
                 'model-manifest-sha256','profile-source-sha256','ready-request-sha256'):
        ap.add_argument('--'+flag,required=True)
    ap.add_argument('--operator-exclusive-model',action='store_true')
    ap.add_argument('--renew-after',type=int,default=60)
    a=ap.parse_args()
    need(a.operator_exclusive_model,'explicit exclusive-model window required')
    need(60<=a.renew_after<=300,'isolated test interval must be60..300 seconds')
    os.umask(0o077);a.out.mkdir(parents=True,exist_ok=False,mode=0o700)
    request=bound_json(a.ready_request,a.ready_request_sha256)
    max_tokens=request.get('max_completion_tokens',request.get('max_tokens'))
    need(request.get('model')=='qwen3.5' and request.get('flash_profile')=='main-agent'
         and not request.get('stream') and request.get('reasoning_effort')=='off'
         and type(max_tokens) is int and 1<=max_tokens<=64
         and not request.get('session_id'),'expected bounded compatible READY request')
    report=dict(status='INCOMPLETE',production_access=False,external_tools_executed=False,
                source_commit=a.source_commit,binary_sha256=a.binary_sha256,
                port=PORT,renew_after=a.renew_after,cycles=[],started=time.time())
    backend=None;cycle=None;worker=None
    test_deadline=time.monotonic()+1200
    def save():(a.out/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    def valid(_wall):
        need(time.monotonic()<test_deadline,'isolated test window expired')
    def verify_launch():
        valid(time.time());verify_inputs(a)
    def wait_for(predicate,seconds,check_resources=True):
        end=time.monotonic()+seconds
        while not predicate():
            valid(time.time());need(time.monotonic()<end,'test wait deadline')
            if check_resources:backend.resources()
            time.sleep(.15)
    def restored():
        log=(backend.run_dir/'child.log').read_text(errors='replace')
        readiness=json.loads((backend.run_dir/'readiness.json').read_text())
        need('valid snapshot:' in log,'persistent checkpoint not restored')
        need(readiness['response']['flash_timings'].get('warm_prefix_reused') is True,
             'compatible prefix not reused')
        report['cycles'].append(dict(generation=backend.generation,
            identity=backend.ident,restore=True,ready=True))
        save()
    def advance(target):
        end=time.monotonic()+360
        while cycle.count<target:
            need(time.monotonic()<end,'renewal deadline')
            cycle.tick()
            if cycle.count<target:time.sleep(.15)
        need(cycle.count==target and cycle.state=='RUNNING','unexpected cycle state')
        restored()
    def interrupted(*_):raise KeyboardInterrupt('operator interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        lock=P('/private/tmp')/('flash-ios-drain-qualification-%d.lock'%os.getuid())
        with coordinator_lock(lock):
            backend=NativeDrainBackend(ROOT,a.model,a.out,a.binary_sha256,a.probe_sha256,request,verify_launch)
            cycle=Cycle(backend,valid,time.monotonic,time.time,launches=3,
                        renew=a.renew_after,minimum=60)
            cycle.launch();restored()
            wait_for(lambda:time.monotonic()-cycle.started>=a.renew_after,360)
            seen=threading.Event();stream_state={}
            worker=threading.Thread(target=stream_across_boundary,args=(backend,seen,stream_state),
                                    name='synthetic-sse-reader')
            worker.start()
            wait_for(lambda:seen.is_set() or not worker.is_alive(),120)
            need(seen.is_set() and worker.is_alive(),'request did not span renewal')
            old=cycle.identity
            cycle.tick()
            need(cycle.state=='DRAINING' and cycle.count==1 and cycle.identity==old
                 and not backend.channel.acknowledged(),'active request not proven before barrier')
            report['active_at_drain']=True;save()
            wait_for(lambda:not worker.is_alive(),150)
            worker.join()
            need(stream_state.get('done') is True and 'error' not in stream_state,
                 'stream failed: '+str(stream_state.get('error')))
            report['stream']=stream_state;save()
            # Do not advance until the first client actually observed finish/usage/DONE.
            advance(2)
            wait_for(lambda:time.monotonic()-cycle.started>=a.renew_after,360)
            advance(3)
            # Final intentional drained stop, no fourth launch.
            backend.close_admission(cycle.identity)
            wait_for(lambda:backend.idle(cycle.identity),30)
            backend.stop_owned(cycle.identity)
            need(backend.exited(cycle.identity) and backend.port_free() and backend.lock_released(),
                 'final child/port/lock not released')
            need(digest(ROOT/'warm-tools-cache/flash-main-agent-warm.json')==a.profile_source_sha256,
                 'profile source mutated')
            report.update(status='PASS_TWO_ISOLATED_RENEWALS',launches=cycle.count,renewals=2)
            save()
    except BaseException as e:
        report.update(status='FAIL_OR_BLOCKED',error=str(e))
    finally:
        try:
            if backend is not None:backend.cleanup()
            if worker is not None:
                worker.join(5);need(not worker.is_alive(),'stream reader did not finish')
        except BaseException as e:report.update(status='FAIL_OR_BLOCKED',cleanup_error=str(e))
        report['ended']=time.time();save()
    print(report['status'],flush=True)
    return 0 if report['status']=='PASS_TWO_ISOLATED_RENEWALS' else 3

if __name__=='__main__':raise SystemExit(main())
