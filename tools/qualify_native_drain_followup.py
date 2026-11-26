#!/usr/bin/env python3
"""Isolated bounded live follow-ups. No production or external tool actions."""
def main():
    import sys,pathlib,json,argparse,threading,time,socket,urllib.request,urllib.error,uuid
    ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
    import qualify_native_drain as q
    import native_drain_backend as nb
    from qualify_mask63_missing import Arm
    from supervised_renewal import need
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    parser=argparse.ArgumentParser(description='Bounded isolated follow-up; private config from independently authenticated core run.');parser.add_argument('--config',type=pathlib.Path,required=True);parser.add_argument('--source-commit',required=True);parser.add_argument('--out',type=pathlib.Path,required=True);parser.add_argument('--operator-exclusive-model',action='store_true',required=True);cli=parser.parse_args()
    need(cli.operator_exclusive_model,'fresh exclusive model window required')
    import os
    os.umask(0o077)
    P=pathlib.Path;args=json.loads(cli.config.read_text());d={}
    for i in range(2,len(args)-1,2):
     if args[i]=='--operator-exclusive-model':break
     d[args[i][2:].replace('-','_')]=args[i+1]
    for k in ['out','model','baseline_binding','model_manifest','ready_request']:d[k]=P(d[k])
    d['source_commit']=cli.source_commit
    a=argparse.Namespace(**d);out=cli.out;out.mkdir(mode=0o700,parents=True,exist_ok=False);report={'status':'INCOMPLETE','source_commit':cli.source_commit,'port':11251,'cases':[]};b=None
    ready=json.loads(a.ready_request.read_text());base='http://127.0.0.1:11251';sid='drain-old-'+uuid.uuid4().hex
    
    def save():(out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    def record(case,**fields):report['cases'].append(dict(case=case,status='PASS',at=time.time(),**fields));save();print('PASS',case,flush=True)
    def req(body):
     try:
      with urllib.request.urlopen(urllib.request.Request(base+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=150) as f:return f.status,json.load(f)
     except urllib.error.HTTPError as e:return e.code,json.load(e)
    def wait(test,timeout=120):
     end=time.monotonic()+timeout
     while not test():
      need(time.monotonic()<end,'timeout');b.resources();time.sleep(.1)
    def check_source():q.verify_inputs(a)
    def newbody(**kw):v=dict(ready);v.update(kw);return v
    try:
     b=nb.NativeDrainBackend(ROOT,a.model,out,a.binary_sha256,a.probe_sha256,ready,check_source)
     ident=b.start(21600);b.ready(ident)
     code,first=req(newbody(session_id=sid,flash_session_create=True));need(code==200,'create resident');logical=first['usage']['prompt_tokens']
     code,_=req(newbody(session_id='over-'+uuid.uuid4().hex,flash_session_create=True,max_tokens=32769-logical));need(code==400,'32769 budget not rejected')
     code,follow=req(newbody(messages=[{'role':'user','content':'Reply exactly OK.'}],session_id=sid,flash_session_create=False));need(code==200 and follow['flash_timings']['session_reused'],'resident not preserved')
     code,edge=req(newbody(session_id='edge-'+uuid.uuid4().hex,flash_session_create=True,max_tokens=32768-logical));need(code==200 and edge['choices'][0]['finish_reason']=='stop','32768 budget')
     record('exact_context_budgets_and_preserved_resident',logical_prompt=logical)
     # Disconnect only our synthetic streaming client after a real decode delta.
     arm=Arm(out);arm.port=11251;cancel_id='disconnect-'+uuid.uuid4().hex
     interrupted=arm.interrupt(dict(model='qwen3.5',messages=[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':'Count from 1 to 1000, one number per line. Do not stop early.'}],max_tokens=128,temperature=0,reasoning_effort='off',session_id=cancel_id,flash_session_create=True))
     with urllib.request.urlopen(base+'/health',timeout=5) as f:need(f.status==200,'health after disconnect')
     code,_=req(newbody(session_id=cancel_id,flash_session_create=False,messages=[{'role':'user','content':'Continue.'}]))
     need(code==409,'disconnected resident reusable');record('streaming_client_disconnect_health_stale409',entered_decode=interrupted['visible_decode_observed'])
     # Recreate old session last, so stale check after restart refers to live old state.
     code,_=req(newbody(session_id=sid,flash_session_create=True));need(code==200,'recreate session')
     seen=threading.Event();state={};worker=threading.Thread(target=q.stream_across_boundary,args=(b,seen,state));worker.start();wait(lambda:seen.is_set() or not worker.is_alive());need(seen.is_set() and worker.is_alive(),'active stream absent')
     sockets=[]
     full=json.dumps(ready).encode();prefix=b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: '
     for data in [prefix+str(len(full)).encode()+b'\r\n\r\n'+full,prefix+b'1000\r\n\r\n{']:
      s=socket.create_connection(('127.0.0.1',11251),timeout=5);s.settimeout(5);s.sendall(data);sockets.append(s)
     b.close_admission(ident);need(not b.idle(ident),'ACK while active');after=socket.create_connection(('127.0.0.1',11251),timeout=5);after.settimeout(5);after.sendall(prefix+str(len(full)).encode()+b'\r\n\r\n'+full);sockets.append(after);worker.join(150);need(not worker.is_alive() and state.get('done') and 'error' not in state,'stream incomplete')
     wait(lambda:b.idle(ident),30)
     for s in sockets:
      try:response=s.recv(4096)
      except (ConnectionResetError,BrokenPipeError):response=b''
      finally:s.close()
      need(b'200 OK' not in response,'queued request dispatched after drain')
     need(b.port_free(),'listener still open')
     record('active_stream_queued_complete_partial_requests_and_drain',stream_usage=state['usage'])
     b.stop_owned(ident);need(b.exited(ident) and b.lock_released(),'reap/lock failure')
     ident=b.start(21600);b.ready(ident)
     code,_=req(newbody(session_id='drain-qualification-stream',flash_session_create=False,messages=[{'role':'user','content':'Continue.'}]));need(code==409,'old stream session not stale')
     code,fullhistory=req(newbody(session_id='fresh-'+uuid.uuid4().hex,flash_session_create=True));need(code==200,'full history resubmission');record('old_session_stale_full_history_resubmission')
     tools=[{'type':'function','function':{'name':'echo','description':'Echo synthetic payload','parameters':{'type':'object','properties':{'payload':{'type':'string'}},'required':['payload'],'additionalProperties':False}}}]
     tool=dict(model='qwen3.5',messages=[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':'Use echo once with payload exactly alpha. Do not answer without the tool.'}],tools=tools,max_tokens=1,temperature=0,reasoning_effort='off',session_id='partial-'+uuid.uuid4().hex,flash_session_create=True)
     code,part=req(tool);need(code==200 and not part['choices'][0]['message'].get('tool_calls') and part.get('session_invalidated'),'executable partial args');record('partial_tool_not_executable')
     tool['max_tokens']=96;tool['session_id']='complete-'+uuid.uuid4().hex
     offset=len((b.run_dir/'child.log').read_text());result={}
     def complete():
      try:result['code'],result['reply']=req(tool)
      except Exception as e:result['error']=str(e)
     worker=threading.Thread(target=complete);worker.start();wait(lambda:'prompt=' in (b.run_dir/'child.log').read_text()[offset:] or not worker.is_alive());need(worker.is_alive(),'tool did not span drain')
     b.close_admission(ident);need(not b.idle(ident),'ACK during tool generation');worker.join(150);need(result.get('code')==200,'tool request failed')
     calls=result['reply']['choices'][0]['message']['tool_calls'];need(len(calls)==1 and calls[0]['function']['name']=='echo' and json.loads(calls[0]['function']['arguments'])=={'payload':'alpha'},'tool incomplete');wait(lambda:b.idle(ident),30);b.stop_owned(ident);record('complete_harmless_tool_publication_during_drain')
     # Last generation only: controlled telemetry failure must not cause renewal.
     ident=b.start(21600);b.ready(ident)
     seen=threading.Event();state={};worker=threading.Thread(target=q.stream_across_boundary,args=(b,seen,state));worker.start();wait(lambda:seen.is_set() or not worker.is_alive());need(seen.is_set() and worker.is_alive(),'no admitted stream for telemetry fault')
     original=nb.telemetry
     def injected(probe,pid):
      data=original(probe,pid)
      if pid and data['host_available_bytes']>=6*1024**3 and data['rss_bytes']<16*1024**3:raise RuntimeError('CONTROLLED_TELEMETRY_LOSS')
      return data
     b.resources();nb.telemetry=injected
     try:
      b.thread.join(10);worker.join(10)
     finally:nb.telemetry=original
     need(not b.thread.is_alive() and not worker.is_alive(),'fault cleanup did not finish')
     need(b.result.get('stop_reason')=='telemetry_unavailable' and b.result.get('detail')=='CONTROLLED_TELEMETRY_LOSS','not controlled telemetry failure')
     need(not state.get('done'),'faulted stream falsely completed')
     need(b.channel.child.poll() is not None and b.port_free() and b.lock_released(),'fault cleanup ownership failure')
     record('controlled_telemetry_loss_active_stream_no_DONE_no_restart',generation=b.generation,supervisor=b.result)
     report['status']='PASS_BOUNDED_ADDITIONAL';save()
    except BaseException as e:report.update(status='FAIL_OR_BLOCKED',error=str(e));save();raise
    finally:
     if b is not None:b.cleanup()
     report['ended']=time.time();save()

if __name__=='__main__':main()
