"""Distinct finite recurring policy. Old cutover approval is never consumed."""
import ast,json,math,os,pathlib,re,sys,time,uuid
from supervised_renewal import digest,owned_json
from service_journal import require
P=pathlib.Path
BINARY='0c1374946155fc0b83a5d6bc76981fbc8c2de5306294d027ccdfd211a84b0c70'
PROBE='17c5b9f8fc596e95a9336c0f4f936c836d9e3a0ee927f470d8dd308b97280c1e'
SOURCE='2affa231958292feec6669c1a270eef839c165b1'
def python_closure(root):
 pending=['persistent_service','service_journal','service_policy','service_backend'];seen=set()
 while pending:
  name=pending.pop()
  if name in seen:continue
  path=root/'tools'/(name+'.py')
  if not path.is_file():continue
  seen.add(name)
  for node in ast.walk(ast.parse(path.read_text())):
   names=[x.name.split('.')[0] for x in node.names] if isinstance(node,ast.Import) else [node.module.split('.')[0]] if isinstance(node,ast.ImportFrom) and node.module else []
   pending.extend(n for n in names if (root/'tools'/(n+'.py')).is_file())
 return {'tools/'+n+'.py' for n in seen}|{'tools/flash-service'}

def validate(p,installation,now=None):
 now=time.time() if now is None else now
 require(isinstance(p,dict) and set(p)==set(template(p.get('installation',''))),'unexpected/missing policy fields')
 require(p.get('kind')=='flash-persistent-service-v1' and p.get('approved') is True,'recurring policy not approved')
 require(p.get('revoked') is False,'policy revoked')
 require(p.get('installation')==installation and p.get('uid')==os.getuid(),'installation/operator mismatch')
 for k in ['valid_from','valid_until','minimum_interval','rolling_seconds','renew_seconds']:
  require(type(p.get(k)) in (int,float) and math.isfinite(p[k]),'invalid '+k)
 require(p['valid_from']<=now<p['valid_until'] and 0<p['valid_until']-p['valid_from']<=31*86400,'policy expired/unbounded')
 require(re.fullmatch('[0-9a-f]{40}',p.get('coordinator_source','')) is not None,'coordinator source identity missing')
 require(p['native_source']==SOURCE and p['binary_sha256']==BINARY and p['probe_sha256']==PROBE,'unqualified native identity')
 require(p.get('port') in (11241,11251) and type(p['port']) is int,'invalid port')
 require(p.get('host_min')==6*1024**3 and p.get('rss_max')==16*1024**3 and p.get('max_process_seconds')==21600,'safety thresholds changed')
 require(60<=p['minimum_interval']<=p['renew_seconds']<=19800 and 60<=p['rolling_seconds']<=31*86400,'renewal rate invalid')
 for k in ['max_launches','rolling_launches']:require(type(p.get(k)) is int and 1<=p[k]<=1000,'invalid '+k)
 require(p.get('restart_reasons')==['scheduled','operator'],'unexpected restart authorization')
 require(isinstance(p.get('qualification_faults'),list) and set(p['qualification_faults'])<=set(['telemetry','child-exit']),'invalid qualification faults')
 require(not p['qualification_faults'] or (p['port']==11251 and p['valid_until']-p['valid_from']<=7200),'test fault control forbidden in production/long-lived policy')
 require(p.get('profile')=='main-agent','unapproved profile')
 require(isinstance(p.get('assets'),dict) and all(k in p['assets'] for k in ['candidate','model','profile','recovery_archive','recovery_selection','coordinator','supervisor','probe','ready_request','interpreter']),'missing bindings')
 return p

def bound(a):
 require(isinstance(a,dict) and P(a.get('path','')).is_absolute(),'absolute asset path required')
 require(digest(a['path'])==a.get('sha256'),'asset identity mismatch: '+a['path']);return P(a['path'])
def verify(p):
 root=P(p['runtime_root']).resolve();require(root==P(__file__).resolve().parents[1],'run from authenticated runtime package');require(root.is_dir() and not P(p['runtime_root']).is_symlink(),'runtime root')
 binary=root/'metal_infer/infer-mask63-drain-20261126';require(digest(binary)==BINARY,'binary changed')
 require(digest(root/'metal_infer/flash-serve-resource-probe')==PROBE,'probe changed')
 files={k:bound(a) for k,a in p['assets'].items()}
 candidate=json.loads(files['candidate'].read_text());require(candidate.get('coordinator_source_commit')==p['coordinator_source'],'coordinator source manifest mismatch')
 require(candidate['native_source']==SOURCE and candidate['binary_sha256']==BINARY,'candidate manifest identity')
 require(len(candidate['native_files'])==48,'47 baseline inputs plus drain header required')
 for n,h in candidate['native_files'].items():
  rel=P(n);require(not rel.is_absolute() and '..' not in rel.parts and (root/rel).resolve().is_relative_to(root),'source traversal');require(digest(root/rel)==h,'native source changed '+n)
 model=json.loads(files['model'].read_text());require(model['root']==p['model_root'] and len(model['files'])==49,'model manifest identity')
 for n,v in model['files'].items():
  rel=P(n);require(not rel.is_absolute() and '..' not in rel.parts,'model traversal');file=P(p['model_root'])/rel;s=file.stat();require(s.st_size==v['bytes'] and digest(file)==v['sha256'],'model changed '+n);t=file.stat();require((s.st_ino,s.st_size,s.st_mtime_ns)==(t.st_ino,t.st_size,t.st_mtime_ns),'model changed during verification')
 require(files['profile'].resolve()==(root/'warm-tools-cache/flash-main-agent-warm.json').resolve(),'profile binding/path')
 require(files['supervisor'].resolve()==(root/'tools/supervise_qualified_serve.py').resolve(),'supervisor binding/path')
 require(files['probe'].resolve()==(root/'metal_infer/flash-serve-resource-probe').resolve(),'probe binding/path')
 # Complete Python dependencies, not just the entrypoint, must be authenticated.
 require(python_closure(root)<=set(candidate['python_files']),'incomplete Python dependency closure')
 for n,h in candidate['python_files'].items():
  rel=P(n);require(not rel.is_absolute() and '..' not in rel.parts and (root/rel).resolve().is_relative_to(root),'python source traversal');require(digest(root/rel)==h,'coordinator dependency changed '+n)
 require('tools/persistent_service.py' in candidate['python_files'] and 'tools/native_drain_backend.py' in candidate['python_files'],'missing coordinator bindings')
 require(files['interpreter'].resolve()==P(sys.executable).resolve(),'interpreter binding/path')
 require(files['coordinator'].resolve()==(root/'tools/persistent_service.py').resolve(),'coordinator path')
 fallback=json.loads(files['recovery_selection'].read_text());require(fallback.get('executable_sha256')=='497ccfb734e17a7fa7f3369265b739dedf51e8b2cde55fed07e8a77d50db1909','fallback identity mismatch')
 require(digest(P(fallback['runtime_root'])/'metal_infer/infer-candidate-lazy32k')==fallback['executable_sha256'],'fallback unavailable/changed')
 req=json.loads(files['ready_request'].read_text());budget=req.get('max_tokens');require(req.get('model')=='qwen3.5' and req.get('flash_profile')=='main-agent' and req.get('reasoning_effort')=='off' and req.get('stream') is False and not req.get('session_id') and type(budget) is int and 1<=budget<=64,'invalid readiness request')
 return root,req

def load(path,installation,now=None):
 require(P(path).lstat().st_size<=1024*1024,'policy too large');p,h=owned_json(path);validate(p,installation,now=now);return p,h

def template(installation='UNPROVISIONED'):
 return dict(kind='flash-persistent-service-v1',approved=False,revoked=False,installation=installation,uid=os.getuid(),coordinator_source='REVIEW_REQUIRED',valid_from=0,valid_until=0,native_source=SOURCE,binary_sha256=BINARY,probe_sha256=PROBE,port=11251,host_min=6*1024**3,rss_max=16*1024**3,max_process_seconds=21600,minimum_interval=18000,renew_seconds=19800,rolling_seconds=86400,rolling_launches=5,max_launches=150,restart_reasons=['scheduled','operator'],qualification_faults=[],profile='main-agent',runtime_root='/REVIEW/stable/runtime',model_root='/REVIEW/model',assets={k:{'path':'/REVIEW/'+k,'sha256':'REQUIRED'} for k in ['candidate','model','profile','recovery_archive','recovery_selection','coordinator','supervisor','probe','ready_request','interpreter']})

def installation_gate(root,policy):
 """RN-12 capability; never generated/approved automatically by this module."""
 if policy['port']==11251:return None
 require(policy['port']==11241,'unsupported installation port');root=P(root).resolve();record,h=owned_json(root/'production-installation.json')
 require(record.get('kind')=='flash-production-installation-v1' and record.get('approved') is True and record.get('complete') is True,'production installation not authorized/complete')
 expected={'uid':os.getuid(),'installation':policy['installation'],'state_root':str(root),'runtime_root':str(P(policy['runtime_root']).resolve()),'native_source':SOURCE,'native_binary_sha256':BINARY,'coordinator_source':policy['coordinator_source'],'label':'net.kingdomdesigns.flash-ios.service','port':11241}
 require(all(record.get(k)==v for k,v in expected.items()),'production installation identity mismatch');return h
