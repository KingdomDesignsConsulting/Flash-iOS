#!/usr/bin/env python3
"""Run exactly one private CLI observation arm under the existing model lock.
No server, production control, cache migration, automatic retry or eviction.
Only run after an operator-authorized exclusive model window.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import struct
import subprocess
import threading
import time
from analyze_fe055 import parse_trace, summarize
from supervise_qualified_serve import supervise, telemetry
from qualify_mask63_missing import wait_gpu

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("/Users/Shared/Main Hard Drive/AI Storage/AI Models/Reasoning/alexintosh/Qwen3.5-35B-A3B-Q4-Tiered-FlashMoE")
MODES = ("control", "observer-off", "trace", "profile")


def need(value, detail):
    if not value:
        raise RuntimeError(detail)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path, expected):
    need(re.fullmatch("[0-9a-f]{64}", expected) is not None, "SHA-256 required")
    need(path.is_file() and not path.is_symlink() and sha(path) == expected,
         "artifact identity changed: "+str(path))


def require_private(path):
    s=path.lstat()
    need(stat.S_ISDIR(s.st_mode) and s.st_uid == os.getuid()
         and stat.S_IMODE(s.st_mode) == 0o700 and not path.is_symlink(),
         "expected owner-only research directory")


def no_production_listener():
    # Read-only process inspection. Do not connect to production, even for health.
    p=subprocess.run(["/usr/sbin/lsof","-nP","-iTCP:11241","-sTCP:LISTEN"],
                     capture_output=True,text=True,timeout=5)
    need(p.returncode == 1 and not p.stdout.strip() and not p.stderr.strip(),
         "production listener present or absence unverified; no launch")


def prompt_count(path):
    raw=path.read_bytes()
    need(len(raw)>=8, "truncated prompt token fixture")
    count=struct.unpack_from("<I",raw)[0]
    need(128 <= count <= 2048 and len(raw)==4+4*count,
         "first qualification needs 128..2048 exact prompt tokens")
    return count


def parse_cli(text, prompt, maximum):
    ttft=re.findall(r"\[ttft\] ([0-9]+) ms \(prefill ([0-9]+) tokens \+ lm_head ([0-9]+) ms\)",text)
    first=re.findall(r"\[debug\] Top 5 logits \(next_token=([0-9]+)\)",text)
    counts=re.findall(r"(?m)^Tokens:\s+([0-9]+) generated\s*$",text)
    generated=re.findall(r"\[gen ([0-9]+)/([0-9]+)\] token_id=([0-9]+) \(([0-9]+) ms,",text)
    need(len(ttft)==len(first)==len(counts)==1,"incomplete or ambiguous CLI timing/output")
    t,p,lm=map(int,ttft[0])
    count=int(counts[0])
    need(p==prompt and 1<=count<=maximum and len(generated)==count-1,
         "logical prompt/generated count mismatch")
    need(all(int(step)==i and int(budget)==maximum for i,(step,budget,_,_) in enumerate(generated,1)),
         "missing or duplicated decode step")
    ids=[int(first[0])]+[int(row[2]) for row in generated]
    # The first generated token is sampled from prefill, not a decode forward.
    steps=[int(row[3]) for row in generated]
    return dict(prompt_tokens=prompt, generated_tokens=count,
                decode_forward_steps=count-1, ttft_ms_rounded=t,
                first_lm_head_ms_rounded=lm,
                decode_step_ms_rounded=steps,
                generated_token_sha256=hashlib.sha256(struct.pack("<"+"I"*len(ids),*ids)).hexdigest(),
                pipeline_report_present="[pipeline-profile" in text and "FINAL CLOSED decode timeline" in text)


def parse_prefill_direct(text):
    expected = {"full_layers","full_qkv","full_rowwise","full_grouped",
                "linear_layers","linear_batch","linear_post_batch","linear_rowwise",
                "linear_grouped","linear_grouping","linear_stage","linear_expert",
                "linear_cache","linear_shared","linear_combine"}
    chunks=[]
    for line in re.findall(r"\[prefill-nrow-profile-direct\] ([^\n]+)",text):
        fields={}
        for item in line.split():
            key,value=item.split("=")
            need(key in expected and key not in fields,"unexpected prefill phase field")
            if key.endswith("_layers"):
                fields[key]=int(value)
            else:
                need(value.endswith("ms"),"prefill phase unit")
                fields[key]=float(value[:-2])
                need(0<=fields[key]<float("inf"),"invalid prefill phase timing")
        need(set(fields)==expected and fields["full_layers"]==10 and fields["linear_layers"]==30,
             "incomplete N128 chunk timing record")
        chunks.append(fields)
    return chunks


def parse_pipeline(text, steps):
    marker="[pipeline-profile — FINAL CLOSED decode timeline]"
    need(text.count(marker)==1,"missing or ambiguous closed pipeline report")
    block=text.split(marker,1)[1]
    decoded=re.findall(r"(?m)^\s*decode tokens:\s*(\d+)\s*$",block)
    need(decoded==[str(steps)] and steps>0,"pipeline decode-forward count mismatch")
    coverage=re.findall(r"GPU timestamp coverage:\s*(\d+)/(\d+) CMD1\+CMD2,\s*(\d+)/(\d+) CMD3",block)
    gap=re.findall(r"CMD2->CMD3 gap coverage:\s*(\d+)/(\d+) layers",block)
    need(len(coverage)==len(gap)==1,"missing GPU timestamp coverage")
    c1,den12,c3,den3=map(int,coverage[0]);g,gd=map(int,gap[0])
    need(0<=c1<=den12<=steps*40 and 0<=c3<=den3<=steps*40
         and 0<=g<=gd<=steps*40,"invalid GPU timestamp coverage")
    sections={};section=None
    for line in block.splitlines():
        label=re.fullmatch(r"\s+\[([^\]]+)\]\s*",line)
        if label:
            section=label.group(1)
            sections.setdefault(section,{})
            continue
        field=re.match(r"\s+(.+?):\s+(-?[0-9]+(?:\.[0-9]+)?) ms/token\b",line)
        if section is not None and field:
            name,value=field.groups()
            need(name not in sections[section],"duplicate pipeline field")
            sections[section][name]=float(value)
    wall=sections.get("End-to-end token wall clock",{})
    gpu=sections.get("GPU serial timeline",{})
    need(wall.get("measured token wall clock",0)>0 and
         all(k in gpu for k in ("CMD1 actual GPU","CMD2 actual GPU","CMD3 actual GPU","LM head actual GPU")),
         "incomplete pipeline timeline")
    return dict(decode_forward_steps=steps, sections_ms_per_token=sections,
                cmd12_timestamp_coverage=[c1,den12],cmd3_timestamp_coverage=[c3,den3],
                cmd23_gap_coverage=[g,gd],
                complete_transformer_timestamp_coverage=(c1==den12==c3==den3==steps*40),
                note="Profile-only arm; fields may overlap. GPU timestamp coverage determines interpretation.")


def check_model(path, manifest_path, expected):
    verified(manifest_path,expected)
    m=json.loads(manifest_path.read_text())
    need(Path(m["root"]).resolve()==path and len(m["files"])==49,
         "expected 49-file model manifest bound to selected model")
    for name,row in m["files"].items():
        rel=Path(name);p=path/rel
        need(not rel.is_absolute() and ".." not in rel.parts
             and p.resolve().is_relative_to(path),"model manifest traversal")
        s=p.stat()
        need(s.st_size==row["bytes"] and sha(p)==row["sha256"],"model bytes changed "+name)
        t=p.stat()
        need((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==
             (t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns),"model changed during verification")
    verified(manifest_path,expected)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--prefill",choices=("grouped","scalar"),default="grouped")
    for name in ("out","prompt-tokens","model-manifest"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("source-commit","binary-sha256","probe-sha256","prompt-sha256","model-manifest-sha256"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--max-seconds",type=int,default=900)
    p.add_argument("--operator-exclusive-model",action="store_true")
    a=p.parse_args()
    need(a.operator_exclusive_model,"exclusive model window not authorized")
    need(2<=a.tokens<=128 and 60<=a.max_seconds<=1800,"bounded trial limits")
    research=(Path.home()/"Flash-iOS-Research").resolve()
    need(ROOT.is_relative_to(research) and ROOT!=research,"use a separate Flash-iOS-Research worktree")
    out=a.out.absolute()
    need(out.parent.resolve().is_relative_to(research)
         and not out.exists() and not out.is_symlink(),"fresh research evidence directory required")
    # Never use an existing production binary or runtime/cache path.
    binary=ROOT/"metal_infer"/("infer-mask63-drain-20261126" if a.mode in ("control","profile")
                                else "infer-fe055-observer")
    probe=ROOT/"metal_infer/flash-serve-resource-probe"
    prompt=a.prompt_tokens.resolve()
    count=prompt_count(prompt)
    verified(prompt,a.prompt_sha256)
    os.umask(0o077)
    out.mkdir(mode=0o700)
    require_private(out)
    (out/"home").mkdir(mode=0o700)
    stopped=threading.Event()
    signal.signal(signal.SIGINT,lambda *_:stopped.set())
    signal.signal(signal.SIGTERM,lambda *_:stopped.set())
    report=dict(status="INCOMPLETE",mode=a.mode,prefill=a.prefill,
                source_commit=a.source_commit,binary_sha256=a.binary_sha256,
                probe_sha256=a.probe_sha256,prompt_sha256=a.prompt_sha256,
                model_manifest_sha256=a.model_manifest_sha256,
                prompt_tokens=count,max_tokens=a.tokens,
                started=time.time(),production_http_requests=0)
    def save():
        (out/"arm.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    def pre_spawn():
        need(not stopped.is_set(),"operator canceled")
        no_production_listener()
        head=subprocess.check_output(["/usr/bin/git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        need(head==a.source_commit and re.fullmatch("[0-9a-f]{40}",head),"wrong committed source")
        subprocess.run(["/usr/bin/git","diff","--quiet","HEAD","--","metal_infer","tools"],cwd=ROOT,check=True)
        verified(binary,a.binary_sha256);verified(probe,a.probe_sha256)
        verified(prompt,a.prompt_sha256)
        check_model(MODEL.resolve(),a.model_manifest.resolve(),a.model_manifest_sha256)
        report["gpu_admission"]=wait_gpu()
        no_production_listener()
        need(not stopped.is_set(),"operator canceled")
        verified(binary,a.binary_sha256);verified(probe,a.probe_sha256)
        verified(prompt,a.prompt_sha256);save()
    env={"PATH":"/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
         "HOME":str(out/"home"),"LANG":"en_US.UTF-8","FLASH_FE027_NUMERICS":"63"}
    if a.mode=="trace":
        env["FLASH_FE055_TRACE_PATH"]=str(out/"routes.trace")
    command=[str(binary),"--model",str(MODEL),"--tiered",
             "--prefill-nrow" if a.prefill=="grouped" else "--no-prefill-nrow",
             "--prompt-tokens",str(prompt),"--tokens",str(a.tokens),
             "--temperature","0","--seed","42"]
    if a.mode=="profile":
        command+=["--pipeline-profile","--cache-telemetry"]
    try:
        # Probe must be trusted BEFORE the supervisor's first sample.
        verified(probe,a.probe_sha256)
        no_production_listener()
        report["supervision"]=supervise(command,env,out/"run",
                    lambda pid:telemetry(probe,pid),cwd=ROOT/"metal_infer",
                    max_seconds=a.max_seconds,stop=stopped,pre_spawn=pre_spawn)
        r=report["supervision"]
        need(r.get("status")=="EXITED" and r.get("exit")==0 and r.get("samples",0)>0
             and not stopped.is_set(),"owned model did not complete safely; preserve evidence")
        log=(out/"run/child.log").read_text(errors="replace")
        report["cli"]=parse_cli(log,count,a.tokens)
        report["prefill_chunk_wall_profiles"]=parse_prefill_direct(log)
        need((a.prefill=="scalar" and not report["prefill_chunk_wall_profiles"]) or
             (a.prefill=="grouped" and bool(report["prefill_chunk_wall_profiles"])),
             "selected prefill path not observed in native timings")
        if a.mode=="profile":
            report["pipeline"]=parse_pipeline(log,report["cli"]["decode_forward_steps"])
        if a.mode=="trace":
            need("[fe055] trace close failed" not in log,"trace publication error")
            t=out/"routes.trace"
            data=parse_trace(t)
            summary=summarize(data,count)
            need(summary["positions"]==[0,count+report["cli"]["decode_forward_steps"]-1],
                 "route trace does not cover every executed forward")
            need((a.prefill=="scalar" and not data["groups"]) or
                 (a.prefill=="grouped" and bool(data["groups"])),
                 "selected execution mode not observed")
            summary["trace_sha256"]=sha(t)
            with (out/"occupancy.json").open("x") as f:
                json.dump(summary,f,indent=2,allow_nan=False);f.write("\n")
        report["status"]="PASS_ARM"
    except Exception as exc:
        report.update(status="FAIL_OR_BLOCKED",error=str(exc))
    finally:
        report["ended"]=time.time();save()
    print(report["status"],out)
    return 0 if report["status"]=="PASS_ARM" else 3


if __name__=="__main__":
    raise SystemExit(main())
