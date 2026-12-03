# FE-055 / FE-031 — production-shaped observation contract (2026-12-02)

**Status: implementation published, local qualification NOT RUN.** This is a diagnostic baseline, not a production candidate, and not proof of a performance improvement. Architect owns implementation/review; local worker owns compilation and bounded Mac execution.

Base deployment evidence: 0918631bfd391ebe885c4b9092e1849fa084b865. Native source identity: 2affa231958292feec6669c1a270eef839c165b1. The base infer.m, Makefile and prefill_nrow_grouped_async.inc blobs match the latter. No production or audit branch is modified. No native arithmetic, routing, quantization, checkpoint identity, shared buffer layout, command dependencies or resource thresholds are changed.

## Why this scope

The existing infer.m has --pipeline-profile (decode-only, existing CMD1/CMD2/CMD3 timestamp/IO coverage), cache telemetry, target_verify_bench.inc (serial teacher-forced controls), N128 timing counters, and optional intrusive per-projection timing builds. --collect-routing records hidden vectors and is incompatible with the production CMD12 chains. It is not the correct basis for production-shaped route capture.

The observer records routed row expert IDs, quantization bits and authenticated manifest packed sizes, at the scalar path after the capture-only return and at the completed grouped runtime layer. This covers full and linear layers without double-counting the full-attention capture path. GROUP records identify actual hot malloc-cache hits (h), mapped copies (m), and pread staging (r) for each unique expert. PHASE records use deltas of existing group timing counters; shared includes combine; expert time is encode+wait, not exclusive GPU work. Existing N128 direct per-chunk timing logs and decode pipeline timings are parsed separately by the arm driver. No additional GPU waits or counter dispatches. Scalar routes are observed, but scalar per-expert staging provenance is not recorded; use existing aggregate cache/I/O profile evidence. No raw activations, logits, scores, model token IDs or prompt text in the route trace.

The observer build uses the same flags as mask63-drain-candidate plus FLASH_FE055_TRACE. It refuses --serve. With no FLASH_FE055_TRACE_PATH it does not open a trace file. If enabled, only a fresh absolute exclusive owner0600 trace is opened, with a 100000-event bound and an explicit clean END. The analyzer rejects missing or duplicate positions, missing layers, mixed execution modes, inconsistent expert quant/size, incomplete grouped slabs, wrong stage provenance/byte totals, malformed timing and invalid/truncated footer. The driver requires owned supervisor normal exit and exact trace coverage of executed forwards; a trace footer alone is insufficient.

This is single-process, cold logical CLI state only (no profile or checkpoint restore). OS file cache may be warm; model hashing warms cache and is excluded from inference timing. Do not label it a physical cold SSD measurement. Route IDs and raw CLI logs remain private even with synthetic prompts.

## Measurement and economics

For each independent phase/layer and nonoverlapping contiguous window N=1/2/4/8/128, report:
- routed assignments, occupancy histogram by expert and quant;
- logical serial packed bytes R = sum over assignments of expert packed bytes;
- logical unique packed bytes U = sum once per distinct expert in each layer/window;
- ideal byte reduction 1-U/R, with explicit empty/unused windows and tails;
- actual grouped unique bytes by quant and observed staging source, including resident hits.

A bandwidth-only necessary crossover is B_group/B_serial > U/R; real crossover also includes dispatch, grouping, activations, reductions, state work and synchronization. Logical packed bytes and software staging request bytes are NOT measured unified-memory traffic, DRAM bandwidth, cache misses at hardware levels, or physical SSD read bytes. Never infer speedup by dividing R/U or treating group phase wall timing as pure GPU execution. Use independently measured uninstrumented elapsed time and profile coverage; future FE-024 will require actual controlled per-projection kernel effective throughput and complete-layer latency at these occupancies. Existing historical serial verifier controls 49.6/98.6/194.1/432.4 ms for N1/2/4/8 and layer-major N4 ~247.8ms are historical, not newly measured here. No speculative integration.

## Safe local qualification

Do not stop, restart, drain, contact, or modify production or the independent audit. Confirm a separate explicit exclusive-model window before any actual-model launch; all production restart/resume decisions are separate operator actions. No simultaneous heavyweight model, no production port, no actual memory fault injection. The existing supervisor holds its shared exclusive model flock, samples the 6-GiB host reserve/strict <16-GiB RSS, uses owned-process stop and reaping. The driver requires a clean negative read-only lsof observation for port11241, three GPU samples <30%, exact supplied hashes, owner-private research output and a bounded trial. Do not bypass resource refusal or automatically retry. Build/diagnostic activity should not jeopardize production headroom.

Create a separate worktree under ~/Flash-iOS-Research/2026-12-02/fe055-worktree at the exact Architect-published head. The script enforces this research directory family. No production runtime is copied over or edited.

Model-free:
    PYTHONPATH=tools /usr/bin/python3 -B -m unittest test_analyze_fe055 test_run_fe055_observation
    PYTHONPATH=tools /usr/bin/python3 -B -O -m unittest test_analyze_fe055 test_run_fe055_observation

Run the baseline RN-12 regression suite from the reviewed deployment report if safe. Inspect exact source diff. Build from the research checkout only:
    make -C metal_infer mask63-drain-candidate fe055-observer serve-resource-probe

Record compiler/SDK, flags, Mach-O UUIDs, binary/probe SHA256, source and shader identities. Both binaries are newly compiled research artifacts; never label the control as the installed qualified binary solely because of the filename. Confirm diagnostic --serve refusal before any model setup, --help and existing model-free native API/tool/warm-state self-tests using fresh private output. Do not use intrusive COMMAND1 replay or phase-split variants in timing arms.

Prepare two actual tokenized, deterministic private synthetic prompts (roughly 257 and 1025 tokens, nonmultiple of128 preferred to exercise scalar tail). Prefer a counting/code-like continuation that reliably emits >=16 decode forwards, max_tokens64, greedy. Native prompt file is little-endian uint32 count followed by count uint32 token IDs. Use existing project tokenizer/fixtures, not invented random tokens. Bind the file SHA and preserve exact bytes across arms. Use the existing authenticated 49-file model manifest from the deployed qualification. Independently bind manifest SHA, rather than regenerating it from potentially changed weights. Driver rehashes all49 files under supervisor lock before each launch; this is costly and not part of model TTFT. Stop the batch if any resource/identity refusal; no retry without reviewed authorization.

Example (set variables to actual verified identities):
    /usr/bin/python3 -B tools/run_fe055_observation.py \
      --mode trace --prefill grouped --tokens 64 \
      --source-commit "$SOURCE_SHA" --binary-sha256 "$OBSERVER_SHA" \
      --probe-sha256 "$PROBE_SHA" --prompt-tokens "$PROMPT" \
      --prompt-sha256 "$PROMPT_SHA" --model-manifest "$MODEL_MANIFEST" \
      --model-manifest-sha256 "$MODEL_MANIFEST_SHA" \
      --out "$EVIDENCE/trace-01" --operator-exclusive-model

Use the control hash for --mode control or profile; observer hash for observer-off or trace. Each out directory is new under the research directory and its parent already exists. Driver only starts bounded native CLI, not an HTTP listener. It writes arm.json, raw child log, telemetry, and for trace arms routes.trace and occupancy.json. A PASS_ARM is not parity or performance qualification.

### First discriminating batch

1. Short prompt, grouped mode: one control, one observer-off, one trace. Compare generated token SHA and generated count, prefill logical count, complete trace and group coverage, no altered arithmetic. Exact greedy match required; if not, localize before proceeding. Do not infer bitwise state equality from token match.
2. Repeat with same prompt and --prefill scalar, trace and control. Compare trace-derived phases/coverage and same-mode tokens; do not require scalar/N128 bitwise logits; use existing mask63 numerical oracle when any divergence occurs.
3. Longer prompt (~1025 tokens): alternating ABBA control vs observer-off, at least 4 measured arms per mode after separate warmup (each fresh process). Keep GPU/thermal, file cache and model source comparable; preserve every timing. Compare median TTFT, per-token elapsed, minimum/maximum, resource minima and RSS. Use raw trial list and warn on cache/environment confounds. If >=3% median delta or unstable parity, investigate before treating baseline as usable.
4. Longer prompt grouped trace once, longer scalar trace once only if approved resources/time; separate grouped control profile arm (--mode profile), optionally repeat with scalar. Record logical vs actual I/O and GPU timestamp coverage. A profile/trace arm is not an uninstrumented throughput result. Do not count first sampled token as decode forward. If EOS early prevents N8 windows, use a new explicitly bound longer deterministic fixture, not a discarded negative result.
5. Summarize top layer/quant occupancies, Q2/Q4 byte unions, measured software-stage bytes, actual cache hits, GPU timeline and command gaps. Identify dominant cost and choose the first FE-024/045/047 experiment only after evidence; do not implement a speculative drafter, change routing K, switch model or merge.
6. Preserve all private failed arms, owner reaping evidence and raw logs. Publish only sanitized summaries and hashes (no token IDs, route records, prompts, checkpoint payloads or private policy). Report normal/-O results, actual tested commit, compiler flags, source/binary/probe/manifest hashes, coverage, parity and timing. Do not change runtime/production or perform automatic resume.

Longer 8.7K/13.7K/32K and resident API request accounting, independent actual hardware counters/effective per-kernel bandwidth and numerical state comparisons remain subsequent gates; the first bounded trace deliberately refuses oversized workloads. No whole-system audit completion claim. Record FE-055 and FE-031 as ACTIVE with local qualification pending until evidence is reviewed.
