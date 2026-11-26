# Native drain and isolated renewal qualification — November26,2026

## Scope and identity

Development only. Architect implementation2affa231958292feec6669c1a270eef839c165b1, previous renewaldfe6b8d. Qualification branch `work/native-drain-qualification-20261126`. Native candidate source remains byte-identical to2affa23; Work changed test harness/regressions and diagnostic event recording only. The successful core run tested39dab12a4e17fd9a286dc514d54dac6b6aa9f224. Frozen productione58cc0d and binary9f6ffea… remain unchanged; no11241 request, stop, deployment, cache write or approval-record change occurred. Operator confirmed exclusive model window and later explicitly confirmed memory ready after the resource stop.

## Build and source review

Exact build: `make -C metal_infer mask63-drain-candidate serve-resource-probe` in `/private/tmp/flash-native-drain-test-20261126`. Candidate `metal_infer/infer-mask63-drain-20261126`, SHA256 `0c1374946155fc0b83a5d6bc76981fbc8c2de5306294d027ccdfd211a84b0c70`, Mach-O UUID CAF1BE7E-D61F-3970-977F-28D9B0BE4748. Probe SHA256 `17c5b9f8fc596e95a9336c0f4f936c836d9e3a0ee927f470d8dd308b97280c1e`. Actual size, compiler/SDK, linked dependencies and all source differences are in the JSON supplement.

Flags retain `-O2`, ARC, Accelerate, Metal/Foundation, pthread/compression/Zstd, production N128/async/M4-8row gate-up bitsplit, `FLASH_FE027_NUMERICS`, `FLASH_EXPERIMENTAL_LAZY_SHARED_GPU_KV_32K`. GPU window32768, numerical tolerances/mask63, recurrence/KV behavior and selective checkpoint identity were not altered. Against the authenticated47-source baseline,45files match exactly; infer.m changes are drain include, initialization, listener/accepted-socket handling and admission checks; Makefile adds dependency/separate output target. New `flash_serve_drain.h` is separately hashed. No full-executable cache hashing enabled.

Source references: `flash_serve_drain.h` validates decimalFD>=3, connected AF_UNIX/SOCK_STREAM, sets FD_CLOEXEC/nonblocking, unsets inherited FD environment. R is sent after listener setup. `serve_loop` polls control before listener, checks D again after full HTTP read and before dispatch/session mutation. D during an admitted synchronous handler waits until handler/request cleanup; outer-loop branches return through control handling only after closing/freeing accepted request data. Post-read D refusal is503/request_admitted=false. Error and EOF paths close without A. `flash_drain_finish` closes listener before A, parks for owned supervisor termination, never reopens admission. Incomplete requests retain the existing bounded read deadline; immediate drain of a partly read socket is not promised.

`DrainChannel` uses a unique socketpair attached only to owned Popen child, accepts exact R/A, refuses premature/unexpected/EOF traffic, rejects absent/exited child. Repeated request intent is idempotent. Capability ownership is the inherited private FD, not HTTP health or arbitrary PID discovery. `supervise` retains inherited single-model flock, six-hour monotonic bound and6GiB/<16GiB samples; deadline precedes requested stop. Backend checks actual native ACK, birth identity/resources, owned reaping, then port/lock release before next start. No legacy fallback is automatic. Evidence events added by Work timestamp R observation, D send, A observation and owned reap; these are observer timestamps, not kernel-send times.

## Model-free results and corrections

Final combined command (normal and `python3 -O`):

```bash
PYTHONPATH=tools PYTHONPYCACHEPREFIX=/private/tmp/drain-pycache python3 -m unittest test_native_drain test_native_drain_supervisor.SupervisedDrainTests test_native_drain_guards test_supervised_renewal test_c11_supervisor test_production_plan test_historical_recovery_plan
```

73methods PASS in each mode: original55baseline +11native channel/socket cases +4real-C/tiny-supervisor cases +3adapter/production-CLI guard cases. Twenty repetitions of the11native cases PASS (220executions). Native executable API, tool, synthetic warm-state and profile tests exit0; profile test requires `--model MODEL` solely to load tokenizer metadata, not transformer weights. Initial profile invocation without that required argument exited1 and is retained. API negative-fixture ERROR messages are expected, with overall RESULT PASS.

Initial native harness compilation failed on Darwin because `_POSIX_C_SOURCE` hides `INADDR_LOOPBACK`. Work replaced that test-only constant with `inet_pton` and added the proper header; no native runtime correction was needed. Restricted socket execution failed before harness startup; unrestricted local-socket tests then passed. Failed logs retained, not counted as runtime drain defects.

Coverage includes idle ACK/closed listener, active request completion before ACK, queued refusal, simultaneous readiness control priority (owned tiny child paused while both events queued), repeated intent, missing/malformed FD, unexpected command/peerEOF, child exit before/after ACK, premature/unexpected channel traffic, actual owned supervisor drained stop, controlled telemetry/resource failure and hard lifetime without ACK. Existing tests cover competing locks, inherited orphan protection, stale birth/PID, policy expiry/replay/ownership and mock failure-latched cycles. Not every required case is live-model-qualified; see remaining gates.

## Actual-model evidence and preserved failures

All tests used only11251, private output0700, physically copied main-agent source/checkpoints with link count1 and no symlinks. Original47source binding and49model contents were verified by the runner before each start; GPU three-reading and memory/lock/port admission remain enabled. READY requests match actual main-agent prefix, qwen3.5, thinking off, max16, no prior session, no external tool execution.

1. Attempt01 at12:31:09–12:31:13PST, PID96740: real host reserve stop. Prelaunch6,630,178,816bytes; sampled minimum6,299,680,768 (<6,442,450,944). RSS peak268,451,840. Supervisor terminated/reaped exit-15; no R/readiness/renewal. No automatic retry; user separately freed memory and authorized retry.
2. Attempt02 started12:34:47PST and stopped12:35:46PST. Copied production checkpoint safely rejected because the compatibility hash includes the shader absolute path, which differs in isolation (`warm_hash_small_file_identity`). Engine naturally rebuilt691tokens and returned READY, but runner correctly failed `persistent checkpoint not restored` and cleaned up instead of renewing. This is a fixture relocation incompatibility, not a loosened assertion. Its naturally written isolated checkpoint was authenticated and reused in attempt03; no header/hash/identity was edited. Failure retained.
3. Attempt03: **PASS_TWO_ISOLATED_RENEWALS**,12:36:37–12:39:25PST, three launches, two renewals, final drain/reap. Every generation restored a valid snapshot and actually reused691tokens in a READY request. Raw private stream is complete512-token bounded count output, finish=length, prompt44/completion512/total556, valid usage before DONE. Draining did not truncate it to meet renewal schedule.

| Generation | PID | Birth identity | R observed PST | D sent PST | A observed PST | Reaped PST |
|---|---:|---:|---|---|---|---|
|1|97739|11959096393553|12:36:49.013|12:37:41.841|12:38:11.543|12:38:11.590|
|2|98458|11961342549982|12:38:22.507|12:39:11.739|12:39:11.746|12:39:11.836|
|3|98899|11962791440140|12:39:22.898|12:39:25.767|12:39:25.771|12:39:25.813|

Stream DONE observed at12:38:11.496PST, before first observed A. Runner explicitly checked no ACK immediately after D while real decode remained active. Observer ordering alone is not a proof of all race interleavings; native barrier tests supply complementary coverage. Idle D→observedA approximately7ms, not a throughput benchmark. Main-run minimum host7,546,667,008bytes and peak RSS2,497,232,896bytes; all three ended clean `drained_renewal`, exit-15, child reaped, shared lock/port released. No model left after final cleanup.

Additional run12:39:42–12:41:48PST: **PASS_BOUNDED_ADDITIONAL**, three isolated generations. PASS: exact32768/32769 budgets with resident preservation; real streaming-client disconnect then healthy/stale409; complete/partial requests queued before and after D while a real stream finished; old stream-session stale409 after restart and successful full-history resubmission; incomplete arguments returning no executable tool call; completed harmless echo(payload=alpha) published normally while drain waited; final controlled telemetry loss after real decode progress, with supervisor stop, no false DONE and no new launch. No external tool executed. Last controlled-fault child99243 was reaped, exit-15; stop reason telemetry_unavailable/detailCONTROLLED_TELEMETRY_LOSS. No resource guarantee was lowered or actual OOM induced.

The simultaneous-readiness priority test is a deterministic real-C model-free test, not a claim of enumerating all real-model thread schedules. The partial HTTP live case was queued behind active work; a separately accepted incomplete-body socket held until the native30s read deadline was NOT live-tested. Actual unexpected model-child exit and a21600s hard deadline were NOT exercised with model weights; real tiny-child/channel tests cover the corresponding control paths. Adapter wrong-binary and unrelated-listener refusal were independently tested model-free before any GPU/model launch; production --run/--stop-owned remain blocked in a valid synthetic-policy test with only artifact I/O mocked.

## Remaining operations / release gates

No production recurring-policy approval or installation. `supervised_renewal.py --run` and `--stop-owned` still explicitly BLOCK regardless of the isolated adapter. Two live renewals do not qualify unattended operations. Unresolved: crash-safe ownership/journal, durable fault latch and restart-budget accounting across coordinator restart, race-safe policy mutation handling, persistent generation marker/client notification, disk-full/logging fault qualification, new candidate approved binding/install/emergency-stop contract. Old resident IDs require full history after restart; never retry uncertain external tool execution automatically.

Live unexpected-owned-child-exit, true hard-lifetime/no-ACK at21600s, duplicate coordinator, unexpected listener and wrong-identity cases are not all actual-model injections. Relevant deterministic/real tiny-process cases pass, but do not relabel them live. No intentional OOM, tolerance relaxation, arithmetic change or production migration.

## Reproduction and evidence

Private run directories `/Users/knagel/Flash-iOS-Release/2026-11-26/drain-qualification-01`, `-02`, `-03`; copied build/test logs in `native-drain-qualification-logs-01`; prepared bound commands/READY/seed identities in `drain-preparation-01`. New run output must be unique; require an operator-approved exclusive window and repeated resource gates. Repeat the supplied `tools/qualify_native_drain.py` command using actual current checkout commit, binary/probe SHA above and authenticated manifests; never reuse an old source-commit value after committing tests/docs. The seed must be compatible with this exact isolated shader path; moving the tree can legitimately rebuild it. Do not force compatibility.

No deployment/merge. Architect must review actual evidence and operational gaps before authorizing a production migration.

## Final assessment and exact next steps

**CONDITIONAL — SPECIFIC QUALIFICATION OR OPERATIONAL GATES REMAIN**

Native core two-renewal qualification and the executed bounded follow-ups pass. No runtime drain safety defect was found in this scope. The test-only Darwin harness fix and additional diagnostics are committed separately from the Architect implementation. No tolerance/assertion was weakened; all production CLI guards remain enabled. Native deployment/automatic unattended renewal is not approved. Architect review must decide whether the explicitly unrun live permutations require more isolated tests, then close the journal/policy/client/install requirements before any migration. No further model test is running.

Reusable follow-up driver `tools/qualify_native_drain_followup.py` contains the executed cases adapted only to explicit CLI config/source/output and exclusive-window inputs; the exact executed private version is archived and hashed. The public wrapper was import/help-checked; no extra live launch was made solely to retest path argument plumbing.

For a separately approved new exclusive window on this same worktree (do not use with production active):

```bash
cd /private/tmp/flash-native-drain-test-20261126
python3 tools/qualify_native_drain_followup.py --config '/Users/knagel/Flash-iOS-Release/2026-11-26/drain-preparation-01/command-03.json' --source-commit "$(git rev-parse HEAD)" --out '/Users/knagel/Flash-iOS-Release/2026-11-26/drain-additional-02' --operator-exclusive-model
```

This is a reproduction command, NOT permission to rerun automatically after a resource/fault stop. It revalidates bound manifests/source/model/profile and uses only11251. For the core runner, the archived `command-03.json` contains every actual authenticated argument; explicitly update source commit/output to a newly reviewed checkout/fresh directory, retaining the real hashes. Do not change identities to make an old checkpoint load after relocation.
