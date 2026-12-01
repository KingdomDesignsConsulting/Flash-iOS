# Persistent-service live qualification — 2026-12-01

**PERSISTENT SERVICE QUALIFIED — AWAITING PRODUCTION INSTALLATION AUTHORIZATION**. Completed December 1, 2026 (PST). This supplement preserves the November 26 model-free/staging report as historical evidence. No production installation, migration, production LaunchAgent activation or production HTTP request is authorized or performed.

## Scope and frozen identities

Exclusive-model window and subsequent memory-ready retry were explicitly authorized by the operator. All model activity is on isolated port 11251. Native source remains `2affa231958292feec6669c1a270eef839c165b1`; executable SHA-256 `0c1374946155fc0b83a5d6bc76981fbc8c2de5306294d027ccdfd211a84b0c70`; probe SHA-256 `17c5b9f8fc596e95a9336c0f4f936c836d9e3a0ee927f470d8dd308b97280c1e`. No rebuild, arithmetic, selective checkpoint-identity or admission-threshold change.

Original staged Python source was `555996ab903f6fdc9d2c400acd54fd6d720f16ec`. The live-revealed recovery correction is frozen at `12804131ad01c443b3ff60ec495503ccf5c7396f` and explicitly rebound in the same private runtime after verifying the coordinator/model locks and port. Prior bindings and the original Python file are archived. Installation UUID and SQLite journal were not recreated.

## Preserved failed evidence and repair

Private evidence base: `/Users/knagel/Flash-iOS-Release/2026-12-01/`.

1. `persistent-service-live-01`: model PID 69801, 15:13:50–15:13:53 PST. Host availability fell to 6,393,954,304 bytes, below the unchanged 6,442,450,944-byte reserve. Supervisor stopped/reaped its child; durable FAULTED state and one charged reservation persisted. No automatic retry. Operator separately confirmed memory readiness.
2. `persistent-service-live-02`: prior resource fault survived coordinator restart; acknowledgment launched nothing and retained accounting. Model PID 71030, 15:22:36–15:23:26 PST. Old copied checkpoint was naturally rejected (format/identity mismatch); 691-token prefix rebuilt and readiness inference completed. Required restore validation then deliberately refused the rebuilt-on-this-launch state. Child reaped and second reservation retained.
3. Fault acknowledgment and the test-driver free-port check then falsely rejected TCP TIME_WAIT as port ownership (`EADDRINUSE`) despite no listener. Minimal Python-only correction: `require_port_free()` first requires loopback connect refusal, then performs a SO_REUSEADDR bind. This avoids TIME_WAIT false positives while rejecting live exact-address and wildcard listeners. A naive reusable bind alone was rejected by the macOS wildcard-listener regression; failed test logs are preserved.
4. `persistent-service-live-03`: model-free phase-resume refusal because the earlier driver's cleanup error was the same EADDRINUSE false positive. No new reservation/model. Resume now admits only that precisely identified cleanup error, all prior launches recorded reaped, independently free port/model lock, unchanged count/installation/native identity and the exact completed checkpoint phase. Other cleanup errors remain blocked.
5. `persistent-service-live-04`: continues only the pending post-checkpoint scenarios. No checkpoint identity patch, repeated numerical qualification, ledger reset, refunded allowance or historical evidence deletion.

Regression coverage includes a recently closed accepted connection, live exact listener and live wildcard listener under ordinary and optimized Python. Final results are in [the sanitized machine-readable supplement](results/persistent-service-live-qualification-2026-12-01.json).

## Operating limits retained

6-GiB host reserve; RSS strictly below 16 GiB; three prelaunch GPU readings below 30%; cooperative model lock; fresh binary/source/model/recovery verification before each launch; native drain acknowledgment; child birth/ownership/reaping; 21,600-second per-process hard maximum. The isolated approval is explicitly test-only, finite to two hours and port 11251. Short renewal intervals do not establish six-hour endurance or month-long operation.

Physical logout/reboot/power failure/storage-device failure are not induced. No actual OOM is attempted. Any new real resource failure requires fresh operator confirmation before another model launch. Production RN-12 remains unauthorized regardless of isolated test outcome.

## Additional live finding: journal initialization contention

`persistent-service-live-04` completed A–C, stale-session/full-history checks and the controlled telemetry group. The subsequent child-exit coordinator refused before launch with `database is locked`. No new reservation or model was created; the constructor wrote the durable JOURNAL fault marker. Frequent read-only status calls were present, but the exact contending SQLite operation was not captured. This is an initialization-availability defect, not evidence of journal corruption or unsafe relaunch.

The minimal repair gives journal initialization a bounded one-second SQLite busy timeout, then restores `busy_timeout=0` for authoritative transactions. Real SQLite exclusive-lock tests prove a short initialization lock is tolerated, a sustained lock is refused, and the returned journal retains zero write wait. Existing concurrent-writer refusal, durability and corruption tests remain mandatory. No retry of a failed model or reservation refund is introduced. The phase-aware qualification continuation preserves A–C/telemetry evidence and runs only child-exit and service-manager/native-body cases after fresh artifact and ownership verification.


## Final results and evidence binding

| Group | Result | Evidence |
|---|---|---|
|A persistent operation|PASS|Four actual generations, three automatic renewals; each independently restored the 691-token prefix and returned READY before ready publication. Durable reservations and fresh UUIDs.|
|B active request|PASS|512-token SSE crossed D: first delta15:28:14.543, D15:28:15.555, DONE15:28:47.427, native A15:28:47.432, reaped15:28:47.491 PST. Finish/usage/DONE indices512/513/514; prompt44 + completion512 = total556.|
|C coordinator interruption|PASS|Only owned coordinator killed; worker EOF cleanup stopped/reaped model. New coordinator refused stale control/unclean state without a launch or allowance reset. Explicit acknowledgment proved port/lock freedom and saved-PID absence without adoption.|
|D durable faults|PASS|Controlled telemetry loss and owned child termination during visible decode; no false DONE; persistent fault survived coordinator restart; acknowledgments did not launch/refund. Initial real memory failure also remained latched until a new memory-ready confirmation.|
|E service manager|PASS|Unique qualification LaunchAgent only; start/status/logs/disable/enable/restart/stop/start/stop/disable; compatible restore after replacement; own-label bootout verified.|
|F remaining targeted cases|PASS within stated coverage|Accepted incomplete body proven in owned model by established TCP connection; native HTTP408/drain followed by new ready generation,62.391641s overall including restart. Actual duplicate coordinator refused while RUNNING without changes. Live-listener/identity/deadline-without-A negative permutations are model-free or accepted prior native evidence, not newly repeated heavyweight model tests.|

A–C and telemetry were executed against staged coordinator `12804131ad01c443b3ff60ec495503ccf5c7396f`. Remaining child-exit/manager/body tests and final artifact verification used `7377bcd149d520fd93dfaaa2a80eb43d9afd5641`. The only intervening runtime change is the bounded journal initialization wait; transaction busy timeout is still zero. Tests of that change passed in normal and optimized Python and through subsequent actual coordinator/LaunchAgent startups. Previously passed automatic-renewal and numerical tests were not relabeled as newly rerun on the later freeze.

Final external driver SHA-256: `b9675b9d73fb43d0f5af358ca57484f90ba803f24c68dd5f9413d68a3f07b644`. Native/probe identities above are unchanged. Final `check` authenticated48 native files,12 Python dependencies,49 model files, interpreter, profile and recovery assets. Runtime/manifest replacements were made only while the isolated coordinator/model locks and port were free, with archived prior bindings. The tested selective checkpoint compatibility mechanism was not changed.

**127/127 model-free tests PASS under ordinary Python;127/127 PASS under `python -O`.** Logs: `journal-final-normal.log` and `journal-final-optimized.log`, plus focused lock/listener/resume tests and preserved initial failed regressions. The raw files are copied to `~/Library/Application Support/Flash-iOS/Qualification/20261126/service-01/evidence/live-development-20261201/`.

All12 actual models have ended;10 launches independently restored/reused691 prefix tokens (the initial resource-failed and natural-rebuild launches are excluded). After explicit memory readiness, minimum measured host availability was7,243,792,384 bytes (6.7463GiB), maximum model RSS2,387,542,016 bytes (2.2236GiB). Every recorded successful-start GPU preflight ended in three readings below30. These are admission/cleanup observations, not performance benchmarks.

Final state STOPPED/disabled; port11251 and both model/coordinator locks free; every recorded model PID absent; qualification LaunchAgent print returned113 after own-label bootout; no unacknowledged SQL faults or fault marker. All12 reservations remain charged. Historical crash reservation7 retains its original `reaped=0` journal field: the dead coordinator cannot manufacture reaping evidence. Worker result records termination; fresh acknowledgment independently proved original PID/birth absence and free port/lock. No history was rewritten to conceal this crash window.

The short-lived qualification approval was archived and explicitly revoked after completion. No later production/30-day authority is implied. RN-05–11 are qualified within the logged-in-user, local-durable-journal envelope described here; RN-12 remains separately unauthorized. Physical logout/reboot/power/storage failure, six-hour and30-day endurance are NOT RUN. Client generations require discarding old resident IDs and full-history resubmission; uncertain external tools are never automatically retried.

## Exact commands executed

From `/private/tmp/flash-persistent-service-live-20261201`, the final model-free commands were:

```bash
PYTHONPATH=tools /usr/bin/python3 -m unittest test_persistent_service test_persistent_resource_resume test_persistent_port_reuse test_service_journal_open test_native_drain test_native_drain_supervisor.SupervisedDrainTests test_native_drain_guards test_supervised_renewal test_c11_supervisor test_production_plan test_historical_recovery_plan
PYTHONPATH=tools /usr/bin/python3 -O -m unittest test_persistent_service test_persistent_resource_resume test_persistent_port_reuse test_service_journal_open test_native_drain test_native_drain_supervisor.SupervisedDrainTests test_native_drain_guards test_supervised_renewal test_c11_supervisor test_production_plan test_historical_recovery_plan
```

The final live continuation command (historical execution, not permission to rerun against the now-revoked completed installation) was:

```bash
/usr/bin/python3 -u tools/qualify_persistent_service.py \
 --runtime '/Users/knagel/Flash-iOS-Release/2026-11-26/persistent-service-runtime-01' \
 --root '/Users/knagel/Library/Application Support/Flash-iOS/Qualification/20261126/service-01' \
 --out '/Users/knagel/Flash-iOS-Release/2026-12-01/persistent-service-live-05' \
 --operator-exclusive-model --approve-isolated-fixture \
 --resume-after-telemetry-report '/Users/knagel/Flash-iOS-Release/2026-12-01/persistent-service-live-04/result.json'
```

Earlier commands used the same runtime/root and new `persistent-service-live-01` (fresh),`-02` (`--resume-resource-report ...live-01/result.json --operator-memory-ready`),`-03`/`-04` (`--resume-after-checkpoint-report ...live-02/result.json`) output directories. Attempt03 failed its phase-resume precondition check; it created no model or reservation, and its evidence is retained unchanged. The first auxiliary duplicate-coordinator observation happened between generations in VERIFYING; its RUNNING-only test precondition failed despite correct refusal and unchanged counts. That artifact is retained; the separately recorded RUNNING negative test passed. No numerical tolerance or native source change occurred.

## Final disposition

**PERSISTENT SERVICE QUALIFIED — AWAITING PRODUCTION INSTALLATION AUTHORIZATION**

This is isolated engineering qualification, not production deployment permission. Installation, migration, activation and a real recurring operating policy require a separate authorization. Existing production and recovery binaries/launch configuration are intact.
