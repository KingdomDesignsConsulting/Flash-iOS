# Persistent service qualification — 2026-11-26

**Current qualification (December 1):** [Live closure, repairs and exact identities](persistent-service-live-qualification-2026-12-01.md). RN-05–11 passed within its documented scope; RN-12 remains unauthorized. The November 26 report below is preserved as historical evidence, including its then-pending gates.

**CONDITIONAL — SPECIFIC OPERATIONAL GATES REMAIN**

## Tested and staged identity

Branch `work/persistent-service-coordinator-20261126`, base06074025eb08b2ab2149b7eb158c2d159f5b8ab8. Implementation freeze **555996ab903f6fdc9d2c400acd54fd6d720f16ec**; documentation/evidence publication is a separate commit. The runtime-core suite was run on d53556c;555996a changes only the CLI shebang to the reviewed system interpreter, separately smoke-tested with PATH unavailable. No native source differences from accepted2affa23. Qualified binary0c1374946155fc0b83a5d6bc76981fbc8c2de5306294d027ccdfd211a84b0c70 and probe17c5b9f8fc596e95a9336c0f4f936c836d9e3a0ee927f470d8dd308b97280c1e reused without rebuild. Existing production9f6ffea… and its installation remain unchanged.

Private stable runtime `/Users/knagel/Flash-iOS-Release/2026-11-26/persistent-service-runtime-01`; private journal/state `~/Library/Application Support/Flash-iOS/Qualification/20261126/service-01`. Full actual staging verification passed:48 native bindings, Python import closure/interpreter, binary/probe,49 model contents, profile, ready-request asset, recovery archive/selected fallback. Policy is **unapproved**, and its journal has **zero launch reservations**. Verification does not authorize a model. No production endpoint requests or model launches occurred in this workstream.

## Executed model-free suite

Both ordinary Python and `python3 -O`:

```bash
PYTHONPATH=tools PYTHONPYCACHEPREFIX=/private/tmp/service-pycache python3 -m unittest test_persistent_service test_native_drain test_native_drain_supervisor.SupervisedDrainTests test_native_drain_guards test_supervised_renewal test_c11_supervisor test_production_plan test_historical_recovery_plan
```

**118 tests PASS in each interpreter**:45 new persistent-service methods plus73 accepted baseline methods. Subtests include real subprocess SQLite crash windows; no transformer weights loaded. Native numerical qualification was not repeated.

Coverage: durable reservation/restart/rolling accounting; approval-copy/rename without refunds; backward/forward clocks; persistent fault + acknowledgment retaining history; no launch on missing/corrupt/readonly/full journal; real SQLite SQLITE_FULL via max_page_count (not actual host disk fill); concurrent writers and interrupted transactions; atomic status failure; journal/symlink/companion/mode protections; real owner-authenticated Unix sockets; stale sockets; spawned supervisor-worker RPC/reaping with synthetic probe; simulated four generations/three renewals; policy revocation drainage; status-versus-intentional-shutdown race; partial installation receipt/config mismatch; registered argv/KeepAlive refusal; production installation capability absent/unapproved; saved PID/birth refusal without adoption; authorization expiry immediately before spawn and fresh post-authorization memory refusal. No release-critical validation depends on Python assert statements.

There are limits: model-free four-generation tests use an injected backend; the worker transport test uses a synthetic probe and never calls model start. Existing drain tests use the actual C barrier/tiny processes, not a loaded transformer. Controlled write/replace failure and real SQLITE_FULL are not physical disk-loss/power-cut tests. No actual logout/reboot was induced.

## Isolated LaunchAgent fixture

A unique `net.kingdomdesigns.flash-ios.qualification.sqlite.<UUID>` job ran a tiny real SQLite-writing process. Bootstrap, job completion/print, disable/enable, bootout and absence-after-bootout passed. No KeepAlive; no model; no production label or ~/Library/LaunchAgents installation. Private evidence: `~/Library/Application Support/Flash-iOS/Qualification/20261126/launchd-fixture-b57b89b3407544fea471856639e96300/result.json`. This is not qualification of the complete coordinator/model under launchd.

## Failures preserved and corrected

- Initial mocked coordinator status publication passed a duplicate ownership_verified keyword; fixed and regression-covered.
- Worker installation gate referenced installation_hash before assignment; fixed before any live run, real spawned-worker test passes.
- WAL symlink fixture initially assumed SQLite removed its scratch WAL on close; corrected only the isolated fixture.
- A staging receipt correctly refused a non0700 parent; stored in the existing private state directory instead, without rebuilding/resetting state.
- Review found a GPU-wait authorization-expiry race; added optional pre-spawn callback plus fresh memory sample, with refusal tests. Existing production supervisor copy was not changed.

Raw development test logs remain in worktree benchmark-logs and a durable private evidence copy referenced by JSON; failed logs were retained. No real model resource failure occurred in this workstream, because no model was launched. Prior native-drain failures remain their historical evidence, not this workstream's outcomes.

## Pending live qualification

A new exclusive-model window was requested after the model-free suite passed. **No answer/authorization for this workstream's model window has been received at report publication.** Earlier windows belonged to earlier qualification attempts and were not reused. Live groups A–F remain **NOT RUN** here:

- Stable-path natural checkpoint rejection/rebuild, acknowledgment and subsequent restore.
- Four actual model generations/three automatic renewals with journal reservations and new UUID publication.
- Complete SSE response spanning renewal; stale session rejection and full-history resubmission.
- Controlled coordinator death/restart, orphan refusal and preserved allowances.
- Persistent telemetry/owned-child-exit faults, refusal after restart and acknowledgment without launch.
- Full coordinator/model LaunchAgent start/stop/restart/status/logs/enable/disable.
- An accepted incomplete HTTP body held to the native bounded read deadline.

`tools/qualify_persistent_service.py` implements these targeted groups, scoped to11251, explicit exclusive-window and isolated-fixture approval flags, <=2hour test policy, fresh private output and unchanged6GiB/16GiB/GPU/model-lock/21600s constraints. It stops on real resource refusal and does not automatically retry or clear it. It has been syntax/help checked; **not executed with the model**, so its own live orchestration is not yet qualified. Expected relocation failure is separately recorded before explicit test acknowledgment; no checkpoint header is patched. The test-only60s interval is not a production policy.

Exact prepared command, **only after the operator confirms the exclusive window**:

```bash
cd /private/tmp/flash-persistent-service-20261126
/usr/bin/python3 tools/qualify_persistent_service.py \
 --runtime '/Users/knagel/Flash-iOS-Release/2026-11-26/persistent-service-runtime-01' \
 --root '/Users/knagel/Library/Application Support/Flash-iOS/Qualification/20261126/service-01' \
 --out '/Users/knagel/Flash-iOS-Release/2026-11-26/persistent-service-live-01' \
 --operator-exclusive-model --approve-isolated-fixture
```

Do not run with production/another model active. The driver may create only the explicit isolated short-lived approval, not a production/30day approval. If it fails, preserve its root/journal/output and investigate; do not erase counts or reuse output to force success. RN-12 production installation remains separately blocked even after isolated qualification.

## Disposition

Implementation, private staging,117/117 model-free tests in each mode, and tiny LaunchAgent behavior are evidenced. These do **not** establish unattended actual-model operation. RN-05–11 require targeted live evidence and any repairs it reveals; remaining physical logout/reboot/storage-loss limits must be stated. RN-12 is not authorized. See the gate matrix, design, installation and recovery documents. No merge, production install or migration performed.
