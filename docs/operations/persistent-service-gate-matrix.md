# RN gate matrix — persistent coordinator and production installation

**PERSISTENT PRODUCTION SERVICE DEPLOYED — RN-12 PASS**

Scope and exact evidence: [December 1 live report](persistent-service-live-qualification-2026-12-01.md), [sanitized JSON](results/persistent-service-live-qualification-2026-12-01.json). November26 historical qualification is preserved separately. Native source2affa23/binary0c137494 unchanged; initial live source1280413, final Python-only initialization repair7377bcd. The [December 2 deployment report](rn12-production-deployment-2026-12-02.md) records production installation and endpoint acceptance.

| Gate | Status | Evidence and limits |
|---|---|---|
|RN-01 native admission/drain|PASS, prior accepted evidence retained|Frozen native executable; no numerical rebuild or tolerance change.|
|RN-02 isolated renewals|PASS|Prior two renewals; new durable coordinator four generations/three automatic renewals in group A.|
|RN-03 request/tool/session regressions|PASS in supported scope|Prior seven live follow-ups; new crossing512-token SSE complete before native A/reap; stale session409/full-history200. No Work B/MCP/GUI claim.|
|RN-04 resource/supervision invariants|PASS|Initial genuine host-reserve stop reaped and faulted; fresh operator confirmation before retry. Post-confirmation min6.7463GiB host, peak2.2236GiB RSS; GPU three<30, cooperative lock,21600s unchanged. Not a six-hour endurance claim.|
|RN-05 durable journal|PASS|Real process crash/reservation retention and12 charged launches; SQLite WAL/FULL; brief-open-lock correction plus sustained-lock/concurrent-write/corruption/full-database tests. No physical power-cut/storage-loss test.|
|RN-06 durable fault latch|PASS|Resource/telemetry/child-exit faults persist across coordinator restart. Fresh explicit ack checks ownership/artifacts, launches nothing, erases no history. TIME_WAIT recovery correction tested against real exact/wildcard listeners.|
|RN-07 persistent accounting|PASS|Three automatic renewals; crash/restart refusal; attempts/resumptions preserve all12 reservations. Model-free rolling/cumulative/minimum/clock/approval-copy tests. No counter reset.|
|RN-08 generation/client interface|PASS|Fresh UUID publication after checkpoint/READY; actual stale-session rejection and full-history resubmission; private authenticated status/control; atomic status tests.|
|RN-09 recurring policy|PASS, qualification approval only|Complete bound identities verified before launches; finite test-only11251 authority. Completed fixture archived/revoked. No production30day operating policy granted.|
|RN-10 fault qualification|PASS within documented coverage|127 normal +127 optimized model-free tests; live A–F combined with accepted prior native evidence. Physical logout/reboot/storage failure and long endurance NOT RUN; fail-closed/manual recovery semantics retained.|
|RN-11 CLI/service manager|PASS|Actual model/coordinator qualification LaunchAgent enable/disable/status/logs/restart/stop/start; accepted incomplete body408/drain/replacement; duplicate active coordinator refused. Own-label bootout verified; no KeepAlive/production install.|
|RN-12 production installation|PASS|Operator-authorized 30-day policy. Production installed and verified on 11241 after the activation CLI exited. See [December 2 deployment evidence](rn12-production-deployment-2026-12-02.md).|

Final isolated state: STOPPED/disabled, no recorded test model alive,11251 and ownership locks free, test LaunchAgent absent, no unacknowledged faults,12 reservations retained. Crash reservation7's original reaped bit is preserved; worker exit plus explicit PID/birth/port/lock reconciliation is recorded rather than fabricated history.

Architect owns review and any later RN-12 authorization. A logged-in per-user service is not a pre-login daemon or a proven unattended30day deployment. Future tests must preserve the existing journal and charged allowances; never reset it to repeat a passed scenario.
