# Persistent service installation and migration — 2026-11-26

**RN-12 NOT AUTHORIZED. No production installation or migration performed.** All commands below are reviewed procedures, not an instruction to execute a production cutover now. Existing legacy executables, current production process/configuration, approvals and backups remain intact.

## Prepared layout

Runtime staging: `/Users/knagel/Flash-iOS-Release/2026-11-26/persistent-service-runtime-01`, physically copied qualified binary/probe/native files and Python dependency closure. Operational qualification state: `~/Library/Application Support/Flash-iOS/Qualification/20261126/service-01`. The runtime is not in tmp/Drive; state/journal is outside the source checkout. Staging does not approve a policy or install a service. Production may later use reviewed `~/Library/Application Support/Flash-iOS/Service/` with its own installation UUID and explicit policy.

The checkpoint key includes the shader absolute path. A copied checkpoint may correctly reject after relocation. Do not patch its identity. The isolated driver requires natural rejection/rebuild, a recorded expected startup fault, explicit owner acknowledgment with fresh verification, and subsequent successful restoration at the stable location. This new stable-location live demonstration remains a qualification gate until recorded PASS.

## CLI

Use the authenticated interpreter explicitly when testing, e.g. `/usr/bin/python3 /ABS/RUNTIME/tools/persistent_service.py --root /ABS/STATE --policy /ABS/PRIVATE/POLICY COMMAND`. Installed `tools/flash-service` is the equivalent wrapper; a different interpreter fails identity verification. JSON is the default; --json is accepted.

- `prepare`: fresh private state/journal/installation UUID and an **unapproved** template; refuses overwrite.
- `check`: non-model verification of current journal, policy and artifacts, no launch.
- `start --foreground`: directly owned coordinator, also the LaunchAgent entry; no silent detach. Default `start` uses only a verified registered-job receipt/arguments and kickstart without -k.
- `status`: authenticated live state or conservative offline state; never PID-file-only running.
- `stop`: native drain, await owned shutdown. `stop --emergency` explicitly permits interruption and faults the service; inspect before acknowledgment.
- `restart`: ready generation only, drain/exit, fresh reservation/admission, wait for a new ready UUID. Rate limits still apply.
- `logs`: event kinds/timestamps only by default, no model prompts/authorization payloads.
- `disable`: durable startup/renewal disable marker; does not immediately stop the current model. `enable`: verify and stage reviewed plist, clear disable; does not bootstrap production.
- `acknowledge-fault --note 'explicit reviewed reason'`: fresh ownership/artifact verification, append acknowledgment, preserve every reservation/fault, never start a model.
- `version`: coordinator version/hash plus qualified expected native identity; use check for observed artifact verification.

## Isolated LaunchAgent qualification

The label is `net.kingdomdesigns.flash-ios.qualification.<installation-UUID>`. `enable --bootstrap-qualification` is allowed only for a valid11251 policy; it records PREPARED then COMMITTED installation receipts, bootstraps this unique label, and permits no takeover of an existing label. A job refuses a partial receipt. No production label or ~/Library/LaunchAgents file is installed by this option. KeepAlive=false, explicit env/interpreter/argv, private stdout/stderr; no uncontrolled restart loop. A tiny SQLite-only job has independently exercised bootstrap/print/disable/enable/bootout. Actual isolated service/model LaunchAgent operation passed the [December 1 qualification](persistent-service-live-qualification-2026-12-01.md). This does not authorize production registration or migration.

After a test, use `stop`, verify owned exit and lock/port release, then `launchctl bootout gui/$(id -u)/EXACT_QUALIFICATION_LABEL`. Never bootout a name inferred from a port. If a partial installation remains, inspect exact registered arguments and private receipt, keep startup blocked, and reconcile only that qualification label. Do not overwrite a foreign job.

## Future production install (separate authorization)

The [December 2 RN-12 preflight and migration procedure](rn12-production-preflight-2026-12-02.md) records the staged identities and exact authorized-cutover commands for this Mac. Use that procedure for the staged installation.

1. Architect accepts RN-05–11 evidence, including actual four-generation operation, crash/fault and service-manager tests. Confirm a fresh exclusive window, binary/source/model/recovery and coherent cache backup.
2. Stage the exact runtime at its final permanent path. Authenticate48 native files, Python closure/interpreter, model49, profile and recovery. Seed/rebuild/restore the final-path checkpoint under isolated11251 first; port changes do not justify editing cache identities.
3. Provision the final private journal once. Operator separately reviews a finite recurring policy (proposed30days, actual rate/ceiling) bound to that installation and source. No old cutover approval refresh.
4. Separate RN-12 authorization creates a complete owner0600 `production-installation.json` matching the **unapproved example's** identities, state/runtime roots, UID, source, binary and label `net.kingdomdesigns.flash-ios.service`. Development code never creates this approved production receipt. Missing/incomplete/mismatched receipt blocks11241 before launch.
5. Identify and gracefully stop the actual old owner through its reviewed channel; verify exit, free11241, no cache writers and recovery readiness. No historic PID, killall, port-only signal or assumed launchd owner.
6. Prepare/inspect the exact production plist (KeepAlive=false, absolute env/interpreter/paths, `start --foreground --launchagent`), bind its receipt and installation identity, then bootstrap per-user `gui/UID` only after explicit authorization. Development's bootstrap flag refuses production11241. Register and activate using the reviewed production installation procedure with its committed receipt; never mark an ambiguous registration complete.
7. Run bounded API/generation/drain acceptance; preserve receipts and rollback. No numerical/performance retest is implied by a Python-only install.

Normal shutdown uses the private control interface. Disable startup separately from stop; bootout only the authenticated own label. Uninstall only after verified owned shutdown: preserve SQLite journal/WAL-consistent backup, fault/count history, logs, profiles, source/binary and recovery; remove only the reviewed plist/registration. Do not delete operational history to reset allowance.

A per-user LaunchAgent is a logged-in user service, not a root daemon or pre-login availability guarantee. Logout/reboot and ambiguous shutdown may deliberately leave a durable fault requiring owner review; no KeepAlive workaround or automatic fault clearing. Actual logout/reboot behavior has not been physically exercised.
