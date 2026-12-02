# Flash-iOS RN-12 production preflight — December 2, 2026

**RN-12 PREFLIGHT READY — AWAITING FINAL INSTALLATION AUTHORIZATION**

The Architect accepted RN-01 through RN-11 on December 1 at `1918bc2111f3b1d9a6f39e3bbbd396cfdd2212d2`. The RN-12 Python runtime freeze is `b683167ba75d88424cf6d8972b579a52bff1d2bc`. Native source remains `2affa231958292feec6669c1a270eef839c165b1`. The existing binary SHA-256 is `0c1374946155fc0b83a5d6bc76981fbc8c2de5306294d027ccdfd211a84b0c70`, Mach-O UUID `CAF1BE7E-D61F-3970-977F-28D9B0BE4748`. Resource probe SHA-256 is `17c5b9f8fc596e95a9336c0f4f936c836d9e3a0ee927f470d8dd308b97280c1e`. The reduced scope is model-free. Native code and the executable were neither edited nor rebuilt.

The coordinator and native backend use one loopback availability check. It requires TCP connection refusal before using a reusable bind to tolerate TIME_WAIT. Exact-address and wildcard listeners are refused. The native backend uses the check before GPU admission, again after admission and through its owned shutdown check. A stop queued during scheduled drainage survives through acknowledgment and reaping. The coordinator also checks pending stop after any subsequent artifact verification and before reserving a replacement. A premature restart returns an error before it can close admission. The run loop also checks the generation and minimum interval before acting on a queued restart.

Focused test groups passed **17/17 in normal and optimized Python**. The complete 127-case accepted suite plus four new test methods passed **131/131 in each mode**. Real sockets exercised TIME_WAIT and both live listener types. A deterministic test drove stop intent while busy, at acknowledgment and during owned reaping. The early-restart tests checked both the control reply and whether the coordinator would begin drainage. The first focused run caught an unintended change to how the internal socket helper returned errors. The fix kept that helper's existing reply contract and moved rejection handling to the CLI. The initial failure and passing logs are preserved privately.

The private production stage is stopped and disabled, with installation UUID `59741bb2-31ec-448b-8199-560c196c86d7` and zero reservations. The qualification journal stays separate with all 12 reservations. Its previous runtime bindings and the replaced Python files are archived. The first private plist named the build worktree instead of the staged coordinator. Independent verification caught the mismatch before registration. I regenerated the plist and its receipt from the staged module and preserved the rejected files. The runtime still resides at its qualified path and retains the byte-identical checkpoint and profile. The production recurring policy is unapproved with zero validity dates. Its settings are 30 days from later approval, port 11241, renewal at 19,800 s, minimum launch interval 18,000 s, per-process cap 21,600 s, 5 launches per rolling 86,400 s and 150 cumulative launches. The 6 GiB reserve, strict RSS below 16 GiB, GPU admission and native 32,768-token limit are preserved. Unexpected failures latch. Qualification fault injection and automatic historical rollback are disabled.

At **13:08:52 PST**, port 11241 had no listener, the expected production LaunchAgent label was absent and a process search found no matching active Flash inference executable. The subsequent preflight rechecked both ports and label absence. The 13:17:14 PST ownership check again found no listener, no matching inference process and no production LaunchAgent. Available memory during artifact verification was 9.62 GiB. GPU at the later check read 12%, 14% and 15%. These were point-in-time observations. No previous owner needed a shutdown. No production HTTP request, registration, model launch or migration was performed.

Private evidence and exact dependency hashes are in [the sanitized preflight record](results/rn12-production-preflight-2026-12-02.json). Historical software rollback archive verification passed eight entries. The staged warm caches were copied under the exclusive model lock and verified by checksum and a second source inventory. These are same-disk software recovery backups.

To reproduce the model-free checks from the development checkout, run the following commands. The cutover, activation and rollback commands below were syntax checked and left unexecuted. The preflight verifier ran against the actual staged runtime and backups.

```zsh
export PYTHONPATH=tools
suite=(test_persistent_service test_persistent_resource_resume test_persistent_port_reuse
       test_service_journal_open test_native_drain test_native_drain_supervisor.SupervisedDrainTests
       test_native_drain_guards test_supervised_renewal test_c11_supervisor
       test_production_plan test_historical_recovery_plan)
/usr/bin/python3 -B -m unittest "${suite[@]}"
/usr/bin/python3 -B -O -m unittest "${suite[@]}"
```

## Migration commands for the authorized operator

The commands that create approval, install, register, start, change a running service or initiate rollback are for a separately authorized cutover. Use a logged-in Terminal as the bound operator UID 501. Keep client traffic paused through acceptance.

Set these variables once in the cutover Terminal.

```zsh
rs='/Users/knagel/Library/Application Support/Flash-iOS/Service'
rr='/Users/knagel/Flash-iOS-Release/2026-11-26/persistent-service-runtime-01'
re='/Users/knagel/Flash-iOS-Release/2026-12-02/rn12-preflight-01'
rh='/Users/knagel/Flash-iOS-Release/2026-11-17'
rl='net.kingdomdesigns.flash-ios.service'
rd="gui/$(id -u)"
rj="$rd/$rl"
rp="/Users/knagel/Library/LaunchAgents/$rl.plist"
flash() {
  /usr/bin/python3 -E -s -B "$rr/tools/persistent_service.py" \
    --root "$rs" --policy "$rs/policy.approved.json" "$@"
}
```

1. **Confirm actual owner and quiescence.** The following commands are read-only. A listener is evidence of a socket owner. Confirm that process's parent, executable and launcher before using any stop channel.

   ```zsh
   /bin/date '+%F %T %Z'
   /usr/sbin/lsof -nP -iTCP:11241 -sTCP:LISTEN
   /bin/launchctl print "$rj"
   /bin/ps -axo pid,ppid,lstart,command | rg '([/]infer[^ ]*|supervise_qualified_serve[.]py|persistent_service[.]py)'
   ```

   If the listener PID and parent identify a prior foreground supervisor, use `/bin/ps -p PID,PARENT -o pid,ppid,lstart,tty,command` and `/usr/sbin/lsof -a -p PID -d cwd,txt` with the freshly observed numeric IDs and find the owning Terminal. Use **Control-C in that supervisor's Terminal**, then wait for its result and reaping record. For an identified managed owner, use that owner's reviewed graceful stop and inspect its exit evidence. An unknown or unrelated owner blocks cutover. The December 2 snapshot supplies no process ID to signal. Recheck the port after any shutdown.

2. **Reverify the stage and both backups.** The two expected SHA-256 values authenticate the private verifier and stage input. The verifier checks the existing 48 native inputs, Python import closure and interpreter, binary, probe, all 49 model files, Zstd, profile and recovery bindings. It also checks both backups, cache quiescence, the disabled journal and absence of listeners and the LaunchAgent.

   ```zsh
   (
     set -e
     cd "$re"
     printf '%s\n' \
       '7bb21683b37f113a90c259587bbd8a14a78b957ef507b90ae1ec35799513864f  verify_rn12_preflight.py' \
       '29649c2fa60a8984407de42b9e97756a5b61b7d4be02d24c393d44938a125655  staging.json' | /usr/bin/shasum -a 256 -c -
     /usr/bin/python3 -E -s -B "$re/verify_rn12_preflight.py" --stage "$re/staging.json"
   )
   ```

   If a cache or protected generation changed, capture and authenticate a fresh coherent backup while quiescent before continuing. Recheck available host memory and GPU immediately before starting. The worker checks them again before spawn, including three GPU samples strictly below 30%.

   ```zsh
   "$rr/metal_infer/flash-serve-resource-probe" 0
   for sample in 1 2 3; do
     /usr/sbin/ioreg -r -c AGXAccelerator -d 1 | rg -o '"Device Utilization %"=[0-9]+'
     /bin/sleep 1
   done
   ```

3. **Create the authorized records after final approval.** Keep the disabled marker in place. The hash check ties approval to the reviewed unapproved payload. The manager receipt starts in PREPARED and the installation capability remains incomplete.

   ```zsh
   /usr/bin/python3 -E -s -B - "$rs" "$rr" <<'PY'
   import os, sys, time
   from pathlib import Path
   root, runtime = map(Path, sys.argv[1:])
   sys.path.insert(0, str(runtime/'tools'))
   from persistent_service import readonly
   from service_journal import atomic_json, require
   from service_policy import validate, verify
   from supervised_renewal import coordinator_lock, digest, owned_json
   from supervise_qualified_serve import LOCK, require_port_free
   with coordinator_lock(LOCK), coordinator_lock(root/'coordinator.lock'):
       require_port_free(11241)
       journal = readonly(root)
       require(journal['state']=='STOPPED' and journal['launches_consumed']==0
               and (root/'disabled').is_file() and not (root/'policy.approved.json').exists(), 'stage changed')
       policy, sha = owned_json(root/'policy.unapproved.json')
       require(sha=='dc13e70d22b7c09f6e4857a6f88845e53e3096ba8ac2faad3c2a8f6d9d11ac5d', 'reviewed policy changed')
       verify(policy)
       install, _ = owned_json(root/'production-installation.json')
       manager, _ = owned_json(root/'production-launchagent.json')
       require(not install['approved'] and not install['complete'] and manager['phase']=='UNAPPROVED'
               and manager['plist_sha256']==digest(root/'LaunchAgent.staged.plist'), 'receipt changed')
       now = time.time()
       policy.update(approved=True, valid_from=now, valid_until=now+30*86400)
       validate(policy,journal['installation'],now)
       atomic_json(root/'policy.approved.json',policy)
       atomic_json(root/'production-installation.json',dict(install,approved=True,complete=False))
       atomic_json(root/'production-launchagent.json',dict(manager,phase='PREPARED'))
   PY
   ```

4. **Register, verify, then activate.** Run the first block with the service still disabled. A RunAtLoad attempt cannot start a model with incomplete receipts. Verify the registered argv and unchanged plist before committing both receipts. On an ambiguous or failed registration, keep the state disabled and reconcile the exact job before retrying.

   ```zsh
   (
     set -e
     /usr/bin/plutil -lint "$rs/LaunchAgent.staged.plist"
     umask 077
     set -o noclobber
     /bin/cat "$rs/LaunchAgent.staged.plist" > "$rp"
     /bin/launchctl enable "$rj"
     /bin/launchctl bootstrap "$rd" "$rp"
     /bin/launchctl print "$rj"
   )
   ```

   ```zsh
   /usr/bin/python3 -E -s -B - "$rs" "$rr" "$rp" <<'PY'
   import os, plistlib, subprocess, sys
   from pathlib import Path
   root, runtime, installed = map(Path, sys.argv[1:])
   sys.path.insert(0, str(runtime/'tools'))
   from persistent_service import plist, readonly, verify_registered_job
   from service_journal import atomic_json, require
   from service_policy import load, verify
   from supervised_renewal import coordinator_lock, digest, owned_json
   from supervise_qualified_serve import LOCK, require_port_free
   with coordinator_lock(LOCK), coordinator_lock(root/'coordinator.lock'):
       require_port_free(11241)
       journal = readonly(root)
       require(journal['state']=='STOPPED' and journal['launches_consumed']==0
               and (root/'disabled').is_file(), 'stage changed')
       path = root/'policy.approved.json'
       policy, _ = load(path,journal['installation'])
       verify(policy)
       manager, _ = owned_json(root/'production-launchagent.json')
       install, _ = owned_json(root/'production-installation.json')
       staged = root/'LaunchAgent.staged.plist'
       expected = plist(root,path,11241)
       require(manager['phase']=='PREPARED' and install['approved'] is True and install['complete'] is False
               and manager['plist_sha256']==digest(staged)==digest(installed)
               and plistlib.loads(installed.read_bytes())==expected and expected['KeepAlive'] is False,
               'registered configuration changed')
       target = f"gui/{os.getuid()}/{expected['Label']}"
       job = subprocess.run(['/bin/launchctl','print',target],capture_output=True,text=True,check=True)
       verify_registered_job(job.stdout,expected)
       atomic_json(root/'production-launchagent.json',dict(manager,phase='COMMITTED'))
       atomic_json(root/'production-installation.json',dict(install,complete=True))
   PY
   ```

   Activate only after both blocks succeed. `start` verifies the committed registered configuration and uses kickstart without `-k`.

   ```zsh
   flash check && flash enable && flash start
   ```

5. **Acceptance and management.** Before reopening traffic, require `RUNNING`, `ready:true`, `ownership_verified:true`, `checkpoint_restored:true`, a new nonempty generation, and a matching binary identity in status. The coordinator publishes ready only after the bounded READY/stop/usage request and compatible warm-prefix reuse. Confirm the listener is the owned native PID shown by status. Inspect its fresh private readiness and drain-generation records if any check fails.

   ```zsh
   flash status
   flash logs
   /usr/sbin/lsof -nP -iTCP:11241 -sTCP:LISTEN
   /usr/bin/curl --noproxy '*' --fail --max-time 5 http://127.0.0.1:11241/health
   /usr/bin/curl --noproxy '*' --fail --max-time 5 http://127.0.0.1:11241/v1/models
   ```

   Use `flash status`, `flash logs`, `flash stop`, `flash restart` and `flash disable`. Restart before the minimum interval leaves the service running. Disable blocks future launches and renewals. Use stop separately for a currently owned generation. On every replacement, discard prior resident session IDs and resubmit full history. Preserve completed tool outcomes. Reconcile any uncertain external action before retrying it.

6. **Recovery and uninstall.** Pause clients, run `flash disable`, then `flash stop` if a generation is running. Escalate to `flash stop --emergency` only for an actual safety emergency and preserve the resulting fault and partial request evidence. Before bootout, verify a trusted owner, reaped model, idle ownership lock and matching staged/installed plist. Keep the journal, manifests, checkpoint backup and prior runtime archive. The paths below remove only the exact registered job and its matching installed plist.

   ```zsh
   flash status
   /usr/sbin/lsof -nP -iTCP:11241 -sTCP:LISTEN
   /bin/launchctl print "$rj"
   /usr/bin/cmp -s "$rp" "$rs/LaunchAgent.staged.plist" && \
     /bin/launchctl bootout "$rj" && /bin/launchctl disable "$rj"
   /bin/launchctl print "$rj"   # Require missing service (113)
   /usr/bin/cmp -s "$rp" "$rs/LaunchAgent.staged.plist" && /bin/rm "$rp"
   ```

   Preserve a SQLite-consistent backup after confirming quiescence. Use a fresh private output directory and the SQLite backup API to include any committed WAL state.

   ```zsh
   /usr/bin/python3 -E -s -B - "$rs" "$re" <<'PY'
   import os, sqlite3, sys, tempfile
   from pathlib import Path
   root, evidence = map(Path, sys.argv[1:])
   os.umask(0o077)
   target=Path(tempfile.mkdtemp(prefix='retired-',dir=evidence))/'journal.sqlite3'
   source=sqlite3.connect((root/'journal.sqlite3').as_uri()+'?mode=ro',uri=True)
   with sqlite3.connect(target) as copy:
       source.backup(copy)
       if copy.execute('PRAGMA quick_check').fetchone()[0]!='ok':
           raise RuntimeError('journal backup failed integrity check')
   source.close()
   print(target)
   PY
   ```

   Historical rollback requires a fresh, separately authorized rollback record and the explicit historical context limitation acknowledgment. Preserve the 32K client budget externally if using the historical engine, which predates native request admission. Use the selected previously verified historical runtime with the existing recovery controller. Do not reuse the November 17 approval.

   ```zsh
   /usr/bin/shasum -a 256 -c "$rh/operational-restore-01/backup-checksums.sha256" && \
   /usr/bin/python3 -B "$rh/candidate-source/tools/launch_historical_recovery.py" \
     --selection "$rh/operational-restore-01/selected-recovery.json" \
     --selection-sha256 73dd74016ef1fbe77506ec758f76ce0a211ed19ddee16850e03d0e97c0ed1d21 \
     --probe "$rr/metal_infer/flash-serve-resource-probe" \
     --out "$re/rollback-$(/bin/date '+%Y%m%d-%H%M%S')" \
     --port 11241 --operator-exclusive-model \
     --production-rollback-plan "$re/rollback.fresh-approved.json" \
     --authorize-production-rollback
   ```

   The fresh rollback record must use the existing `rollback-plan.pending.json` schema. Bind the operator, archive, model and selection, and set an approved expiry within six hours. The recovery controller leaves the new installation state and its ledger intact. If any identity, resource, readiness or ownership check fails, leave traffic closed and preserve the evidence.
