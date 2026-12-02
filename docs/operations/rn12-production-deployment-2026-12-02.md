# Flash-iOS production deployment — December 2, 2026

**PERSISTENT PRODUCTION SERVICE DEPLOYED — RN-12 PASS**

The operator authorized the exact [RN-12 preflight and migration procedure](rn12-production-preflight-2026-12-02.md) at `66aecda3de753566bf4cdda0ee7ec4ac90db8eda`. Production now serves `qwen3.5` at `http://127.0.0.1:11241/v1` under the per-user LaunchAgent `net.kingdomdesigns.flash-ios.service`. The service remains running.

Fresh preflight authenticated the staged Python closure and interpreter, 48 native inputs, the native binary and resource probe, 49 model files, Zstd, the profile and both backups. It found no listener or previous production owner to stop and confirmed the start locks and separate journal. The original production installation and recovery assets were preserved. The qualification journal retains all 12 reservations.

| Event | December 2 (PST) |
|---|---|
| Thirty-day policy approved | 14:40:26.999 |
| LaunchAgent registered, service disabled | 14:40:41 |
| Installation and manager receipts committed | 14:41:12 |
| Activation CLI began | 14:41:33 |
| First and only launch reservation | 14:43:28.816 |
| Native supervisor started generation | 14:44:30.116 |
| Ready generation committed to journal | 14:44:45.719 |
| Independent acceptance after activation CLI exited | 14:44:56 and 14:45:25 |

At registration, the first RunAtLoad invocation refused the incomplete installation as intended. It consumed no model reservation and left no listener. The authorized operation continued only after actual launchd arguments and both receipts verified. The installed plist SHA-256 is `3faaece11f9f4efcfdf298a715bba5ed318c70dfc6a28ddb5db8885a2753d3ee` with KeepAlive false.

## Production acceptance

- Generation `2b48444b-858b-41dd-95da-df5abc0efc74` was RUNNING, ready, and ownership verified in both checks. Port 11241 belonged solely to its native process, bound to IPv4 loopback. Both `/health` and `/v1/models` returned HTTP 200.
- The bounded production completion returned exactly `READY` with finish reason `stop`. Usage was 713 logical prompt tokens plus 2 completion tokens. The compatible checkpoint supplied 691 cached tokens.
- Launchd reported the same coordinator PID as the authenticated control interface. Process ancestry was launchd (PID 1) → coordinator 13804 → supervisor 13826 → native model 13859. All three had no controlling TTY, and the same process tree and generation served requests after the activation CLI exited.
- The supervised launch passed three 0% GPU samples. In the first 89 telemetry samples, minimum available memory was 6.053 GiB and peak model RSS was 1.356 GiB. The 6-GiB reserve and strict 16-GiB RSS ceiling remain active.
- Frozen Python source `b683167ba75d88424cf6d8972b579a52bff1d2bc` ran with native source `2affa231958292feec6669c1a270eef839c165b1` and binary SHA-256 `0c1374946155fc0b83a5d6bc76981fbc8c2de5306294d027ccdfd211a84b0c70`. The native executable was reused without rebuild.

The 30-day approval expires **January 1, 2027 at 14:40:26 PST**. The first renewal is scheduled for **December 2 at 20:13:28 PST**. One of 150 reservations is charged. The minimum interval remains 18,000 seconds, the rolling limit is five launches per 86,400 seconds, and the hard per-process lifetime is 21,600 seconds. The native 32,768-token admission, GPU checks, cooperative lock, persistent fault latch and operator-only recovery remain in force. Scheduled production renewal has yet to occur. Prior isolated qualification covers renewal and drainage. This deployment verifies Terminal independence in the logged-in user session.

Sanitized records and hashes are in [deployment results](results/rn12-production-deployment-2026-12-02.json). Raw command and acceptance evidence is stored privately at `/Users/knagel/Flash-iOS-Release/2026-12-02/rn12-deployment-01`.

## Management commands

Run as the enrolled macOS user. The activation sequence executed after receipt verification was `flash check && flash enable && flash start`. The ready service does not require this shell to stay open.

```zsh
flash() {
  /usr/bin/python3 -E -s -B \
    '/Users/knagel/Flash-iOS-Release/2026-11-26/persistent-service-runtime-01/tools/persistent_service.py' \
    --root '/Users/knagel/Library/Application Support/Flash-iOS/Service' \
    --policy '/Users/knagel/Library/Application Support/Flash-iOS/Service/policy.approved.json' "$@"
}
flash status
flash logs
```

Use `flash stop` to drain and stop the current model. Use `flash restart` to request a drain and replacement once the minimum interval has elapsed. Use `flash disable` to prevent future starts or renewals. To stop and prevent future startup, run `flash disable && flash stop` while the generation is running. To explicitly resume a healthy, stopped and disabled installation with a still-valid policy, run `flash enable && flash start`. After any unexpected failure, inspect `flash status` and `flash logs` and follow [fault recovery and uninstall](rn12-production-preflight-2026-12-02.md#migration-commands-for-the-authorized-operator). Fault acknowledgment preserves accounting. A historical rollback needs separate authorization.

After a replacement, clients must discard the previous generation's resident session IDs and resubmit full history. External tool outcomes need reconciliation before a retry.
