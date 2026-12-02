#!/usr/bin/env python3
"""Verify the disabled RN-12 stage and its backups without authorizing or launching."""
import argparse
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads(args.stage.read_text())
    runtime = Path(evidence['runtime_root'])
    state = Path(evidence['state_root'])
    sys.path.insert(0, str(runtime / 'tools'))
    from persistent_service import manager_receipt_path, plist, readonly
    from service_journal import require
    from service_policy import validate, verify
    from supervise_qualified_serve import LOCK, telemetry, HOST_MIN
    from supervised_renewal import coordinator_lock, digest, owned_json

    with coordinator_lock(LOCK):
        qualified = state.parent / 'Qualification/20261126/service-01'
        require(readonly(qualified)['launches_consumed'] == 12, 'qualification reservations changed')
        journal = readonly(state)
        require(journal['state'] == 'STOPPED' and journal['launches_consumed'] == 0
                and journal['installation'] == evidence['installation'] and (state / 'disabled').is_file(),
                'production stage is not pristine and disabled')
        require(not (state / 'policy.approved.json').exists(), 'production approval already exists')
        policy, policy_hash = owned_json(state / 'policy.unapproved.json')
        require(policy_hash == evidence['policy_sha256'] and policy['approved'] is False
                and policy['valid_from'] == policy['valid_until'] == 0, 'unapproved policy changed')
        # Validate the proposed envelope in memory. This object never grants authority.
        validate(dict(policy, approved=True, valid_from=1, valid_until=1+30*86400),
                 evidence['installation'], now=2)
        require(policy['port'] == 11241 and not policy['qualification_faults'], 'wrong production envelope')
        verify(policy)
        manager, manager_hash = owned_json(manager_receipt_path(state, 11241))
        installation, installation_hash = owned_json(state / 'production-installation.json')
        require(manager_hash == evidence['manager_receipt_sha256'] and manager['phase'] == 'UNAPPROVED'
                and installation_hash == evidence['production_installation_sha256']
                and installation['approved'] is False and installation['complete'] is False,
                'unapproved receipts changed')
        staged = state / 'LaunchAgent.staged.plist'
        expected = plist(state, state / 'policy.approved.json', 11241)
        require(digest(staged) == evidence['plist_sha256'] == manager['plist_sha256']
                and plistlib.loads(staged.read_bytes()) == expected and expected['KeepAlive'] is False,
                'staged LaunchAgent differs from reviewed configuration')
        subprocess.run(['/usr/bin/plutil', '-lint', str(staged)], check=True)
        job = subprocess.run(['/bin/launchctl', 'print', f"gui/{os.getuid()}/{manager['label']}"],
                             capture_output=True, text=True)
        require(job.returncode == 113 and 'Could not find service' in job.stderr
                and not (Path.home() / 'Library/LaunchAgents' / (manager['label'] + '.plist')).exists(),
                'production LaunchAgent absence unverified')
        for port in (11241, 11251):
            listener = subprocess.run(['/usr/sbin/lsof', '-nP', f'-iTCP:{port}', '-sTCP:LISTEN'],
                                      capture_output=True, text=True)
            require(listener.returncode == 1 and not listener.stdout and not listener.stderr,
                    f'listener absence unverified on {port}')
        for dirname in ('warm-state', 'warm-tools-cache'):
            directory = runtime / dirname
            opened = subprocess.run(['/usr/sbin/lsof','-nP','-t','+D',str(directory)],
                                    capture_output=True, text=True)
            require(opened.returncode == 1 and not opened.stdout and not opened.stderr,
                    f'staged cache has open files or lsof failed: {directory}')
            actual = {str(file.relative_to(runtime)): digest(file) for file in directory.rglob('*')
                      if file.is_file() and not file.is_symlink()}
            expected_hashes = {name: sha for name, sha in evidence['cache_files'].items()
                               if name.startswith(dirname + '/')}
            require(actual == expected_hashes, f'staged {dirname} differs from verified backup')
        for checksums in (
            Path(policy['assets']['recovery_selection']['path']).parent / 'backup-checksums.sha256',
            args.stage.parent / 'warm-cache-checksums.sha256',
        ):
            subprocess.run(['/usr/bin/shasum', '-a', '256', '-c', str(checksums)], check=True)
        memory = telemetry(Path(policy['assets']['probe']['path']), 0)
        print(json.dumps(dict(
            stage_verified=True, installation=evidence['installation'], port=11241,
            coordinator_source=evidence['coordinator_source'], native_sha256=policy['binary_sha256'],
            launchagent_registered=False, policy_approved=False, launch_reservations=0,
            qualification_reservations=12, checkpoint_unchanged=True,
            host_available_bytes=memory['host_available_bytes'],
            host_reserve_check_at_observation=memory['host_available_bytes'] >= HOST_MIN,
        ), indent=2))


if __name__ == '__main__':
    main()
