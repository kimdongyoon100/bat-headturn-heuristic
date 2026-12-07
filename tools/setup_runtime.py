"""Prepare an isolated, pinned SLAM-LLM checkout with the BAT inference patch.

This downloads source code only. It never installs packages, downloads weights,
changes an existing checkout, or starts model inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'patches/runtime-manifest.json'
PATCH = ROOT / 'patches/bat-inference-runtime.patch'


def run(*command, cwd=None):
    return subprocess.run(command, cwd=cwd, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(destination, manifest):
    if run('git', 'rev-parse', 'HEAD', cwd=destination) != manifest['upstream_commit']:
        raise ValueError('Runtime HEAD differs from the pinned upstream commit.')
    for group in ('patched_files', 'unchanged_files'):
        for relative, expected in manifest[group].items():
            path = destination / relative
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f'Runtime file differs from the inference snapshot: {relative}')


def main():
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=manifest['upstream_url'],
                        help='Upstream Git URL, or an existing local clone for an offline setup.')
    parser.add_argument('--destination', type=Path, default=ROOT / 'vendor/SLAM-LLM')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    destination = args.destination.expanduser().resolve()
    if digest(PATCH) != manifest['patch_sha256']:
        raise ValueError('The inference patch differs from its recorded SHA256.')
    if args.verify_only:
        verify(destination, manifest)
    else:
        if destination.exists():
            raise FileExistsError('Destination exists; choose a new directory or use --verify-only.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        run('git', 'clone', '--no-checkout', '--no-hardlinks', args.source, str(destination))
        run('git', 'checkout', '--detach', manifest['upstream_commit'], cwd=destination)
        run('git', 'apply', '--check', str(PATCH), cwd=destination)
        run('git', 'apply', str(PATCH), cwd=destination)
        verify(destination, manifest)
    print(json.dumps({'runtime': str(destination),
                      'upstream_commit': manifest['upstream_commit'],
                      'patch_sha256': manifest['patch_sha256'],
                      'verified': True}, indent=2))


if __name__ == '__main__':
    main()
