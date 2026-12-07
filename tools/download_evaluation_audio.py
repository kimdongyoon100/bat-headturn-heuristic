"""Download and verify the exact WAV files used in the frozen BAT evaluation.

Only the Python standard library is needed. No model inference is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CHUNK_SIZE = 8 * 1024 * 1024


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def basename(value: str) -> str:
    """Accept the portable, single-component names used by this dataset."""
    if (not isinstance(value, str) or not value or value in ('.', '..')
            or '/' in value or '\\' in value or ':' in value):
        raise ValueError(f'Unsafe filename: {value!r}')
    return value


def check_file(path: Path, sha256: str, size: int | None = None) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a regular file: {path}')
    if size is not None and path.stat().st_size != size:
        raise ValueError(f'File size mismatch: {path}')
    if digest(path) != sha256:
        raise ValueError(f'SHA256 mismatch: {path}')


def verify_directory(directory: Path, asset: dict) -> None:
    """Check the trusted manifest hash, all WAV hashes, and exact file inventory."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f'Expected an extracted dataset directory: {directory}')
    manifest = directory / 'manifest.json'
    check_file(manifest, asset['manifest_sha256'])
    records = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(records, list) or len(records) != asset['scene_count']:
        raise ValueError('Scene count differs from the release catalog.')
    fields = (('audio_path', 'audio_sha256'),) if asset['mode'] == 'baseline' else (
        ('audio_path_30', 'audio_sha256_30'), ('audio_path_70', 'audio_sha256_70'))
    expected = {'manifest.json'}
    wav_count = 0
    audio_bytes = 0
    for row in records:
        for path_field, hash_field in fields:
            name = basename(row[path_field])
            if not name.endswith('.wav') or name in expected:
                raise ValueError(f'Invalid or repeated WAV filename: {name}')
            path = directory / name
            check_file(path, row[hash_field])
            expected.add(name)
            wav_count += 1
            audio_bytes += path.stat().st_size
    if wav_count != asset['wav_count'] or audio_bytes != asset['uncompressed_audio_bytes']:
        raise ValueError('WAV count or byte count differs from the release catalog.')
    for name, sha256 in asset.get('extra_files', {}).items():
        name = basename(name)
        if name in expected:
            raise ValueError(f'Repeated extra filename: {name}')
        check_file(directory / name, sha256)
        expected.add(name)
    actual = {path.name for path in directory.iterdir()}
    if actual != expected:
        raise ValueError(f'Unexpected dataset files: {sorted(actual ^ expected)}')


def download_asset(asset: dict, cache_dir: Path) -> Path:
    """Stream a public release asset, checking both its size and SHA256."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / basename(asset['name'])
    if destination.exists() or destination.is_symlink():
        check_file(destination, asset['sha256'], asset['size_bytes'])
        return destination
    if not asset['url'].startswith('https://'):
        raise ValueError('Release downloads must use HTTPS.')
    request = urllib.request.Request(asset['url'], headers={'User-Agent': 'bat-headturn-heuristic'})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix='.download-', dir=cache_dir, delete=False) as out:
            temporary = Path(out.name)
            received = 0
            with urllib.request.urlopen(request, timeout=120) as response:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > asset['size_bytes']:
                        raise ValueError('Download exceeds the expected archive size.')
                    out.write(chunk)
        check_file(temporary, asset['sha256'], asset['size_bytes'])
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f'Archive cache already exists: {destination}')
        temporary.rename(destination)
        return destination
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def install_archive(archive: Path, output_dir: Path, asset: dict) -> Path:
    """Verify before extraction, reject links/traversal, and install atomically."""
    mode = asset['mode']
    if mode not in ('baseline', 'headturn'):
        raise ValueError(f'Unknown dataset mode: {mode!r}')
    destination = output_dir / mode
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Dataset already exists: {destination}. Use --verify-only to check it.')
    check_file(archive, asset['sha256'], asset['size_bytes'])
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.extract-', dir=output_dir) as temporary:
        staging = Path(temporary)
        mode_dir = staging / mode
        mode_dir.mkdir()
        seen = set()
        expanded = 0
        with tarfile.open(archive, 'r:gz') as bundle:
            for member in bundle:
                name = member.name
                parts = PurePosixPath(name).parts
                if (name.startswith('/') or '\\' in name or ':' in name
                        or any(part in ('.', '..') for part in name.split('/'))
                        or not parts or parts[0] != mode or len(parts) > 2):
                    raise ValueError(f'Unsafe archive member: {name!r}')
                if name in seen:
                    raise ValueError(f'Duplicate archive member: {name!r}')
                seen.add(name)
                if member.isdir() and parts == (mode,):
                    continue
                if not member.isfile() or len(parts) != 2:
                    raise ValueError(f'Archive member must be a regular file: {name!r}')
                filename = basename(parts[1])
                if (not filename.endswith('.wav') and filename != 'manifest.json'
                        and filename not in asset.get('extra_files', {})):
                    raise ValueError(f'Unexpected archive member: {name!r}')
                expanded += member.size
                if expanded > asset['uncompressed_audio_bytes'] + 5 * 1024 * 1024:
                    raise ValueError('Expanded archive exceeds the expected dataset size.')
                source = bundle.extractfile(member)
                if source is None:
                    raise ValueError(f'Cannot read archive member: {name!r}')
                with source, (mode_dir / filename).open('xb') as target:
                    shutil.copyfileobj(source, target, CHUNK_SIZE)
        verify_directory(mode_dir, asset)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f'Dataset already exists: {destination}')
        mode_dir.rename(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('baseline', 'headturn', 'both'), default='headturn')
    parser.add_argument('--output-dir', type=Path, default=Path('work/audio'))
    parser.add_argument('--catalog', type=Path, default=ROOT / 'data/evaluation_audio.json')
    parser.add_argument('--archive-dir', type=Path,
                        help='Use already downloaded release archives from this directory.')
    parser.add_argument('--verify-only', action='store_true',
                        help='Check existing extracted files without downloading anything.')
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text(encoding='utf-8'))
    modes = ('baseline', 'headturn') if args.mode == 'both' else (args.mode,)
    try:
        for mode in modes:
            matches = [asset for asset in catalog['assets'] if asset['mode'] == mode]
            if len(matches) != 1:
                raise ValueError(f'Expected one release asset for {mode}.')
            asset = matches[0]
            if args.verify_only:
                destination = args.output_dir / mode
                verify_directory(destination, asset)
            elif (args.output_dir / mode).exists() or (args.output_dir / mode).is_symlink():
                # Permit headturn first, then --mode both, without replacing data.
                destination = args.output_dir / mode
                verify_directory(destination, asset)
            else:
                archive = (args.archive_dir / basename(asset['name']) if args.archive_dir else
                           download_asset(asset, args.output_dir / '.downloads'))
                destination = install_archive(archive, args.output_dir, asset)
            print(f"Verified {mode}: {asset['scene_count']} scenes, {asset['wav_count']} WAVs; "
                  f"manifest: {destination / 'manifest.json'}")
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
