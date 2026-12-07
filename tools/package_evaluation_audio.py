"""Package existing evaluation WAVs without rendering audio or running BAT.

This maintainer tool reads the original manifests, keeps the audio bytes intact,
and writes portable manifests and deterministic release archives. The public
download helper is the usual entry point for dataset users.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
RELEASE_TAG = 'evaluation-audio-v1'
REPOSITORY = 'kimdongyoon100/bat-headturn-heuristic'


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def prepare_manifest(path, mode, frozen_clips):
    records = json.loads(path.read_text(encoding='utf-8'))
    angles = tuple(range(0, 181, 20)) if mode == 'baseline' else (20, 40, 60, 80)
    expected = {(kind, clip, angle) for kind, clip in frozen_clips for angle in angles}
    observed = [(r['sound_type'], r['clip_id'], int(r['actual_angle_deg'])) for r in records]
    if len(records) != len(expected) or set(observed) != expected:
        raise ValueError(f'{mode}: manifest differs from the frozen scene selection.')
    files = {}
    portable = []
    fields = ('audio_path',) if mode == 'baseline' else ('audio_path_30', 'audio_path_70')
    for record in records:
        row = dict(record)
        for field in fields:
            source = Path(row[field]).expanduser()
            if not source.is_absolute():
                source = path.parent / source
            source = source.resolve(strict=True)
            name = source.name
            if not source.is_file() or source.suffix.lower() != '.wav':
                raise ValueError(f'Expected a WAV file: {source}')
            if name in files:
                raise ValueError(f'Repeated WAV filename in {mode}: {name}')
            files[name] = source
            row[field] = name
            hash_field = field.replace('audio_path', 'audio_sha256')
            checksum = digest(source)
            if hash_field in row and row[hash_field] != checksum:
                raise ValueError(f'Original manifest hash differs: {source}')
            row[hash_field] = checksum
        if mode == 'headturn':
            for heading in (30, 70):
                if int(row[f'relative_angle_{heading}_deg']) != int(row['actual_angle_deg']) - heading:
                    raise ValueError('Headings must be relative to the original forward direction.')
        portable.append(row)
    return portable, files


def add_bytes(archive, name, value):
    info = tarfile.TarInfo(name)
    info.size = len(value)
    info.mtime = 0
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(value))


def create_archive(path, mode, records, files, notice):
    # Stable member order, timestamps, permissions, UID/GID and gzip header.
    # The exact WAV file bytes (including headers) are copied unchanged.
    temporary = path.with_name(path.name + '.partial')
    try:
        with temporary.open('wb') as output:
            with gzip.GzipFile(filename='', mode='wb', fileobj=output, mtime=0, compresslevel=1) as compressed:
                with tarfile.open(fileobj=compressed, mode='w', format=tarfile.USTAR_FORMAT) as archive:
                    add_bytes(archive, f'{mode}/manifest.json', json_bytes(records))
                    if notice is not None:
                        add_bytes(archive, f'{mode}/DATA_LICENSE.md', notice)
                    for name, source in sorted(files.items()):
                        info = tarfile.TarInfo(f'{mode}/{name}')
                        info.size = source.stat().st_size
                        info.mtime = 0
                        info.mode = 0o644
                        with source.open('rb') as stream:
                            archive.addfile(info, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_archive(path, mode, records, files, notice):
    expected = {f'{mode}/{name}': digest(source) for name, source in files.items()}
    expected[f'{mode}/manifest.json'] = hashlib.sha256(json_bytes(records)).hexdigest()
    if notice is not None:
        expected[f'{mode}/DATA_LICENSE.md'] = hashlib.sha256(notice).hexdigest()
    seen = set()
    with tarfile.open(path, mode='r:gz') as archive:
        for member in archive:
            if not member.isfile() or member.name not in expected or member.name in seen:
                raise ValueError(f'Unexpected archive member: {member.name}')
            stream = archive.extractfile(member)
            checksum = hashlib.sha256()
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                checksum.update(block)
            if checksum.hexdigest() != expected[member.name]:
                raise ValueError(f'Archive bytes differ: {member.name}')
            seen.add(member.name)
    if seen != set(expected):
        raise ValueError(f'Missing archive members: {set(expected) - seen}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-manifest', type=Path, required=True)
    parser.add_argument('--headturn-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'work/release')
    parser.add_argument('--metadata-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--notice-file', type=Path, default=ROOT / 'docs/DATA_LICENSE.md',
                        help='Attribution and license notice included in both archives')
    args = parser.parse_args()
    with (ROOT / 'data/clips.csv').open(encoding='utf-8', newline='') as stream:
        clips = {(r['sound_type'], r['clip_id']) for r in csv.DictReader(stream)}
    if len(clips) != 40 or len({kind for kind, _ in clips}) != 20 or any(
            count != 2 for count in Counter(kind for kind, _ in clips).values()):
        raise ValueError('Expected 20 sound types and two clips per type.')
    notice = args.notice_file.read_bytes() if args.notice_file else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    catalog = {'schema_version': 1, 'release_tag': RELEASE_TAG, 'repo': REPOSITORY, 'assets': []}
    for mode in ('baseline', 'headturn'):
        source_manifest = getattr(args, f'{mode}_manifest').expanduser().resolve(strict=True)
        records, files = prepare_manifest(source_manifest, mode, clips)
        name = f'bat-evaluation-{mode}-v1.tar.gz'
        archive_path = args.output_dir / name
        create_archive(archive_path, mode, records, files, notice)
        verify_archive(archive_path, mode, records, files, notice)
        (args.metadata_dir / f'{mode}_manifest.json').write_bytes(json_bytes(records))
        asset = {'name': name, 'mode': mode, 'sha256': digest(archive_path),
                 'size_bytes': archive_path.stat().st_size,
                 'scene_count': len(records), 'wav_count': len(files),
                 'uncompressed_audio_bytes': sum(p.stat().st_size for p in files.values()),
                 'manifest_sha256': hashlib.sha256(json_bytes(records)).hexdigest(),
                 'extra_files': ({'DATA_LICENSE.md': hashlib.sha256(notice).hexdigest()} if notice is not None else {}),
                 'url': f'https://github.com/{REPOSITORY}/releases/download/{RELEASE_TAG}/{name}'}
        catalog['assets'].append(asset)
        print(json.dumps(asset), flush=True)
    (args.metadata_dir / 'evaluation_audio.json').write_bytes(json_bytes(catalog))


if __name__ == '__main__':
    main()
