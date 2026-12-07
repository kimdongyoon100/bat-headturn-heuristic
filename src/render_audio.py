"""Render the frozen single-emitter AudioSet/FABIAN experiment.

All paths are supplied by the caller or relative to this repository. Manifest
audio paths are relative to the manifest directory. Exact measured HRIRs are
required: missing angles are errors, never rounded or interpolated.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 32000
FRAMES = 10 * SAMPLE_RATE
BASELINE_ANGLES = tuple(range(0, 181, 20))
HEADTURN_ANGLES = (20, 40, 60, 80)
HEADINGS = (30, 70)
SOFA_SHA256 = '5f265789490af25a7cca6c64a8e6c3c7ae35f7bd94b3a97cbe3df72b6128d888'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_clips(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, strict=True))
    required = {'sound_type', 'clip_id', 'source_folder', 'source_sha256'}
    if len(rows) != 40 or any(not required <= row.keys() for row in rows):
        raise ValueError('The frozen clip list must contain 40 complete rows.')
    counts = Counter(row['sound_type'] for row in rows)
    if len(counts) != 20 or set(counts.values()) != {2}:
        raise ValueError('Expected 20 sound types and two clips per type.')
    if len({row['clip_id'] for row in rows}) != 40 or len({row['source_sha256'] for row in rows}) != 40:
        raise ValueError('The 40 source clip IDs and source hashes must be unique.')
    for row in rows:
        folder = Path(row['source_folder'])
        if folder.is_absolute() or '..' in folder.parts:
            raise ValueError('Source folders must be relative to AudioSet root.')
        if Path(row['clip_id']).name != row['clip_id'] or not row['clip_id']:
            raise ValueError('Invalid source clip identifier.')
        digest = row['source_sha256']
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Each frozen clip needs a lowercase SHA256 digest.')
    return rows


def prepare_mono(wave, sample_rate):
    """Use the original first-channel, resample, trim/pad preprocessing."""
    wave = np.asarray(wave, dtype=np.float64)
    if wave.ndim != 2 or wave.shape[1] < 1 or sample_rate <= 0:
        raise ValueError('Expected a nonempty-channel waveform and positive sample rate.')
    mono = wave[:, 0]
    divisor = math.gcd(int(sample_rate), SAMPLE_RATE)
    if sample_rate != SAMPLE_RATE:
        mono = resample_poly(mono, SAMPLE_RATE // divisor, int(sample_rate) // divisor)
    mono = np.pad(mono[:FRAMES], (0, max(0, FRAMES - len(mono))))
    if not np.isfinite(mono).all() or np.sqrt(np.mean(mono ** 2)) < 1e-5:
        raise ValueError('The frozen source is non-finite or effectively silent.')
    return mono


def load_sources(audioset_root, clips):
    root = Path(audioset_root).resolve()
    metadata_rows = json.loads((root / 'metadata/eval.json').read_text(encoding='utf-8'))
    metadata = {row['id']: row for row in metadata_rows}
    if len(metadata) != len(metadata_rows):
        raise ValueError('AudioSet evaluation metadata contains duplicate IDs.')
    sources = {}
    for clip in clips:
        identifier = clip['clip_id']
        if identifier not in metadata:
            raise ValueError(f'Frozen clip is missing from evaluation metadata: {identifier}')
        if metadata[identifier]['folder'] != clip['source_folder']:
            raise ValueError(f'Frozen metadata folder changed: {identifier}')
        path = (root / clip['source_folder'] / f'{identifier}.wav').resolve()
        if root not in path.parents:
            raise ValueError('Source path leaves the AudioSet root.')
        if sha256(path) != clip['source_sha256']:
            raise ValueError(f'Original source bytes differ: {identifier}')
        wave, rate = sf.read(path, dtype='float64', always_2d=True)
        sources[identifier] = prepare_mono(wave, rate)
    return sources


def exact_filters_from_sofa(sofa, relative_angles):
    """Extract measured filters; positive requested azimuth means RIGHT."""
    if sofa.GLOBAL_SOFAConventions != 'SimpleFreeFieldHRIR':
        raise ValueError('Expected SimpleFreeFieldHRIR, not a reverberant SOFA file.')
    if (sofa.SourcePosition_Type, sofa.SourcePosition_Units) != ('spherical', 'degree, degree, metre'):
        raise ValueError('Unexpected source coordinates or units.')
    if (sofa.ReceiverPosition_Type, sofa.ReceiverPosition_Units) != ('cartesian', 'metre'):
        raise ValueError('Unexpected receiver coordinates or units.')
    if (not np.allclose(sofa.ListenerView, [[1, 0, 0]])
            or not np.allclose(sofa.ListenerUp, [[0, 0, 1]])
            or not np.allclose(sofa.ListenerPosition, 0)
            or not np.allclose(sofa.Data_Delay, 0)):
        raise ValueError('Expected origin listener, +X front, +Z up and zero extra delay.')
    receivers = np.asarray(sofa.ReceiverPosition).reshape(2, 3)
    order = np.argsort(-receivers[:, 1])
    if not receivers[order[0], 1] > 0 > receivers[order[1], 1]:
        raise ValueError('Could not identify separate left/right ears from receiver coordinates.')
    positions = np.asarray(sofa.SourcePosition)
    irs = np.asarray(sofa.Data_IR)
    source_rate = int(np.asarray(sofa.Data_SamplingRate).reshape(-1)[0])
    if source_rate <= 0:
        raise ValueError('Invalid HRIR sampling rate.')
    divisor = math.gcd(source_rate, SAMPLE_RATE)
    eligible = np.isclose(positions[:, 1], 0, atol=1e-9, rtol=0) & np.isclose(positions[:, 2], 1.7, atol=1e-9, rtol=0)
    available = sorted({round(float(((-p[0] + 180) % 360) - 180), 9) for p in positions[eligible]})
    filters = {}
    for angle in sorted(set(relative_angles)):
        indices = np.flatnonzero(eligible & np.isclose(positions[:, 0] % 360, (-angle) % 360, atol=1e-9, rtol=0))
        if len(indices) != 1:
            raise ValueError(f'No unique exact HRIR for right-positive {angle} degrees; available angles: {available}')
        filt = irs[int(indices[0]), order, :]
        filt = resample_poly(filt, SAMPLE_RATE // divisor, source_rate // divisor, axis=-1)
        if not np.isfinite(filt).all():
            raise ValueError('Non-finite measured HRIR.')
        # ITD and energy must agree with the geometric ear assignment. Exactly
        # front/back have no near-side ear and are excluded from this check.
        signed = (float(angle) + 180) % 360 - 180
        if signed not in (0, -180):
            near, far = (1, 0) if signed > 0 else (0, 1)
            peaks, energy = np.argmax(np.abs(filt), axis=1), np.sum(filt ** 2, axis=1)
            if not (peaks[near] < peaks[far] and energy[near] > energy[far]):
                raise ValueError(f'ITD/energy channel-sign check failed at {angle} degrees.')
        filters[angle] = filt
    return filters


def load_filters(sofa_path, relative_angles):
    if sha256(sofa_path) != SOFA_SHA256:
        raise ValueError('SOFA SHA256 differs from the measured HRIR used in this experiment.')
    import sofar
    return exact_filters_from_sofa(sofar.read_sofa(str(sofa_path)), relative_angles)


def render(mono, filt):
    rendered = np.stack([fftconvolve(mono, ear)[:FRAMES] for ear in filt], axis=1).astype(np.float32)
    if rendered.shape != (FRAMES, 2) or not np.isfinite(rendered).all():
        raise ValueError('Invalid rendered binaural waveform.')
    return rendered


def write_audio(path, mono, filt):
    # Float WAV preserves original gain and HRIR-driven level differences.
    # There is no peak normalization, clipping or angle-specific gain.
    wavfile.write(path, SAMPLE_RATE, render(mono, filt))
    return sha256(path)


def planned_files(clips, output_dir, modes):
    paths = []
    if 'baseline' in modes:
        target = output_dir / 'baseline'
        paths.append(target / 'manifest.json')
        paths.extend(target / f'{c["clip_id"]}_right_{a:03d}.wav' for c in clips for a in BASELINE_ANGLES)
    if 'headturn' in modes:
        target = output_dir / 'headturn'
        paths.append(target / 'manifest.json')
        paths.extend(target / f'{c["clip_id"]}_world_{a:03d}_head_{h:03d}.wav'
                     for c in clips for a in HEADTURN_ANGLES for h in HEADINGS)
    return paths


def render_all(clips, sources, filters, output_dir, modes):
    for mode in modes:
        target = output_dir / mode
        target.mkdir(parents=True, exist_ok=True)
        manifest = []
        for clip in clips:
            identifier, mono = clip['clip_id'], sources[clip['clip_id']]
            angles = BASELINE_ANGLES if mode == 'baseline' else HEADTURN_ANGLES
            for angle in angles:
                row = {'sound_type': clip['sound_type'], 'clip_id': identifier, 'actual_angle_deg': angle}
                for heading in ((0,) if mode == 'baseline' else HEADINGS):
                    name = (f'{identifier}_right_{angle:03d}.wav' if mode == 'baseline'
                            else f'{identifier}_world_{angle:03d}_head_{heading:03d}.wav')
                    digest = write_audio(target / name, mono, filters[angle - heading])
                    if mode == 'baseline':
                        row.update(audio_path=name, audio_sha256=digest)
                    else:
                        row[f'audio_path_{heading}'] = name
                        row[f'audio_sha256_{heading}'] = digest
                        row[f'relative_angle_{heading}_deg'] = angle - heading
                manifest.append(row)
        destination = target / 'manifest.json'
        destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'mode': mode, 'scenes': len(manifest), 'manifest': str(destination),
                          'audio_paths_relative_to': 'manifest directory'}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audioset-root', type=Path, required=True)
    parser.add_argument('--sofa', type=Path, required=True)
    parser.add_argument('--clips', type=Path, default=ROOT / 'data/clips.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'work/audio')
    parser.add_argument('--mode', choices=('baseline', 'headturn', 'both'), default='both')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    clips = load_clips(args.clips)
    modes = ('baseline', 'headturn') if args.mode == 'both' else (args.mode,)
    angles = set(BASELINE_ANGLES) if 'baseline' in modes else set()
    if 'headturn' in modes:
        angles.update(a - h for a in HEADTURN_ANGLES for h in HEADINGS)
    filters = load_filters(args.sofa, angles)
    sources = load_sources(args.audioset_root, clips)
    print(json.dumps({'clips': len(clips), 'sound_types': 20,
                      'exact_relative_right_angles_deg': sorted(filters),
                      'sofa_sha256': SOFA_SHA256, 'sample_rate': SAMPLE_RATE,
                      'duration_seconds': 10, 'distance_m': 1.7, 'elevation_deg': 0,
                      'environment': 'anechoic', 'channel_order': ['left', 'right'],
                      'source_gain': 'unchanged'}), flush=True)
    if args.validate_only:
        return
    existing = [p for p in planned_files(clips, args.output_dir, modes) if p.exists()]
    if existing:
        raise FileExistsError(f'Refusing to overwrite existing rendered files; use a new output directory: {existing[0]}')
    render_all(clips, sources, filters, args.output_dir, modes)


if __name__ == '__main__':
    main()
