"""Frozen BAT inference for the original baseline and fixed head-turn heuristic.

Audio manifests come from render_audio.py. Original result CSVs are never
overwritten. No training, learned listening policy, or answer correction occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from analyze_results import parse_yes_no, parse_side, decision

ROOT = Path(__file__).resolve().parents[1]
BAT_SHA256 = '4575b865fd9852d0268df424145cab8254d974db5bba1106f3ef3c9def343eb1'
ENCODER_SHA256 = 'b19bd06bb8961e2e6b9a716f198a0ec13d24ef23d8350ebb148772f2ba59645b'
QUESTION_A = 'Where is the audio clip coming from?'
QUESTION_B = ('Is the sound between 30 and 60 degrees to your right, measured from '
              'straight ahead, including both endpoints? Answer yes or no.')
BASELINE_COLUMNS = ('sound_type', 'clip_id', 'actual_angle_deg', 'answer_a_raw',
                    'answer_b_raw', 'b_ground_truth', 'b_correct')
HEADTURN_COLUMNS = ('sound_type', 'clip_id', 'actual_angle_deg', 'relative_angle_30_deg',
                    'relative_angle_70_deg', 'answer_30_raw', 'answer_70_raw', 'side_30',
                    'side_70', 'prediction', 'ground_truth', 'correct')


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def scene_key(row):
    return row['sound_type'], row['clip_id'], int(row['actual_angle_deg'])


def load_manifest(path, mode):
    import soundfile as sf
    records = json.loads(path.read_text(encoding='utf-8'))
    angles = tuple(range(0, 181, 20)) if mode == 'baseline' else (20, 40, 60, 80)
    expected_count = 40 * len(angles)
    if len(records) != expected_count or len({scene_key(r) for r in records}) != expected_count:
        raise ValueError(f'Expected {expected_count} unique scenes.')
    if Counter(int(r['actual_angle_deg']) for r in records) != Counter({a: 40 for a in angles}):
        raise ValueError('Expected the same 40 clips at every angle.')
    with (ROOT / 'data/clips.csv').open(encoding='utf-8', newline='') as f:
        frozen_clips = {(r['sound_type'], r['clip_id']) for r in csv.DictReader(f)}
    if {(r['sound_type'], r['clip_id']) for r in records} != frozen_clips:
        raise ValueError('Manifest clips differ from the frozen 40-clip selection.')
    groups = defaultdict(lambda: defaultdict(set))
    for row in records:
        groups[row['sound_type']][row['clip_id']].add(int(row['actual_angle_deg']))
        headings = (0,) if mode == 'baseline' else (30, 70)
        for heading in headings:
            field = 'audio_path' if mode == 'baseline' else f'audio_path_{heading}'
            audio_path = Path(row[field])
            if not audio_path.is_absolute():
                audio_path = path.parent / audio_path
            row[field] = audio_path.resolve()
            info = sf.info(audio_path)
            if (info.samplerate, info.channels, info.frames) != (32000, 2, 320000):
                raise ValueError(f'Expected 32kHz, stereo, ten seconds: {audio_path}')
            hash_field = 'audio_sha256' if mode == 'baseline' else f'audio_sha256_{heading}'
            if hash_field in row and digest(audio_path) != row[hash_field]:
                raise ValueError(f'Audio hash differs from the rendered manifest: {audio_path}')
            if mode == 'headturn' and int(row[f'relative_angle_{heading}_deg']) != int(row['actual_angle_deg']) - heading:
                raise ValueError('Listener headings must be absolute, not cumulative.')
    if (len(groups) != 20 or any(len(clips) != 2 for clips in groups.values())
            or len({clip for clips in groups.values() for clip in clips}) != 40
            or any(set(observed) != set(angles) for clips in groups.values() for observed in clips.values())):
        raise ValueError('Expected the original 20 sound types and 40 distinct clips.')
    return records


def make_row(scene, mode, first, second):
    angle = int(scene['actual_angle_deg'])
    row = {'sound_type': scene['sound_type'], 'clip_id': scene['clip_id'], 'actual_angle_deg': angle}
    inside = angle in (40, 60)
    if mode == 'baseline':
        predicted = parse_yes_no(second)
        row.update(answer_a_raw=first, answer_b_raw=second,
                   b_ground_truth='Yes' if inside else 'No',
                   b_correct='Uninterpretable' if predicted is None else 'Correct' if predicted == inside else 'Incorrect')
    else:
        side30, side70 = parse_side(first), parse_side(second)
        predicted = decision(side30, side70)
        truth = 'Inside' if inside else 'Outside'
        row.update(relative_angle_30_deg=angle - 30, relative_angle_70_deg=angle - 70,
                   answer_30_raw=first, answer_70_raw=second, side_30=side30, side_70=side70,
                   prediction=predicted, ground_truth=truth,
                   correct='Correct' if predicted == truth else 'Incorrect')
    return row


def run(args, records):
    sys.dont_write_bytecode = True
    for name, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4',
                        'TRITON_CACHE_DIR': str(ROOT / 'work/cache/triton')}.items():
        os.environ.setdefault(name, value)
    sys.path.insert(0, str(args.code_root / 'src'))
    sys.path.insert(0, str(args.code_root / 'examples/seld_spatialsoundqa'))
    import numpy as np
    import soundfile as sf
    import torch
    from omegaconf import OmegaConf
    from seld_config import TrainConfig, ModelConfig
    from model.slam_model_seld import model_factory
    from dataset.spatial_audio_dataset import format_prompt

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for BAT inference.')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False
    tc = OmegaConf.structured(TrainConfig(use_peft=True, freeze_encoder=True, freeze_llm=True))
    mc = OmegaConf.structured(ModelConfig(
        llm_name='llama-2-7b', llm_path=str(args.llm), llm_dtype='float16',
        encoder_name='SpatialAST', encoder_ckpt=str(args.encoder)))
    model, tokenizer = model_factory(tc, mc, ckpt_path=str(args.checkpoint))
    report = model.bat_checkpoint_report
    if report['sha256'] != BAT_SHA256 or not report['compatible']:
        raise ValueError('The checkpoint differs from the original compatible BAT checkpoint.')
    model.cuda().eval()
    model.requires_grad_(False)
    generation = {'max_new_tokens': 96, 'do_sample': False, 'num_beams': 1,
                  'temperature': 1.0, 'top_p': 1.0,
                  'repetition_penalty': 1.0, 'length_penalty': 1.0}
    print(json.dumps({'checkpoint_sha256': report['sha256'], 'generation': generation,
                      'batch_size': args.batch_size, 'seed': 42, 'training': False}), flush=True)

    def audio_batch(batch, field):
        waves = []
        for scene in batch:
            wave, rate = sf.read(scene[field], dtype='float32', always_2d=True)
            if rate != 32000 or wave.shape != (320000, 2) or not np.isfinite(wave).all():
                raise ValueError('Invalid prepared binaural audio.')
            waves.append(wave.T)
        return torch.tensor(np.stack(waves), dtype=torch.float32, device='cuda')

    def ask(audio, question):
        tokens = [-1] * 64 + tokenizer.encode(format_prompt(question))
        # The upstream forward mutates -1 IDs. Every query starts fresh.
        ids = torch.tensor(tokens, dtype=torch.long, device='cuda')[None].repeat(audio.shape[0], 1)
        output = model.generate(input_ids=ids, attention_mask=ids.ge(-1), modality_mask=ids.eq(-1),
                                audio=audio, **generation)
        replies = tokenizer.batch_decode(output, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)
        if len(replies) != audio.shape[0]:
            raise RuntimeError('Generated answer count differs from batch size.')
        return replies

    columns = BASELINE_COLUMNS if args.mode == 'baseline' else HEADTURN_COLUMNS
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='') as stream, torch.inference_mode():
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            if args.mode == 'baseline':
                audio = audio_batch(batch, 'audio_path')
                first, second = ask(audio, QUESTION_A), ask(audio, QUESTION_B)
            else:
                first = ask(audio_batch(batch, 'audio_path_30'), QUESTION_A)
                second = ask(audio_batch(batch, 'audio_path_70'), QUESTION_A)
            for scene, one, two in zip(batch, first, second):
                writer.writerow(make_row(scene, args.mode, one, two))
            stream.flush()
            os.fsync(stream.fileno())
            print(json.dumps({'completed_scenes': min(start + args.batch_size, len(records)),
                              'total_scenes': len(records)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('baseline', 'headturn'), required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--code-root', type=Path, help='Patched, pinned SLAM-LLM checkout')
    parser.add_argument('--checkpoint', type=Path, help='Original BAT model.pt')
    parser.add_argument('--encoder', type=Path, help='Original SpatialAST finetuned.pth')
    parser.add_argument('--llm', type=Path, help='Local Llama-2-7b-hf snapshot directory')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    args.batch_size = 1 if args.mode == 'baseline' else 4
    args.manifest = args.manifest.expanduser().resolve()
    if args.output is None:
        args.output = ROOT / 'work/results' / f'bat_{args.mode}_results.csv'
    args.output = args.output.expanduser().resolve()
    reference_dir = (ROOT / 'results').resolve()
    if args.output == reference_dir or reference_dir in args.output.parents:
        parser.error('results/ contains preserved reference data; use work/results/ for a new run.')
    if args.output.exists():
        parser.error('Output exists; choose a new path instead of overwriting saved raw answers.')
    records = load_manifest(args.manifest, args.mode)
    print(json.dumps({'mode': args.mode, 'validated_scenes': len(records),
                      'planned_independent_audio_queries': 2 * len(records)}), flush=True)
    if args.validate_only:
        return
    for name in ('code_root', 'checkpoint', 'encoder', 'llm'):
        value = getattr(args, name)
        if value is None:
            parser.error(f'--{name.replace("_", "-")} is required for inference.')
        setattr(args, name, value.expanduser().resolve())
    if digest(args.checkpoint) != BAT_SHA256:
        raise ValueError('BAT checkpoint SHA256 does not match the original experiment.')
    if digest(args.encoder) != ENCODER_SHA256:
        raise ValueError('SpatialAST checkpoint SHA256 does not match the original experiment.')
    run(args, records)


if __name__ == '__main__':
    main()
