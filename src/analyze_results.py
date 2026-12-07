"""Recompute the published BAT baseline/head-turn results from raw CSV replies.

This module uses only the Python standard library. It never loads a model,
renders audio, or uses stored predictions as inputs to the decision rule.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
BASELINE_ANGLES = tuple(range(0, 181, 20))
HEADTURN_ANGLES = (20, 40, 60, 80)
HEADINGS = (30, 70)
BASELINE_COLUMNS = (
    'sound_type', 'clip_id', 'actual_angle_deg', 'answer_a_raw',
    'answer_b_raw', 'b_ground_truth', 'b_correct',
)
HEADTURN_COLUMNS = (
    'sound_type', 'clip_id', 'actual_angle_deg',
    'relative_angle_30_deg', 'relative_angle_70_deg',
    'answer_30_raw', 'answer_70_raw', 'side_30', 'side_70',
    'prediction', 'ground_truth', 'correct',
)
REFERENCE_SHA256 = {
    'baseline': '6a81971b0b0958301ee5685feada3dd3da0fb85837c7c40db51585c5fe77cd56',
    'headturn': 'cf6607a615bd8fd11e1bf31646e444c949f763d65bfd78e83b733946a36040bf',
}


def parse_yes_no(text):
    """Accept explicit initial yes/no; do not infer a response from direction."""
    match = re.match(
        r"^[\s\"'`*_]*(?:(?:the\s+)?answer\s*(?:is|:)\s*)?"
        r"[\s\"'`*_]*(yes|no)\b", text.strip(), re.IGNORECASE,
    )
    if not match:
        return None
    words = {word.lower() for word in re.findall(r'\b(?:yes|no)\b', text, re.IGNORECASE)}
    if len(words) != 1:
        return None
    return match.group(1).lower() == 'yes'


def parse_side(text):
    """Read only explicit left/right, ignoring distance and other spatial axes.

    Missing, conflicting, negated, or uncertain side claims are Undetermined.
    Uncertainty in a separate height/distance clause does not invalidate a side.
    This is the exact rule used for the archived head-turn experiment.
    """
    text = text.strip().lower()
    sides = set(re.findall(r'\b(?:left|right)\b', text))
    if len(sides) != 1:
        return 'Undetermined'
    for clause in re.split(r'[;,\n.!?]+', text):
        if (re.search(r'\b(?:left|right)\b', clause)
                and re.search(r"\b(?:not|no|never|neither|either|or|uncertain|unsure|unknown|unclear|cannot|can't|don't|doesn't|maybe|perhaps)\b", clause)):
            return 'Undetermined'
    return next(iter(sides))


def decision(side_30, side_70):
    """The hand-written heuristic. Ground-truth angles are deliberately absent."""
    if side_30 not in ('left', 'right') or side_70 not in ('left', 'right'):
        return 'Undetermined'
    return 'Inside' if (side_30, side_70) == ('right', 'left') else 'Outside'


def scene_key(row):
    return row['sound_type'], row['clip_id'], int(row['actual_angle_deg'])


def load_csv(path, columns):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(columns):
            raise ValueError(f'Unexpected CSV columns: {Path(path).name}')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'Incomplete CSV row: {Path(path).name}')
    return rows


def _validate_population(rows, angles, label):
    expected_size = 40 * len(angles)
    if len(rows) != expected_size:
        raise ValueError(f'{label}: expected {expected_size} scenes, found {len(rows)}')
    keys = [scene_key(row) for row in rows]
    if len(set(keys)) != expected_size:
        raise ValueError(f'{label}: duplicate scene identity')
    if Counter(angle for _, _, angle in keys) != Counter({angle: 40 for angle in angles}):
        raise ValueError(f'{label}: expected 40 scenes at each required angle')
    groups = defaultdict(lambda: defaultdict(set))
    for sound_type, clip_id, angle in keys:
        if not sound_type.strip() or not clip_id.strip():
            raise ValueError(f'{label}: empty sound type or clip ID')
        groups[sound_type][clip_id].add(angle)
    if len(groups) != 20 or any(len(clips) != 2 for clips in groups.values()):
        raise ValueError(f'{label}: expected 20 sound types and two clips per type')
    if len({clip for clips in groups.values() for clip in clips}) != 40:
        raise ValueError(f'{label}: clip IDs must be distinct across sound types')
    if any(observed != set(angles) for clips in groups.values() for observed in clips.values()):
        raise ValueError(f'{label}: every clip must appear at every required angle')


def _truth(angle):
    return 30 <= angle <= 60


def _score(records):
    """records contain only computed truth/prediction/angle values."""
    result = {}
    for label, truth in (('inside', True), ('outside', False)):
        selected = [record for record in records if record['truth'] is truth]
        correct = sum(record['prediction'] is truth for record in selected)
        result[label] = {'correct': correct, 'n': len(selected),
                         'accuracy': correct / len(selected) if selected else None}
    rates = [result[label]['accuracy'] for label in ('inside', 'outside')]
    result['balanced_accuracy'] = sum(rates) / 2 if None not in rates else None
    result['correct'] = sum(record['prediction'] is record['truth'] for record in records)
    result['n'] = len(records)
    result['accuracy'] = result['correct'] / result['n'] if result['n'] else None
    result['undetermined'] = sum(record['prediction'] is None for record in records)
    return result


def analyze(baseline_rows, headturn_rows, verify_stored=True):
    """Join identical scenes and independently re-score both archived methods.

    Stored derived fields are checked for corruption by default. Even when that
    check is disabled, the reported predictions always come from the raw text.
    Missing/ambiguous responses remain in accuracy denominators as incorrect.
    """
    _validate_population(baseline_rows, BASELINE_ANGLES, 'baseline')
    _validate_population(headturn_rows, HEADTURN_ANGLES, 'headturn')
    baseline_selected = [r for r in baseline_rows if int(r['actual_angle_deg']) in HEADTURN_ANGLES]
    if {scene_key(r) for r in baseline_selected} != {scene_key(r) for r in headturn_rows}:
        raise ValueError('Baseline/headturn scene identities do not match')

    baseline_records = []
    for row in baseline_rows:
        angle = int(row['actual_angle_deg'])
        truth = _truth(angle)
        prediction = parse_yes_no(row['answer_b_raw'])
        if verify_stored:
            expected_correct = ('Uninterpretable' if prediction is None
                                else 'Correct' if prediction is truth else 'Incorrect')
            if (row['b_ground_truth'] != ('Yes' if truth else 'No')
                    or row['b_correct'] != expected_correct):
                raise ValueError(f'Baseline derived fields disagree with raw answer: {scene_key(row)}')
        baseline_records.append({'angle': angle, 'truth': truth, 'prediction': prediction})

    headturn_records = []
    side_records = []
    side_pairs = Counter()
    for row in headturn_rows:
        angle = int(row['actual_angle_deg'])
        side_30, side_70 = parse_side(row['answer_30_raw']), parse_side(row['answer_70_raw'])
        label = decision(side_30, side_70)
        prediction = None if label == 'Undetermined' else label == 'Inside'
        truth = _truth(angle)
        if verify_stored:
            expected = {
                'relative_angle_30_deg': str(angle - 30),
                'relative_angle_70_deg': str(angle - 70),
                'side_30': side_30, 'side_70': side_70, 'prediction': label,
                'ground_truth': 'Inside' if truth else 'Outside',
                'correct': 'Correct' if prediction is truth else 'Incorrect',
            }
            if any(str(row[k]) != value for k, value in expected.items()):
                raise ValueError(f'Headturn derived fields disagree with raw answers: {scene_key(row)}')
        headturn_records.append({'angle': angle, 'truth': truth, 'prediction': prediction})
        side_pairs[f'{side_30}/{side_70}'] += 1
        for heading, observed in ((30, side_30), (70, side_70)):
            relative = angle - heading
            side_records.append({'heading': heading, 'actual': 'right' if relative > 0 else 'left',
                                 'observed': observed})

    per_angle = []
    for angle in BASELINE_ANGLES:
        group = [r for r in baseline_records if r['angle'] == angle]
        yes = sum(r['prediction'] is True for r in group)
        per_angle.append({'angle_deg': angle, 'n': len(group), 'yes': yes,
                          'yes_rate': yes / len(group),
                          'correct': sum(r['prediction'] is r['truth'] for r in group),
                          'undetermined': sum(r['prediction'] is None for r in group)})

    side_accuracy = {}
    for actual in ('left', 'right'):
        group = [r for r in side_records if r['actual'] == actual]
        correct = sum(r['observed'] == actual for r in group)
        side_accuracy[actual] = {'correct': correct, 'n': len(group), 'accuracy': correct / len(group)}

    return {
        'comparison_scene_count': len(headturn_records),
        'sound_types': 20, 'distinct_clips': 40,
        'baseline_400': _score(baseline_records), 'baseline_400_by_angle': per_angle,
        'baseline_160': _score([r for r in baseline_records if r['angle'] in HEADTURN_ANGLES]),
        'headturn_160': _score(headturn_records),
        'headturn_by_angle': [
            {'angle_deg': angle, **_score([r for r in headturn_records if r['angle'] == angle])}
            for angle in HEADTURN_ANGLES
        ],
        'actual_side_accuracy': side_accuracy,
        'side_pair_counts': dict(sorted(side_pairs.items())),
        'undetermined_side_responses': sum(r['observed'] == 'Undetermined' for r in side_records),
        'headturn_audio_queries': len(side_records),
    }


def verify_reference(baseline_path, headturn_path, summary):
    for label, path in (('baseline', baseline_path), ('headturn', headturn_path)):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != REFERENCE_SHA256[label]:
            raise ValueError(f'{label}: file differs from the frozen reference CSV')
    expected = {'baseline_160': (24, 56), 'headturn_160': (64, 74)}
    for method, counts in expected.items():
        actual = (summary[method]['inside']['correct'], summary[method]['outside']['correct'])
        if actual != counts:
            raise ValueError(f'{method}: reference counts differ: {actual}')


def _percent(value):
    return 'n/a' if value is None else f'{100 * value:.2f}%'


def print_summary(summary):
    print('동일한 160장면 비교 (판정 불가도 오답으로 포함)')
    print('방식 | 범위 안 정답률 | 범위 밖 정답률 | 균형 정확도')
    for label, field in (('정면 청취 + 직접 질문 B', 'baseline_160'), ('30°·70° 청취 + 좌우 휴리스틱', 'headturn_160')):
        result = summary[field]
        print(f"{label} | {_percent(result['inside']['accuracy'])} | "
              f"{_percent(result['outside']['accuracy'])} | {_percent(result['balanced_accuracy'])}")
    print('\n회전 방식 각도별 결과')
    print('실제 각도 | 정답 / 장면 수 | 정답률 | 판정 불가')
    for row in summary['headturn_by_angle']:
        print(f"{row['angle_deg']}° | {row['correct']}/{row['n']} | {_percent(row['accuracy'])} | {row['undetermined']}")
    sides = summary['actual_side_accuracy']
    print('\n회전 후 실제 좌우 정답률: '
          f"left {sides['left']['correct']}/{sides['left']['n']} ({_percent(sides['left']['accuracy'])}), "
          f"right {sides['right']['correct']}/{sides['right']['n']} ({_percent(sides['right']['accuracy'])})")
    print(f"좌우 판정 불가 응답: {summary['undetermined_side_responses']}/{summary['headturn_audio_queries']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'results/bat_angle_results.csv')
    parser.add_argument('--headturn', type=Path, default=ROOT / 'results/bat_headturn_results.csv')
    parser.add_argument('--json', action='store_true', help='Print complete machine-readable results.')
    parser.add_argument('--check-reference', action='store_true', help='Verify original CSV hashes and the published counts.')
    args = parser.parse_args()
    summary = analyze(load_csv(args.baseline, BASELINE_COLUMNS), load_csv(args.headturn, HEADTURN_COLUMNS))
    if args.check_reference:
        verify_reference(args.baseline, args.headturn, summary)
        summary['reference_verified'] = True
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print_summary(summary)
        if args.check_reference:
            print('\n원본 CSV SHA256 및 기준 결과 검증: 통과')


if __name__ == '__main__':
    main()
