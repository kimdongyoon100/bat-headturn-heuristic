"""Behavioral checks for raw-response scoring and the frozen experiment."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import analyze_results as analysis


class ParserTests(unittest.TestCase):
    def test_side_ignores_other_axes_but_rejects_ambiguous_side(self):
        self.assertEqual(analysis.parse_side('right, front, not above; distance is unclear'), 'right')
        self.assertEqual(analysis.parse_side('left, behind, below; 2m'), 'left')
        for raw in ('front; 2m', 'left or right', 'not left', 'perhaps right', ''):
            with self.subTest(raw=raw):
                self.assertEqual(analysis.parse_side(raw), 'Undetermined')

    def test_yes_no_requires_an_explicit_unambiguous_answer(self):
        self.assertIs(analysis.parse_yes_no('Yes'), True)
        self.assertIs(analysis.parse_yes_no('Answer: no.'), False)
        for raw in ('right, front', 'yes or no', 'I do not know', ''):
            with self.subTest(raw=raw):
                self.assertIsNone(analysis.parse_yes_no(raw))

    def test_heuristic_uses_only_two_observed_sides(self):
        self.assertEqual(analysis.decision('right', 'left'), 'Inside')
        for sides in (('left', 'left'), ('left', 'right'), ('right', 'right')):
            self.assertEqual(analysis.decision(*sides), 'Outside')
        self.assertEqual(analysis.decision('right', 'Undetermined'), 'Undetermined')


class ArchivedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline_path = ROOT / 'results/bat_angle_results.csv'
        cls.headturn_path = ROOT / 'results/bat_headturn_results.csv'
        cls.baseline = analysis.load_csv(cls.baseline_path, analysis.BASELINE_COLUMNS)
        cls.headturn = analysis.load_csv(cls.headturn_path, analysis.HEADTURN_COLUMNS)

    def test_frozen_results_and_balanced_accuracy(self):
        summary = analysis.analyze(self.baseline, self.headturn)
        analysis.verify_reference(self.baseline_path, self.headturn_path, summary)
        self.assertEqual(summary['baseline_160']['inside']['correct'], 24)
        self.assertEqual(summary['baseline_160']['outside']['correct'], 56)
        self.assertEqual(summary['headturn_160']['inside']['correct'], 64)
        self.assertEqual(summary['headturn_160']['outside']['correct'], 74)
        self.assertAlmostEqual(summary['headturn_160']['balanced_accuracy'], .8625)
        self.assertEqual(summary['headturn_160']['correct'], 138)
        self.assertEqual(summary['actual_side_accuracy']['left']['correct'], 133)
        self.assertEqual(summary['actual_side_accuracy']['right']['correct'], 144)
        self.assertEqual(summary['undetermined_side_responses'], 0)

    def test_duplicate_scene_is_rejected(self):
        changed = copy.deepcopy(self.headturn)
        changed[-1] = dict(changed[0])
        with self.assertRaisesRegex(ValueError, 'duplicate scene'):
            analysis.analyze(self.baseline, changed)

    def test_corrupted_stored_scores_are_detected_and_never_used(self):
        changed = copy.deepcopy(self.headturn)
        for row in changed:
            row.update(prediction='Inside', correct='Incorrect', ground_truth='Inside')
        with self.assertRaisesRegex(ValueError, 'derived fields'):
            analysis.analyze(self.baseline, changed)
        recomputed = analysis.analyze(self.baseline, changed, verify_stored=False)
        self.assertEqual(recomputed['headturn_160']['correct'], 138)

    def test_relative_angles_are_validated(self):
        changed = copy.deepcopy(self.headturn)
        changed[0]['relative_angle_70_deg'] = '50'
        with self.assertRaisesRegex(ValueError, 'derived fields'):
            analysis.analyze(self.baseline, changed)

    def test_missing_side_is_in_denominator_and_wrong(self):
        changed = copy.deepcopy(self.headturn)
        # This original 20-degree row is correct. Removing its side must reduce
        # correct counts while preserving the 80 outside-scene denominator.
        changed[0]['answer_30_raw'] = 'front, below; 2m'
        summary = analysis.analyze(self.baseline, changed, verify_stored=False)
        self.assertEqual(summary['headturn_160']['outside']['n'], 80)
        self.assertEqual(summary['headturn_160']['outside']['correct'], 73)
        self.assertEqual(summary['headturn_160']['undetermined'], 1)

    def test_scene_join_uses_identity_not_row_position(self):
        summary = analysis.analyze(self.baseline, list(reversed(self.headturn)))
        self.assertEqual(summary['headturn_160']['correct'], 138)


if __name__ == '__main__':
    unittest.main()
