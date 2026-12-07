"""Geometry and signal-preservation tests; no BAT model or datasets required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import render_audio as renderer


def fake_sofa():
    # Stored receiver order is intentionally RIGHT then LEFT, opposite the
    # required output. Different delays and gains reveal swapped-ear mistakes.
    angles = np.array([0, 20, 340, 180], dtype=float)
    irs = np.zeros((4, 2, 8))
    irs[0, :, 1] = 1
    irs[3, :, 1] = 1
    irs[1, 0, 3], irs[1, 1, 1] = .5, 1  # SOFA +20 = left
    irs[2, 0, 1], irs[2, 1, 3] = 1, .5  # SOFA -20 = right
    return SimpleNamespace(
        GLOBAL_SOFAConventions='SimpleFreeFieldHRIR',
        SourcePosition_Type='spherical', SourcePosition_Units='degree, degree, metre',
        ReceiverPosition_Type='cartesian', ReceiverPosition_Units='metre',
        ListenerView=[[1, 0, 0]], ListenerUp=[[0, 0, 1]], ListenerPosition=[[0, 0, 0]],
        Data_Delay=[[0, 0]], ReceiverPosition=[[0, -.09, 0], [0, .09, 0]],
        SourcePosition=np.column_stack((angles, np.zeros(4), np.full(4, 1.7))),
        Data_SamplingRate=[32000], Data_IR=irs)


class RenderAudioTests(unittest.TestCase):
    def test_exact_right_positive_and_output_ear_order(self):
        filters = renderer.exact_filters_from_sofa(fake_sofa(), [-20, 0, 20, 180])
        np.testing.assert_array_equal(np.argmax(filters[20], axis=1), [3, 1])
        np.testing.assert_array_equal(np.argmax(filters[-20], axis=1), [1, 3])
        self.assertGreater(np.sum(filters[20][1] ** 2), np.sum(filters[20][0] ** 2))

    def test_missing_and_duplicate_angles_never_round(self):
        with self.assertRaisesRegex(ValueError, 'No unique exact HRIR.*19.9.*available'):
            renderer.exact_filters_from_sofa(fake_sofa(), [19.9])
        sofa = fake_sofa()
        sofa.SourcePosition = np.concatenate((sofa.SourcePosition, sofa.SourcePosition[2:3]))
        sofa.Data_IR = np.concatenate((sofa.Data_IR, sofa.Data_IR[2:3]))
        with self.assertRaisesRegex(ValueError, 'No unique exact HRIR'):
            renderer.exact_filters_from_sofa(sofa, [20])

    def test_wrong_distance_and_swapped_ears_rejected(self):
        sofa = fake_sofa()
        sofa.SourcePosition[:, 2] = 1.6
        with self.assertRaisesRegex(ValueError, 'No unique exact HRIR'):
            renderer.exact_filters_from_sofa(sofa, [20])
        sofa = fake_sofa()
        sofa.Data_IR[2] = sofa.Data_IR[2, ::-1]
        with self.assertRaisesRegex(ValueError, 'channel-sign'):
            renderer.exact_filters_from_sofa(sofa, [20])

    def test_first_channel_and_source_level_are_preserved(self):
        wave = np.column_stack((np.full(120, .25), np.full(120, .9)))
        mono = renderer.prepare_mono(wave, 32000)
        np.testing.assert_array_equal(mono[:120], wave[:, 0])
        np.testing.assert_array_equal(mono[120:], 0)
        self.assertEqual(mono.shape, (320000,))

    def test_float_convolution_preserves_gain_above_one(self):
        mono = np.zeros(320000)
        mono[0] = 2
        filters = np.array([[1., .5], [.5, .25]])
        audio = renderer.render(mono, filters)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.shape, (320000, 2))
        np.testing.assert_allclose(audio[:2], [[2, 1], [1, .5]], atol=1e-6)
        self.assertGreater(float(audio.max()), 1.)


if __name__ == '__main__':
    unittest.main()
