import json
from pathlib import Path
import sys
import tempfile
import unittest

import imageio.v2 as imageio
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_episodes import save_episode


class EpisodeRecordingTest(unittest.TestCase):
    def test_outcome_quota_lossless_pixels_and_video(self):
        frames = [np.full((32, 32, 3), value, dtype=np.uint8) for value in (20, 70, 150)]
        counts = {'sustained_lift': 0, 'brief_lift': 0, 'no_lift': 0}
        with tempfile.TemporaryDirectory() as root:
            for episode, lifted in enumerate((0, 0, 1, 1, 20, 20)):
                save_episode(root, episode, frames, frames, [0.1, 0.05, 0.07],
                    {'lift_steps': lifted, 'longest_lift_streak': lifted}, counts, 1, 20)
            self.assertEqual(counts, {'sustained_lift': 1, 'brief_lift': 1, 'no_lift': 1})
            self.assertEqual(len(list(Path(root).iterdir())), 3)
            folder = Path(root) / 'brief_lift_episode0002'
            metadata = json.loads((folder / 'metrics.json').read_text())
            self.assertFalse(metadata['sustained_20_steps'])
            sustained = json.loads((Path(root) / 'sustained_lift_episode0004' / 'metrics.json').read_text())
            self.assertTrue(sustained['sustained_20_steps'])
            self.assertEqual(metadata['min_target_distance_m'], 0.05)
            for step, expected in enumerate(frames):
                np.testing.assert_array_equal(np.asarray(Image.open(folder / f'policy_{step:04d}.png')), expected)
            with imageio.get_reader(str(folder / 'scene.mp4')) as reader:
                self.assertEqual(reader.count_frames(), 3)


if __name__ == '__main__':
    unittest.main()
