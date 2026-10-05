import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_results


class PlotResultsTest(unittest.TestCase):
    def test_plot_uses_episode_values_not_cached_summary(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'evaluation.json'
            output = Path(directory) / 'plot.png'
            data = dict(model_type='distill', control='joint', camera='close', seed=1042,
                        episodes=2, episode_returns=[2, 6], episode_lift_steps=[0, 25],
                        episode_longest_lift_streak=[0, 20], lift_success_pct=99)
            source.write_text(json.dumps(data))
            with patch.object(sys, 'argv', ['plot_results.py', str(source), '--output', str(output)]), patch.object(plt, 'close'):
                plot_results.main()
                heights = [axis.patches[0].get_height() for axis in plt.gcf().axes]
                self.assertEqual(heights, [50, 50, 4])
            plt.close('all')
            self.assertGreater(output.stat().st_size, 0)
            provenance = json.loads(output.with_suffix('.png.sources.json').read_text())
            self.assertEqual(provenance[0]['evaluation'], data)

    def test_historical_constants_are_rejected(self):
        source = Path(__file__).resolve().parents[1] / 'paper/legacy/results.json'
        with patch.object(sys, 'argv', ['plot_results.py', str(source), '--output', '/tmp/unused.png']):
            with self.assertRaises(SystemExit) as error:
                plot_results.main()
        self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
