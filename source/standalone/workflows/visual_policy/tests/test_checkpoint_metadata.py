import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import check_checkpoint, save_metadata


class CheckpointMetadataTest(unittest.TestCase):
    def test_wrong_action_meaning_is_rejected_even_with_same_action_count(self):
        args = SimpleNamespace(control='joint', camera='original', task='Isaac-Lift-Needle-PSM-v0')
        with tempfile.TemporaryDirectory() as d:
            checkpoint = Path(d)/'model_0.pt'
            save_metadata(d, args, 42)
            check_checkpoint(checkpoint, args, teacher=True)
            args.control = 'ik'
            with self.assertRaisesRegex(ValueError, 'joint commands'):
                check_checkpoint(checkpoint, args, teacher=True)

    def test_changed_camera_is_rejected_for_student(self):
        args = SimpleNamespace(control='ik', camera='original', task='Isaac-Lift-Needle-PSM-Distill-v0')
        with tempfile.TemporaryDirectory() as d:
            save_metadata(d, args, 42)
            args.camera = 'close'
            with self.assertRaisesRegex(ValueError, 'camera'):
                check_checkpoint(Path(d)/'model_0.pt', args)


if __name__ == '__main__':
    unittest.main()
