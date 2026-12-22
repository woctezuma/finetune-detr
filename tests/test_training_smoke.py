import os
import tempfile
import unittest
from pathlib import Path

from finetune_detr.cli import main
from tests.helpers import smoke_config, write_coco_dataset, write_json


@unittest.skipUnless(
    os.environ.get("DETR_RUN_TRAINING_SMOKE") == "1",
    "set DETR_RUN_TRAINING_SMOKE=1 after installing training dependencies and bootstrapping DETR",
)
class TrainingSmokeTest(unittest.TestCase):
    def test_one_step_checkpoint_save_and_evaluation_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = write_coco_dataset(root / "coco")
            source = Path(os.environ.get("DETR_TEST_SOURCE", ".cache/detr")).resolve()
            self.assertTrue((source / "main.py").is_file(), f"Missing pinned DETR source: {source}")
            output = root / "output"
            config_path = write_json(
                root / "smoke.json",
                smoke_config(dataset, source, output),
            )
            self.assertEqual(main(["train", "--config", str(config_path)]), 0)
            checkpoint = output / "checkpoint.pth"
            self.assertTrue(checkpoint.is_file())
            log = (output / "log.txt").read_text(encoding="utf-8")
            self.assertIn("train_loss", log)
            self.assertIn("test_coco_eval_bbox", log)
            import torch

            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(saved["epoch"], 0)
            self.assertIn("model", saved)
            self.assertEqual(
                main([
                    "evaluate",
                    "--config",
                    str(config_path),
                    "--checkpoint",
                    str(checkpoint),
                ]),
                0,
            )
            self.assertTrue((output / "eval.pth").is_file())
            self.assertTrue((output / "eval" / "latest.pth").is_file())


if __name__ == "__main__":
    unittest.main()
