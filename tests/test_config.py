import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from finetune_detr.config import ConfigError, DETRConfig, load_config, validate_config
from finetune_detr.detr import build_arguments
from tests.helpers import write_json


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.raw = {
            "coco_path": "data",
            "output_dir": "output",
            "detr_source": "source",
            "num_classes": 1,
        }

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_paths_are_relative_to_config_and_defaults_are_applied(self):
        path = write_json(self.root / "configs" / "detr.json", self.raw)
        config = load_config(path, DETRConfig)
        self.assertEqual(config.coco_path, (self.root / "configs" / "data").resolve())
        self.assertEqual(config.output_dir, (self.root / "configs" / "output").resolve())
        self.assertEqual(config.epochs, 10)
        self.assertEqual(config.hidden_dim, 256)

    def test_unknown_key_is_rejected(self):
        path = write_json(self.root / "detr.json", {**self.raw, "epoch": 1})
        with self.assertRaisesRegex(ConfigError, "Unknown config keys: epoch"):
            load_config(path, DETRConfig)

    def test_missing_required_key_is_rejected(self):
        del self.raw["num_classes"]
        path = write_json(self.root / "detr.json", self.raw)
        with self.assertRaisesRegex(ConfigError, "num_classes"):
            load_config(path, DETRConfig)

    def test_boolean_is_not_accepted_as_an_integer(self):
        path = write_json(self.root / "detr.json", {**self.raw, "epochs": True})
        with self.assertRaisesRegex(ConfigError, "epochs must be an integer"):
            load_config(path, DETRConfig)

    def test_attention_dimensions_must_match(self):
        path = write_json(
            self.root / "detr.json",
            {**self.raw, "hidden_dim": 30, "nheads": 4},
        )
        with self.assertRaisesRegex(ConfigError, "divisible"):
            load_config(path, DETRConfig)

    def test_resize_values_must_be_set_together(self):
        path = write_json(self.root / "detr.json", {**self.raw, "resize_min": 32})
        with self.assertRaisesRegex(ConfigError, "set together"):
            load_config(path, DETRConfig)

    def test_arguments_include_model_and_evaluation_settings(self):
        path = write_json(self.root / "detr.json", self.raw)
        config = load_config(path, DETRConfig)
        config = replace(
            config,
            aux_loss=False,
            resume=str(self.root / "checkpoint.pth"),
            backbone="resnet18",
            hidden_dim=32,
            nheads=4,
        )
        arguments = build_arguments(validate_config(config), eval_only=True)
        self.assertIn("--no_aux_loss", arguments)
        self.assertIn("--eval", arguments)
        self.assertEqual(arguments[arguments.index("--backbone") + 1], "resnet18")
        self.assertEqual(arguments[arguments.index("--hidden_dim") + 1], "32")
        self.assertEqual(arguments[arguments.index("--resume") + 1], str(self.root / "checkpoint.pth"))


if __name__ == "__main__":
    unittest.main()
