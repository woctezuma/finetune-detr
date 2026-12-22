import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from finetune_detr.cli import main
from tests.helpers import smoke_config, write_coco_dataset, write_json


class CliTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.dataset = write_coco_dataset(self.root / "coco")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_validate_data_command(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = main([
                "validate-data",
                "--coco-path",
                str(self.dataset),
                "--num-classes",
                "1",
            ])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue())["train"]["images"], 2)

    def test_train_and_evaluate_dry_run(self):
        config = write_json(
            self.root / "smoke.json",
            smoke_config(self.dataset, self.root / "source", self.root / "output"),
        )
        train_output = io.StringIO()
        with redirect_stdout(train_output):
            main(["train", "--config", str(config), "--dry-run"])
        train_command = json.loads(train_output.getvalue())["command"]
        self.assertIn("--no_aux_loss", train_command)
        self.assertNotIn("--eval", train_command)
        evaluate_output = io.StringIO()
        with redirect_stdout(evaluate_output):
            main([
                "evaluate",
                "--config",
                str(config),
                "--checkpoint",
                str(self.root / "checkpoint.pth"),
                "--dry-run",
            ])
        evaluate_command = json.loads(evaluate_output.getvalue())["command"]
        self.assertIn("--eval", evaluate_command)
        self.assertEqual(
            evaluate_command[evaluate_command.index("--resume") + 1],
            str(self.root / "checkpoint.pth"),
        )

    def test_invalid_dataset_returns_a_cli_error(self):
        with self.assertRaises(SystemExit) as raised:
            main([
                "validate-data",
                "--coco-path",
                str(self.root / "missing"),
            ])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
