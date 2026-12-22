import json
import re
import tomllib
import unittest
from pathlib import Path

from finetune_detr.config import DETRConfig, Detectron2Config, load_config

ROOT = Path(__file__).resolve().parents[1]


class ProjectTest(unittest.TestCase):
    def test_python_dependencies_are_exactly_pinned(self):
        with (ROOT / "pyproject.toml").open("rb") as handle:
            project = tomllib.load(handle)
        requirements = list(project["build-system"]["requires"])
        requirements += project["project"]["dependencies"]
        for group in project["project"]["optional-dependencies"].values():
            requirements += group
        for requirement in requirements:
            with self.subTest(requirement=requirement):
                self.assertIn("==", requirement)

    def test_example_configs_load(self):
        detr = load_config(ROOT / "configs" / "detr_balloon.json", DETRConfig)
        detectron2 = load_config(
            ROOT / "configs" / "detectron2_balloon.json",
            Detectron2Config,
        )
        self.assertEqual(detr.num_classes, 1)
        self.assertEqual(detectron2.num_classes, 1)
        self.assertEqual(detr.coco_path, ROOT / "data" / "custom")
        self.assertEqual(detectron2.detr_source, ROOT / ".cache" / "detr-upstream")

    def test_notebooks_are_clean_thin_and_syntax_checked(self):
        for name in ("finetune_detr.ipynb", "finetune_detectron2.ipynb"):
            with self.subTest(notebook=name):
                notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                self.assertLessEqual(len(notebook["cells"]), 20)
                for cell in notebook["cells"]:
                    if cell["cell_type"] != "code":
                        continue
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])
                    text = "".join(cell["source"])
                    self.assertNotIn("/content/data", text)
                    self.assertNotIn("distutils.core", text)
                    self.assertNotIn("git checkout finetune", text)
                    self.assertNotIn("git checkout fixes", text)
                    python_source = "\n".join(
                        (
                            line[:len(line) - len(line.lstrip())] + "pass"
                            if line.lstrip().startswith(("!", "%"))
                            else line
                        )
                        for line in text.splitlines()
                    )
                    compile(python_source, f"{name}:cell", "exec")

    def test_github_actions_are_pinned_to_full_commit_hashes(self):
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        revisions = re.findall(r"uses:\s*[^@\s]+@([^\s]+)", workflow)
        self.assertEqual(len(revisions), 2)
        for revision in revisions:
            self.assertRegex(revision, r"^[0-9a-f]{40}$")

    def test_readme_has_correct_dataset_path_and_no_old_typo(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("annotations/annotations", readme)
        self.assertNotIn("the the", readme)
        self.assertIn("custom_train.json", readme)
        self.assertIn("DETR_RUN_TRAINING_SMOKE=1", readme)


if __name__ == "__main__":
    unittest.main()
