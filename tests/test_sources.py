import subprocess
import tempfile
import unittest
from pathlib import Path

from finetune_detr.sources import SOURCE_PINS, SourcePin, ensure_source, source_revision


class SourceTest(unittest.TestCase):
    def test_all_remote_sources_use_full_commit_hashes(self):
        for name, pin in SOURCE_PINS.items():
            with self.subTest(name=name):
                self.assertRegex(pin.revision, r"^[0-9a-f]{40}$")
                self.assertTrue(pin.url.startswith("https://"))

    def test_local_checkout_is_pinned_and_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            origin = root / "origin"
            origin.mkdir()
            subprocess.run(["git", "init", "--quiet", str(origin)], check=True)
            subprocess.run(["git", "-C", str(origin), "config", "user.email", "tests@example.com"], check=True)
            subprocess.run(["git", "-C", str(origin), "config", "user.name", "Tests"], check=True)
            (origin / "value.txt").write_text("pinned\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(origin), "add", "value.txt"], check=True)
            subprocess.run(["git", "-C", str(origin), "commit", "--quiet", "-m", "Initial"], check=True)
            revision = source_revision(origin)
            pins = {"sample": SourcePin(str(origin), revision)}
            checkout = ensure_source("sample", root / "workspace", pins)
            self.assertEqual(source_revision(checkout), revision)
            self.assertEqual((checkout / "value.txt").read_text(encoding="utf-8"), "pinned\n")
            self.assertEqual(ensure_source("sample", root / "workspace", pins), checkout)
            (origin / "value.txt").write_text("changed\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(origin), "commit", "--quiet", "-am", "Change"], check=True)
            changed = source_revision(origin)
            with self.assertRaisesRegex(RuntimeError, "expected"):
                ensure_source("sample", root / "workspace", {"sample": SourcePin(str(origin), changed)})


if __name__ == "__main__":
    unittest.main()
