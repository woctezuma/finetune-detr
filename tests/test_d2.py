import tempfile
import unittest
from pathlib import Path

from finetune_detr.config import Detectron2Config
from finetune_detr.d2 import _ensure_pillow_compatibility, _validate_dataset
from tests.helpers import write_coco_dataset


class Detectron2Test(unittest.TestCase):
    def test_pillow_legacy_constants_are_aliases(self):
        from PIL import Image

        _ensure_pillow_compatibility()
        self.assertEqual(Image.ANTIALIAS, Image.LANCZOS)
        self.assertEqual(Image.CUBIC, Image.BICUBIC)
        self.assertEqual(Image.LINEAR, Image.BILINEAR)

    def test_dataset_categories_must_be_contiguous_and_one_based(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Detectron2Config(
                coco_path=write_coco_dataset(root / "one", first_class_index=1),
                output_dir=root / "output",
                detr_source=root / "source",
                weights=root / "weights.pth",
                num_classes=1,
            )
            self.assertEqual(_validate_dataset(config)["max_category_id"], 1)
            zero_based = Detectron2Config(
                coco_path=write_coco_dataset(root / "zero"),
                output_dir=root / "output",
                detr_source=root / "source",
                weights=root / "weights.pth",
                num_classes=1,
            )
            with self.assertRaisesRegex(ValueError, "one-based"):
                _validate_dataset(zero_based)


if __name__ == "__main__":
    unittest.main()
