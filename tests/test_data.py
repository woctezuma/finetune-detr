import json
import tempfile
import unittest
from pathlib import Path

from finetune_detr.data import convert_via_dataset, validate_coco_dataset
from tests.helpers import write_coco_dataset, write_via_dataset


class DataTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_coco_dataset_validation_reports_counts(self):
        dataset = write_coco_dataset(self.root / "coco")
        report = validate_coco_dataset(dataset, num_classes=1)
        self.assertEqual(report["train"], {"images": 2, "annotations": 2})
        self.assertEqual(report["val"], {"images": 1, "annotations": 1})
        self.assertEqual(report["max_category_id"], 0)
        self.assertEqual(report["categories"], [{"id": 0, "name": "balloon"}])

    def test_category_id_must_fit_num_classes(self):
        dataset = write_coco_dataset(self.root / "coco", first_class_index=1)
        with self.assertRaisesRegex(ValueError, "requires num_classes"):
            validate_coco_dataset(dataset, num_classes=1)
        self.assertEqual(validate_coco_dataset(dataset, num_classes=2)["max_category_id"], 1)

    def test_missing_image_is_rejected(self):
        dataset = write_coco_dataset(self.root / "coco")
        (dataset / "train2017" / "train_0.png").unlink()
        with self.assertRaisesRegex(ValueError, "Missing image"):
            validate_coco_dataset(dataset)

    def test_via_conversion_is_deterministic_and_valid(self):
        source = write_via_dataset(self.root / "via")
        first = convert_via_dataset(source, self.root / "first", ["balloon"])
        second = convert_via_dataset(source, self.root / "second", ["balloon"])
        self.assertEqual(first, second)
        first_annotation = self.root / "first" / "annotations" / "custom_train.json"
        second_annotation = self.root / "second" / "annotations" / "custom_train.json"
        self.assertEqual(first_annotation.read_bytes(), second_annotation.read_bytes())
        data = json.loads(first_annotation.read_text(encoding="utf-8"))
        self.assertEqual(data["annotations"][0]["bbox"], [8, 8, 16, 16])
        self.assertEqual(data["annotations"][0]["area"], 256)
        self.assertEqual(data["categories"][0]["id"], 0)

    def test_via_conversion_supports_one_based_categories(self):
        source = write_via_dataset(self.root / "via")
        output = self.root / "coco"
        report = convert_via_dataset(
            source,
            output,
            ["balloon"],
            first_class_index=1,
        )
        self.assertEqual(report["max_category_id"], 1)
        validate_coco_dataset(output, num_classes=2)

    def test_super_categories_must_match_categories(self):
        source = write_via_dataset(self.root / "via")
        with self.assertRaisesRegex(ValueError, "same length"):
            convert_via_dataset(
                source,
                self.root / "coco",
                ["balloon"],
                ["one", "two"],
            )


if __name__ == "__main__":
    unittest.main()
