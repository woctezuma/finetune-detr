import unittest

from finetune_detr.checkpoint import remove_class_head


class CheckpointTest(unittest.TestCase):
    def test_class_head_is_removed_without_mutating_input(self):
        checkpoint = {
            "model": {
                "class_embed.weight": [1],
                "class_embed.bias": [2],
                "backbone.weight": [3],
            },
            "epoch": 4,
        }
        result = remove_class_head(checkpoint)
        self.assertEqual(result["model"], {"backbone.weight": [3]})
        self.assertEqual(result["epoch"], 4)
        self.assertIn("class_embed.weight", checkpoint["model"])

    def test_missing_class_head_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing class-head keys"):
            remove_class_head({"model": {}})


if __name__ == "__main__":
    unittest.main()
