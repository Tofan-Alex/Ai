import unittest

from cellab_ui.editor import resized_grid
from cellab_ui.controller import MAX_SIDE


class MatrixEditorTests(unittest.TestCase):
    def test_resize_preserves_intersection_fills_empty_and_copies_rows(self):
        original = [["EMPTY", "TREE"], ["FIRE", "EMPTY"]]
        result = resized_grid(original, 3, 4, "EMPTY")
        self.assertEqual(result, [
            ["EMPTY", "TREE", "EMPTY", "EMPTY"],
            ["FIRE", "EMPTY", "EMPTY", "EMPTY"],
            ["EMPTY"] * 4,
        ])
        result[0][0] = "TREE"
        self.assertEqual(original[0][0], "EMPTY")
        self.assertEqual(resized_grid(original, 1, 1, "EMPTY"), [["EMPTY"]])

    def test_resize_rejects_invalid_dimensions(self):
        for height, width in ((0, 5), (MAX_SIDE + 1, 5), (5, MAX_SIDE + 1), (True, 5)):
            with self.assertRaises(ValueError):
                resized_grid([["DEAD"]], height, width, "DEAD")
