"""Image rows must not leak PDF-clip text into surface features."""
from __future__ import annotations

import unittest

from csatgate.input_surface import is_image_item, surface_text_for_item


class InputSurfaceTests(unittest.TestCase):
    def test_text_row_keeps_text(self):
        row = {"type": "text", "text": "다음 중 ① ② ③ ④ ⑤"}
        self.assertFalse(is_image_item(row))
        self.assertIn("①", surface_text_for_item(row))

    def test_image_row_strips_pdf_clip(self):
        row = {
            "type": "image",
            "text": "다음 글을 읽고 ① 가 ② 나 ③ 다 ④ 라 ⑤ 마",
            "image_path": "data/x.jpg",
        }
        self.assertTrue(is_image_item(row))
        self.assertEqual(surface_text_for_item(row), "")
        self.assertIn("①", surface_text_for_item(row, strip_image_pdf_text=False))

    def test_factchat_vision_standin_stripped(self):
        row = {
            "type": "image",
            "standin_kind": "factchat_vision",
            "text": "OCR leftover ① ② ③ ④ ⑤",
        }
        self.assertEqual(surface_text_for_item(row), "")


if __name__ == "__main__":
    unittest.main()
