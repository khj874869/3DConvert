import unittest

from upload_safety import safe_image_name


class UploadSafetyTest(unittest.TestCase):
    def test_path_components_are_removed(self):
        self.assertEqual(safe_image_name("../../secret.png"), "secret")

    def test_unsafe_characters_are_replaced(self):
        result = safe_image_name("내 사진 (final).png")
        self.assertIn("final", result)
        self.assertNotIn(" ", result)
        self.assertNotIn("/", result)

    def test_empty_name_uses_fallback(self):
        self.assertEqual(safe_image_name("..."), "upload")


if __name__ == "__main__":
    unittest.main()
