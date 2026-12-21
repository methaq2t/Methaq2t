import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust_block as R  # noqa: E402

IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "images", "peppers.png")
MSG = "موعدنا غداً"


def read():
    return cv2.imdecode(np.fromfile(IMG, np.uint8), cv2.IMREAD_COLOR)


class Robust(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cover = read()
        cls.stego, cls.info = R.embed_verified(cls.cover, MSG, "key-1", strength=3)

    def test_plain(self):
        self.assertEqual(R.extract(self.stego, "key-1"), MSG)

    def test_resize(self):
        for f in (0.5, 0.75, 1.5, 2.0):
            interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
            self.assertEqual(R.extract(cv2.resize(self.stego, None, fx=f, fy=f, interpolation=interp), "key-1"), MSG)

    def test_brightness_contrast_gray(self):
        b = np.clip(self.stego.astype(int) + 30, 0, 255).astype(np.uint8)
        self.assertEqual(R.extract(b, "key-1"), MSG)
        f = self.stego.astype(float)
        c = np.clip(np.round((f - f.mean()) * 0.7 + f.mean()), 0, 255).astype(np.uint8)
        self.assertEqual(R.extract(c, "key-1"), MSG)
        g = cv2.cvtColor(cv2.cvtColor(self.stego, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        self.assertEqual(R.extract(g, "key-1"), MSG)

    def test_wrong_key_and_clean(self):
        with self.assertRaises(ValueError):
            R.extract(self.stego, "other")
        with self.assertRaises(ValueError):
            R.extract(self.cover, "key-1")

    def test_too_long(self):
        with self.assertRaises(R.MessageTooLarge):
            R.embed_verified(self.cover, "x" * 400, "k", strength=3)


if __name__ == "__main__":
    unittest.main()
