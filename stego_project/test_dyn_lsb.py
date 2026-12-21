import os
import sys
import unittest

import cv2
import numpy as np
import skimage.data as sd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dyn_lsb as D  # noqa: E402

PW = "Sana@2026"
MSG = "رسالة اختبار للطريقة الديناميكية 123"
IMAGES = ["astronaut", "coffee", "chelsea"]


def load(name):
    im = getattr(sd, name)()
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, -1)
    return cv2.cvtColor(im[..., :3].copy(), cv2.COLOR_RGB2BGR)

def shift(a, k):
    return np.clip(a.astype(np.int16) + k, 0, 255).astype(np.uint8)

def contrast(a, g):
    f = a.astype(np.float32)
    mu = f.mean()
    return np.clip(np.round((f - mu) * g + mu), 0, 255).astype(np.uint8)


class DynLsbTests(unittest.TestCase):
    def test_roundtrip_each_image(self):
        for name in IMAGES:
            with self.subTest(image=name):
                out = D.embed_image(load(name), MSG, PW)
                self.assertEqual(D.extract_image(out, PW), MSG)

    def test_changes_are_at_most_one_level(self):
        img = load("astronaut")
        out = D.embed_image(img, MSG, PW)
        self.assertLessEqual(np.abs(out.astype(int) - img.astype(int)).max(), 1)

    def test_brightness_shifts_recovered(self):
        for name in IMAGES:
            out = D.embed_image(load(name), MSG, PW)
            for k in (1, -1, 5, -5, 20, -20, 30):
                with self.subTest(image=name, shift=k):
                    got, found = D.extract_image_robust(shift(out, k), PW)
                    self.assertEqual(got, MSG)
                    # الإزاحة الزوجية المتبقية تُقرأ مباشرة (لا تغيّر LSB)، فالفرق بين k والمعكوسة زوجي
                    self.assertEqual((k - found) % 2, 0)

    def test_contrast_changes_recovered_directly(self):
        for name in IMAGES:
            out = D.embed_image(load(name), MSG, PW)
            for g in (1.1, 0.9):
                with self.subTest(image=name, gain=g):
                    self.assertEqual(D.extract_image(contrast(out, g), PW), MSG)

    def test_wrong_password_and_original_rejected(self):
        out = D.embed_image(load("coffee"), MSG, PW)
        with self.assertRaises(ValueError):
            D.extract_image(out, "wrong")
        with self.assertRaises(ValueError):
            D.extract_image_robust(out, "wrong")
        with self.assertRaises(ValueError):
            D.extract_image_robust(load("moon"), PW)

    def test_capacity_exact_fit_and_overflow(self):
        img = load("astronaut")
        cap = D.capacity_bytes(img, PW)
        D.embed_image(img, "a" * cap, PW)
        with self.assertRaises(ValueError):
            D.embed_image(img, "a" * (cap + 1), PW)


if __name__ == "__main__":
    unittest.main(verbosity=2)
