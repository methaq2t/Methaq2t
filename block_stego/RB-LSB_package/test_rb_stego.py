import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_stego as RB  # noqa: E402

AR = "رسالة سرية مخفية داخل الصورة باستخدام طريقة الكتل. " * 40
EN = "A secret message hidden inside the image with a block-based method. " * 40


def cover(h=128, w=160, c=3, seed=1):
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, c), np.uint8)
    base[:, : w // 2] = 120                                  # smooth half
    base[:, w // 2:] = rng.integers(0, 256, (h, w - w // 2, c))  # textured half
    return base if c == 3 else base[..., 0]


class RoundTrip(unittest.TestCase):
    def test_all_modes_and_blocks(self):
        img = cover()
        for mode in RB.MODES:
            for b in (4, 8, 16):
                st, info = RB.embed(img, AR[:300], "k1", b=b, mode=mode)
                blocks = (b,) if mode in RB.MODES[:3] else (8,)
                self.assertEqual(RB.extract(st, "k1", blocks=blocks, mode=mode), AR[:300])

    def test_depth_selection(self):
        img = cover()
        for n, k in ((100, 1), (3000, 1), (10000, 2), (25000, 4)):
            msg = ("x" * n)
            st, info = RB.embed(img, msg, "k", k=None)
            self.assertEqual(info["k"], RB.choose_depth(img, n))
            self.assertEqual(RB.extract(st, "k"), msg)

    def test_changes_only_k_lsbs(self):
        img = cover()
        st, info = RB.embed(img, EN, "key")
        k = info["k"]
        self.assertTrue(np.all((st >> k) == (img >> k)))
        self.assertTrue(np.array_equal(RB.block_complexity(st, 8, k), RB.block_complexity(img, 8, k)))

    def test_short_message_uses_textured_blocks(self):
        img = cover()
        st, _ = RB.embed(img, "hello", "key")
        changed = np.argwhere((st != img).any(-1))
        self.assertTrue(len(changed) > 0)
        self.assertTrue(np.all(changed[:, 1] >= img.shape[1] // 2))

    def test_grayscale(self):
        img = cover(c=1)
        st, _ = RB.embed(img, AR[:200], "g")
        self.assertEqual(RB.extract(st, "g"), AR[:200])

    def test_wrong_key_and_clean_cover(self):
        img = cover()
        st, _ = RB.embed(img, EN[:500], "right")
        with self.assertRaises(ValueError):
            RB.extract(st, "wrong")
        with self.assertRaises(ValueError):
            RB.extract(img, "right")

    def test_too_large(self):
        img = cover(32, 32)
        with self.assertRaises(RB.MessageTooLarge):
            RB.embed(img, "x" * 2000, "k")


if __name__ == "__main__":
    unittest.main()
