import os
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np
import skimage.data as sd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stego  # noqa: E402


def sample(name):
    im = getattr(sd, name)()
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, -1)
    return cv2.cvtColor(im[..., :3].copy(), cv2.COLOR_RGB2BGR)


class StegoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def through_png(self, img, message, password):
        src = os.path.join(self.tmp, "cover.png")
        dst = os.path.join(self.tmp, "stego.png")
        cv2.imwrite(src, img)
        stego.embed(src, dst, message, password)
        return cv2.imread(dst, cv2.IMREAD_COLOR)

    def test_arabic_roundtrip_through_png(self):
        img = sample("astronaut")
        msg = "اجتماع الفريق الساعة الثامنة مساءً. Meeting at 8 PM — 123"
        out = self.through_png(img, msg, "Sana@2026")
        self.assertEqual(stego.extract_image(out, "Sana@2026"), msg)

    def test_empty_message(self):
        img = sample("coffee")
        out = self.through_png(img, "", "pw")
        self.assertEqual(stego.extract_image(out, "pw"), "")

    def test_partition_unchanged_after_embedding(self):
        img = sample("chelsea")
        out = stego.embed_image(img, "x" * 50, "key")
        self.assertEqual(stego.partition(stego._gray(img), stego._seed("key")),
                         stego.partition(stego._gray(out), stego._seed("key")))

    def test_pixels_change_by_at_most_one(self):
        img = sample("rocket")
        out = stego.embed_image(img, "سر" * 40, "key")
        self.assertLessEqual(np.abs(out.astype(int) - img.astype(int)).max(), 1)

    def test_capacity_exact_fit_and_overflow(self):
        img = sample("astronaut")
        cap = stego.capacity_bytes(img, "key")
        stego.embed_image(img, "a" * cap, "key")                 # يجب أن يتسع تماماً
        with self.assertRaises(ValueError):
            stego.embed_image(img, "a" * (cap + 1), "key")

    def test_wrong_password_rejected(self):
        img = sample("coffee")
        out = stego.embed_image(img, "سري", "right")
        with self.assertRaises(ValueError):
            stego.extract_image(out, "wrong")

    def test_no_message_in_original_image(self):
        with self.assertRaises(ValueError):
            stego.extract_image(sample("moon"), "key")

    def test_random_noise_image(self):
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
        out = self.through_png(img, "نص على صورة عشوائية", "k")
        self.assertEqual(stego.extract_image(out, "k"), "نص على صورة عشوائية")

    def test_flat_image_has_no_capacity(self):
        img = np.full((64, 64, 3), 255, np.uint8)
        self.assertEqual(stego.capacity_bytes(img, "k"), 0)
        with self.assertRaises(ValueError):
            stego.embed_image(img, "x", "k")

    def test_jpg_output_refused(self):
        src = os.path.join(self.tmp, "c.png")
        cv2.imwrite(src, sample("coffee"))
        with self.assertRaises(ValueError):
            stego.embed(src, os.path.join(self.tmp, "o.jpg"), "x", "k")

    def test_brightness_shift_recovered_with_clipping(self):
        img = sample("astronaut")                  # فيها بكسلات قريبة من 0 و255 فيحدث قصّ
        msg = "رسالة تبقى بعد تغيّر السطوع"
        out = stego.embed_image(img, msg, "pw")
        for k in (1, -5, 16):
            att = np.clip(out.astype(np.int16) + k, 0, 255).astype(np.uint8)
            got, found = stego.extract_image_robust(att, "pw")
            self.assertEqual(got, msg)
            self.assertEqual(found, k)

    def test_robust_extract_rejects_original_and_wrong_password(self):
        with self.assertRaises(ValueError):
            stego.extract_image_robust(sample("moon"), "pw")
        out = stego.embed_image(sample("coffee"), "سري", "right")
        with self.assertRaises(ValueError):
            stego.extract_image_robust(out, "wrong")

    def test_speed_512(self):
        img = sample("astronaut")
        t = time.time()
        out = stego.embed_image(img, "نص", "k")
        stego.extract_image(out, "k")
        print(f"\n512x512: إخفاء+استخراج {time.time() - t:.2f}s, "
              f"السعة {stego.capacity_bytes(img, 'k')} بايت")


if __name__ == "__main__":
    unittest.main(verbosity=2)
