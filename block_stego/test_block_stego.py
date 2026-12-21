import os
import random
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_stego as BS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PW = "Sana@2026"
AR = "اجتماع الفريق الساعة الثامنة مساءً في القاعة الكبرى. Meeting at 8 PM — 123"


def sample(name):
    return cv2.imread(os.path.join(HERE, "samples", f"{name}.png"), cv2.IMREAD_COLOR)

def random_text(n_chars, seed=0):
    rng = random.Random(seed)
    letters = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي ٠١٢٣٤٥٦٧٨٩abcdefghijklmnopqrstuvwxyz.,؟!"
    return "".join(rng.choice(letters) for _ in range(n_chars))


class BlockStegoTests(unittest.TestCase):
    def test_roundtrip_every_block_and_level(self):
        img = sample("astronaut")
        for block in BS.BLOCK_SIZES:
            for level in BS.LEVELS:
                with self.subTest(block=block, level=level):
                    res = BS.embed_image(img, AR, PW, level=level, block=block)
                    self.assertEqual(BS.extract_image(res.image, PW), AR)
                    self.assertEqual((res.level, res.block), (level, block))

    def test_classification_unchanged_after_embedding(self):
        img = sample("coffee")
        msg = random_text(3000)
        for level in BS.LEVELS:
            with self.subTest(level=level):
                res = BS.embed_image(img, msg, PW, level=level, compress=False)
                np.testing.assert_array_equal(BS.classify_blocks(img), BS.classify_blocks(res.image))

    def test_max_change_matches_level(self):
        img = sample("chelsea")
        for level, limit in ((1, 1), (2, 3), (3, 7)):
            with self.subTest(level=level):
                cap = BS.capacity_bytes(img, 8, level)
                res = BS.embed_image(img, "x" * cap, PW, level=level, compress=False)
                self.assertLessEqual(np.abs(res.image.astype(int) - img.astype(int)).max(), limit)

    def test_exact_capacity_fits_and_one_more_byte_fails(self):
        img = sample("rocket")
        cap = BS.capacity_bytes(img, 8, 2)
        res = BS.embed_image(img, "a" * cap, PW, level=2, compress=False)
        self.assertEqual(BS.extract_image(res.image, PW), "a" * cap)
        with self.assertRaises(BS.MessageTooLarge) as ctx:
            BS.embed_image(img, "a" * (cap + 1), PW, level=2, compress=False)
        self.assertEqual((ctx.exception.need_bytes, ctx.exception.capacity_bytes), (cap + 1, cap))

    def test_auto_level_picks_lowest_that_fits(self):
        img = sample("astronaut")
        c1 = BS.capacity_bytes(img, 8, 1)
        self.assertEqual(BS.embed_image(img, "a" * 10, PW, compress=False).level, 1)
        self.assertEqual(BS.embed_image(img, "a" * (c1 + 10), PW, compress=False).level, 2)

    def test_compression_used_only_when_it_helps(self):
        flags, data = BS.prepare_message("سلام " * 500)
        self.assertEqual(flags, BS.FLAG_ZLIB)
        self.assertLess(len(data), len(("سلام " * 500).encode()))
        flags, _ = BS.prepare_message("ab")
        self.assertEqual(flags, 0)

    def test_empty_message(self):
        res = BS.embed_image(sample("coffee"), "", PW)
        self.assertEqual(BS.extract_image(res.image, PW), "")

    def test_wrong_password_and_clean_image_rejected(self):
        res = BS.embed_image(sample("coffee"), AR, PW)
        with self.assertRaises(ValueError):
            BS.extract_image(res.image, "wrong")
        with self.assertRaises(ValueError):
            BS.extract_image(sample("chelsea"), PW)

    def test_odd_size_and_grayscale_images(self):
        rng = np.random.default_rng(3)
        odd = rng.integers(0, 256, (251, 333, 3), dtype=np.uint8)
        self.assertEqual(BS.extract_image(BS.embed_image(odd, AR, PW).image, PW), AR)
        gray = cv2.cvtColor(sample("chelsea"), cv2.COLOR_BGR2GRAY)
        self.assertEqual(BS.extract_image(BS.embed_image(gray, AR, PW).image, PW), AR)

    def test_png_file_roundtrip_and_jpg_refused(self):
        tmp = tempfile.mkdtemp()
        res = BS.embed_image(sample("astronaut"), AR, PW)
        path = os.path.join(tmp, "s.png")
        BS.write_image(path, res.image)
        self.assertEqual(BS.extract_image(BS.read_image(path), PW), AR)
        with self.assertRaises(ValueError):
            BS.write_image(os.path.join(tmp, "s.jpg"), res.image)

    def test_plan_for_message_larger_than_image(self):
        small = cv2.resize(sample("coffee"), (120, 80), interpolation=cv2.INTER_AREA)
        msg = random_text(9000, seed=1)                 # نص عشوائي لا يُضغط كثيراً
        plan = BS.plan_fit(small, msg)
        self.assertFalse(plan.fits)
        self.assertIsNotNone(plan.scale)
        self.assertGreaterEqual(plan.parts, 2)
        self.assertIn("الحلول", plan.describe())
        big = BS.upscale_to_fit(small, msg)
        self.assertEqual((big.shape[1], big.shape[0]), plan.new_size)
        res = BS.embed_image(big, msg, PW)
        self.assertEqual(BS.extract_image(res.image, PW), msg)

    def test_split_across_images_any_order(self):
        covers = [cv2.resize(sample(n), (160, 120), interpolation=cv2.INTER_AREA)
                  for n in ("astronaut", "coffee", "chelsea", "rocket")]
        msg = random_text(25000, seed=2)
        with self.assertRaises(BS.MessageTooLarge):
            BS.embed_image(covers[0], msg, PW, max_level=3)
        parts, level = BS.split_embed(covers, msg, PW, max_level=3)
        self.assertGreaterEqual(len(parts), 2)
        images = [img for _, img in parts]
        random.Random(5).shuffle(images)
        self.assertEqual(BS.extract_images(images, PW), msg)
        with self.assertRaises(ValueError) as ctx:
            BS.extract_images(images[1:], PW)
        self.assertIn("ناقصة", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            BS.extract_image(images[0], PW)
        self.assertIn("مرّر كل الأجزاء", str(ctx.exception))

    def test_split_too_small_raises(self):
        tiny = [np.full((16, 16, 3), 128, np.uint8)] * 2
        with self.assertRaises(BS.MessageTooLarge):
            BS.split_embed(tiny, random_text(2000), PW)

    def test_cli_embed_extract_and_plan(self):
        tmp = tempfile.mkdtemp()
        out = os.path.join(tmp, "o.png")
        src = os.path.join(HERE, "samples", "astronaut.png")
        self.assertEqual(BS.main(["embed", src, out, "--text", AR, "--password", PW]), 0)
        self.assertEqual(BS.extract_image(BS.read_image(out), PW), AR)
        small = os.path.join(tmp, "small.png")
        cv2.imwrite(small, cv2.resize(sample("coffee"), (64, 48)))
        big_msg = os.path.join(tmp, "m.txt")
        with open(big_msg, "w", encoding="utf-8") as f:
            f.write(random_text(3000, seed=4))
        self.assertEqual(BS.main(["plan", small, "--file", big_msg]), 2)
        self.assertEqual(BS.main(["embed", small, out, "--file", big_msg, "--password", PW]), 2)
        self.assertEqual(BS.main(["embed", small, out, "--file", big_msg, "--password", PW, "--resize"]), 0)
        with open(big_msg, encoding="utf-8") as f:
            self.assertEqual(BS.extract_image(BS.read_image(out), PW), f.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
