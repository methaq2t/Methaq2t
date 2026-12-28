"""Tests of message compression (msg_codec.py) and of its use in stego_tool.py.
    py -3.14 test_compress.py
"""
import os
import random
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import msg_codec as C  # noqa: E402
import rb_stego as RB  # noqa: E402
import stego_tool as T  # noqa: E402

AR = open(os.path.join(HERE, "data", "corpus_ar.txt"), encoding="utf-8").read()
PEPPERS = os.path.join(HERE, "data", "images_sipi", "peppers.png")


class Codec(unittest.TestCase):
    def test_roundtrip(self):
        rng = random.Random(1)
        texts = ["", "a", "سلام", "موعدنا غداً", "x\x00y", "١٢٣ ٤٥٦", "emoji 😀 و نص", AR[:100], AR,
                 "Hello world. " * 50,
                 "".join(chr(rng.choice([rng.randint(32, 126), rng.randint(0x600, 0x6FF), rng.randint(0x1F600, 0x1F64F)]))
                         for _ in range(500))]
        for t in texts:
            data, info = C.pack(t)
            self.assertEqual(C.unpack(data), t)
            self.assertLessEqual(len(data), len(t.encode("utf-8")))

    def test_arabic_gets_smaller(self):
        _, short = C.pack("موعدنا غداً")
        _, long = C.pack(AR)
        self.assertLess(short["packed"], short["original"])          # 1 byte per letter
        self.assertLess(long["packed"], 0.35 * long["original"])      # coding + compression

    def test_old_messages_still_read(self):
        self.assertEqual(C.unpack("رسالة قديمة".encode("utf-8")), "رسالة قديمة")

    def test_no_compress(self):
        data, info = C.pack(AR, compress=False)
        self.assertEqual(data, AR.encode("utf-8"))
        self.assertEqual(info["method"], "plain UTF-8")


class Tool(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        small = cv2.imread(PEPPERS)[100:148, 100:148]                # 48 x 48: at most 3,440 bytes
        self.small = os.path.join(self.tmp, "small.png")
        cv2.imwrite(self.small, small)

    def test_long_message_fits_only_with_compression(self):
        out = os.path.join(self.tmp, "st.png")
        with self.assertRaises(SystemExit):                           # 4,793 bytes do not fit
            T.hide(self.small, AR, out, "k", compress=False)
        path, info, p, ok, n, ci = T.hide(self.small, AR, out, "k")
        self.assertTrue(ok)
        self.assertLess(n, 3440)
        self.assertEqual(T.extract(path, "k"), AR)
        self.assertIsNone(T.extract(path, "wrong"))

    def test_old_stego_images_still_open(self):
        cover = cv2.imread(PEPPERS)
        st, _ = RB.embed(cover, "رسالة بالصيغة القديمة", "k")         # plain UTF-8, as before
        path = os.path.join(self.tmp, "old.png")
        cv2.imwrite(path, st)
        self.assertEqual(T.extract(path, "k"), "رسالة بالصيغة القديمة")

    def test_robust_with_compression(self):
        msg = "اجتماع الساعة الخامسة"
        path, info, p, ok, n, ci = T.hide_robust(PEPPERS, msg, os.path.join(self.tmp, "r.png"), "k", 3)
        self.assertTrue(ok)
        self.assertLess(n, len(msg.encode("utf-8")))
        img = cv2.imread(path)
        half = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        hp = os.path.join(self.tmp, "half.png")
        cv2.imwrite(hp, half)
        self.assertEqual(T.extract(hp, "k"), msg)

    def test_command_line(self):
        msgf = os.path.join(self.tmp, "m.txt")
        with open(msgf, "w", encoding="utf-8") as f:
            f.write(AR)
        out = os.path.join(self.tmp, "cli.png")
        r = subprocess.run([sys.executable, os.path.join(HERE, "stego_tool.py"), "hide", self.small, msgf, out,
                            "--key", "k"], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("smaller", r.stdout)
        r = subprocess.run([sys.executable, os.path.join(HERE, "stego_tool.py"), "extract", out, "--key", "k"],
                           capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.splitext(out)[0] + "_message.txt", encoding="utf-8-sig") as f:
            self.assertEqual(f.read(), AR)


if __name__ == "__main__":
    unittest.main(verbosity=2)
