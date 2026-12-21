#!/usr/bin/env python3
"""
dyn_lsb.py - إخفاء نص بالبت الأقل أهمية (LSB) مع انتقاء ديناميكي للحاملات

الفكرة:
  1. كل صورة تحدد مواقع الإخفاء من متوسطها: القنوات التي تقع قيمتها (&0xFE) ضمن ±BAND
     من المتوسط. هذا "انتقاء ديناميكي" يعتمد على الصورة، لا على سطوعها وحده.
  2. ترتيب الحاملات يحدده المفتاح، وكل 3 حاملات تحمل 2 بت بترميز Hamming (تغيير بت واحد على الأكثر).
  3. تغيّر السطوع بإزاحة ثابتة يُعكس بالبحث عن الإزاحة (يُقبل ما يجتاز التحقق بـ SHA-256).
  4. تغيّر التباين حول المتوسط لا يغيّر الحاملات: قيمها تبقى كما هي لأنها قريبة من المتوسط،
     فتبقى مجموعتها وترتيبها كما هما.

حدود الطريقة:
  - السعة صغيرة: قنوات ضمن ±3 من المتوسط لا تتجاوز نحو 2% من البكسلات.
  - الهجمات غير الخطية (gamma، JPEG، ضوضاء، تصغير) تغيّر البتات نفسها، فلا تُعالجها LSB.

الاستخدام:
  python dyn_lsb.py capacity صورة.png --password كلمة
  python dyn_lsb.py embed    صورة.png ناتج.png --password كلمة --text "رسالتك"
  python dyn_lsb.py extract  ناتج.png --password كلمة
"""
import argparse
import getpass
import hashlib
import random
import sys

import cv2
import numpy as np

import stego  # نعيد استخدام المفتاح والتشفير وتجهيز الحمولة من stego.py

HEADER = stego.HEADER
BAND = 3             # حاملات: |القيمة المُقنّعة - المتوسط| <= BAND
K = 2                # بتات لكل مجموعة Hamming
N = (1 << K) - 1     # عدد الحاملات في كل مجموعة (3)
MAX_SHIFT = 32       # أكبر إزاحة سطوع تُعكس عند الاستخراج
CENTER_TRY = tuple(sorted(range(-10, 11), key=abs))   # القصّ عند 0 و255 يُزيح المتوسط، فنبحث حوله


def _masked(img: np.ndarray) -> np.ndarray:
    return img.reshape(-1).astype(np.int64) & 0xFE

def _center(img: np.ndarray) -> int:
    """مركز الصورة: متوسط القيم المُقنّعة. لا يتغيّر بتعديل LSB، ويبقى ثابتاً تحت تغيّر التباين حول المتوسط"""
    return int(round(float(_masked(img).mean())))

def _groups(img: np.ndarray, center: int, password: str) -> np.ndarray:
    """مجموعات الحاملات (عدد المجموعات, N) بترتيب تحدده كلمة السر"""
    idx = np.nonzero(np.abs(_masked(img) - center) <= BAND)[0]
    order = list(range(idx.size))
    random.Random(stego._key_int(stego._seed(password), "carriers")).shuffle(order)
    idx = idx[np.array(order, dtype=np.int64)]
    G = idx.size // N
    return idx[: G * N].reshape(G, N)

def capacity_bytes(img: np.ndarray, password: str) -> int:
    G = _groups(img, _center(img), password).shape[0]
    return max(0, G * K // 8 - HEADER)


def embed_image(img: np.ndarray, message: str, password: str) -> np.ndarray:
    groups = _groups(img, _center(img), password)
    bits = np.unpackbits(np.frombuffer(stego._pack(message, password), np.uint8))
    cap = groups.shape[0] * K
    if bits.size > cap:
        raise ValueError(f"الرسالة كبيرة: تحتاج {bits.size // 8} بايت والسعة "
                         f"{max(0, cap // 8 - HEADER)} بايت")
    G_used = -(-bits.size // K)
    padded = np.zeros(G_used * K, np.int64)
    padded[: bits.size] = bits
    target = padded.reshape(G_used, K) @ (1 << np.arange(K - 1, -1, -1))

    out = img.copy()
    flat = out.reshape(-1)
    rows = groups[:G_used]
    lsb = (flat[rows] & 1).astype(np.int64)
    s = np.bitwise_xor.reduce(lsb * np.arange(1, N + 1), axis=1)   # متلازمة Hamming
    d = s ^ target
    r = np.nonzero(d)[0]
    flat[rows[r, d[r] - 1]] ^= 1                                    # تغيير بت واحد على الأكثر
    return out


def _read_bits(img: np.ndarray, center: int, password: str) -> np.ndarray:
    groups = _groups(img, center, password)
    flat = img.reshape(-1)
    lsb = (flat[groups] & 1).astype(np.int64)
    s = np.bitwise_xor.reduce(lsb * np.arange(1, N + 1), axis=1)
    return ((s[:, None] >> np.arange(K - 1, -1, -1)) & 1).ravel().astype(np.uint8)

def _parse(bits: np.ndarray, password: str) -> str:
    raw = np.packbits(bits[: (bits.size // 8) * 8]).tobytes()
    if len(raw) < HEADER:
        raise ValueError("لا توجد رسالة مخفية في هذه الصورة")
    ks = stego._keystream(password, len(raw))
    plain = (np.frombuffer(raw, np.uint8) ^ np.frombuffer(ks, np.uint8)).tobytes()
    length = int.from_bytes(plain[:4], "big")
    if length > len(plain) - HEADER:
        raise ValueError("كلمة السر خاطئة أو لا توجد رسالة مخفية")
    data = plain[HEADER:HEADER + length]
    if hashlib.sha256(data).digest()[:4] != plain[4:8]:
        raise ValueError("كلمة السر خاطئة أو لا توجد رسالة مخفية")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("تعذّر فك ترميز النص")

def _decode_at_center(img: np.ndarray, password: str) -> str:
    c0 = _center(img)
    last = None
    for dc in CENTER_TRY:
        try:
            return _parse(_read_bits(img, c0 + dc, password), password)
        except ValueError as err:
            last = err
    raise last

def extract_image(img: np.ndarray, password: str) -> str:
    return _decode_at_center(img, password)

def extract_image_robust(img: np.ndarray, password: str, max_shift: int = MAX_SHIFT):
    """
    يجرّب عكس إزاحات السطوع من 0 إلى ±max_shift، ويعيد (النص، الإزاحة المعكوسة).
    الإزاحة الزوجية لا تغيّر LSB، فتُقرأ مباشرة، لذلك قد تعود الإزاحة المعكوسة
    مختلفة عن الفعلية بعدد زوجي (مثلاً +20 تُقرأ مباشرة فتعود 0).
    """
    if not 0 <= max_shift <= MAX_SHIFT:
        raise ValueError(f"max_shift يجب أن يكون بين 0 و{MAX_SHIFT}")
    src = img.astype(np.int16)
    for k in sorted(range(-max_shift, max_shift + 1), key=abs):
        restored = np.clip(src - k, 0, 255).astype(np.uint8)
        try:
            return _decode_at_center(restored, password), k
        except ValueError:
            continue
    raise ValueError("كلمة السر خاطئة أو لا توجد رسالة مخفية، أو أن السطوع تغيّر أكثر من الحد المسموح")


# ---------- واجهة الملفات ----------
def _read(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"تعذّر قراءة الصورة: {path}")
    return img

def main(argv=None):
    ap = argparse.ArgumentParser(description="إخفاء LSB مع انتقاء ديناميكي للحاملات")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capacity"); c.add_argument("src"); c.add_argument("--password")
    e = sub.add_parser("embed")
    e.add_argument("src"); e.add_argument("dst")
    e.add_argument("--text"); e.add_argument("--file"); e.add_argument("--password")
    x = sub.add_parser("extract"); x.add_argument("src"); x.add_argument("--password")
    args = ap.parse_args(argv)
    try:
        pw = args.password or getpass.getpass("كلمة السر: ")
        if args.cmd == "capacity":
            print(f"السعة: {capacity_bytes(_read(args.src), pw)} بايت")
        elif args.cmd == "embed":
            if not args.dst.lower().endswith((".png", ".bmp")):
                raise ValueError("احفظ الناتج بصيغة PNG أو BMP")
            if args.file:
                msg = open(args.file, encoding="utf-8").read()
            elif args.text is not None:
                msg = args.text
            else:
                msg = sys.stdin.read().rstrip("\n")
            out = embed_image(_read(args.src), msg, pw)
            if not cv2.imwrite(args.dst, out):
                raise IOError(f"تعذّر حفظ الملف: {args.dst}")
            print(f"تم الإخفاء في: {args.dst} ({len(msg.encode('utf-8'))} بايت)")
        else:
            msg, k = extract_image_robust(_read(args.src), pw)
            if k:
                print(f"ملاحظة: تم تعويض تغيّر في السطوع بمقدار {k:+d}", file=sys.stderr)
            print(msg)
    except (ValueError, IOError, FileNotFoundError) as err:
        print(f"خطأ: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
