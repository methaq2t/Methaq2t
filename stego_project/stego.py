#!/usr/bin/env python3
"""
stego.py - إخفاء نص داخل صورة بالتقسيم الديناميكي المرتبط بكلمة السر

المراحل:
  1. حساب التدرّج الرمادي من البتات العليا فقط (img & 0xFE)، فلا يتأثر التقسيم بالإخفاء.
     القيم قرب 0 و255 تُقصّ إلى حدود ثابتة، فيبقى التقسيم كما هو عند تغيّر السطوع.
  2. تقسيم متكيّف (XY-Cut): كل منطقة غير متجانسة تُقطع بالخط الذي يجعل جزأيها
     أكثر تجانساً (أقل SSE)، ويختار المفتاح خطاً من أفضل TOP_N خطوط.
  3. لكل كتلة عدد بتات k حسب تعقيدها: σ<1 -> 0 ، σ<6 -> 3 ، σ<20 -> 2 ، غير ذلك -> 1.
  4. ترميز Hamming المصفوفي: k بت داخل 2^k-1 بكسل، مع تغيير بت أدنى واحد على الأكثر.
  5. الرسالة مشفّرة بمفتاح مشتق من كلمة السر، ومحمية بتجزئة SHA-256 للتحقق من كلمة السر.

الاستخدام:
  python stego.py capacity صورة.png --password كلمة
  python stego.py embed    صورة.png ناتج.png --password كلمة --text "رسالتك"
  python stego.py extract  ناتج.png --password كلمة
"""
import argparse
import getpass
import hashlib
import random
import sys

import cv2
import numpy as np

# ---------- الإعدادات: يجب أن تكون متطابقة عند الإخفاء والاستخراج ----------
MIN_SIZE = 4        # أصغر ضلع للكتلة
MAX_SIZE = 64       # أكبر ضلع قبل القطع الإجباري
THRESHOLD = 8       # تُقطع المنطقة إذا كان σ > THRESHOLD
TOP_N = 8           # عدد الخطوط المرشحة التي يختار منها المفتاح
HEADER = 8          # 4 بايت طول الرسالة + 4 بايت تحقق من كلمة السر
MAX_SHIFT = 16      # أكبر إزاحة سطوع (±) يُعوَّض تلقائياً عند الاستخراج
GUARD = MAX_SHIFT + 2          # هامش عن الحدّين 0 و255 (عدد زوجي)
LO, HI = GUARD, 254 - GUARD    # القيم المسموح إخفاء البتات فيها (بعد &0xFE)


# ---------- المفتاح ----------
def _seed(password: str) -> bytes:
    return hashlib.sha256(("stego-key|" + password).encode("utf-8")).digest()

def _key_int(seed: bytes, *ids) -> int:
    """عدد صحيح حتمي يعتمد على المفتاح ومعرّفات (مثل إحداثيات المنطقة)"""
    label = "|".join(str(i) for i in ids).encode()
    return int.from_bytes(hashlib.sha256(seed + b"|" + label).digest()[:8], "big")

def _keystream(password: str, n: int) -> bytes:
    base = hashlib.sha256(("stego-ks|" + password).encode("utf-8")).digest()
    out, counter = bytearray(), 0
    while len(out) < n:
        out += hashlib.sha256(base + counter.to_bytes(8, "big")).digest()
        counter += 1
    return bytes(out[:n])


# ---------- التدرّج الرمادي والمجاميع التراكمية (أعداد صحيحة فقط) ----------
def _gray(img: np.ndarray) -> np.ndarray:
    """تدرّج رمادي من البتات العليا فقط، مع قصّ القيم إلى [LO, HI] ليبقى التقسيم ثابتاً عند تغيّر السطوع.
    الصورة BGR كما يقرؤها OpenCV"""
    m = np.clip(img.astype(np.int64) & 0xFE, LO, HI)
    return (29 * m[..., 0] + 150 * m[..., 1] + 77 * m[..., 2]) >> 8

def _integral(g: np.ndarray):
    H, W = g.shape
    S = np.zeros((H + 1, W + 1), np.int64)
    Q = np.zeros((H + 1, W + 1), np.int64)
    S[1:, 1:] = g.cumsum(0).cumsum(1)
    Q[1:, 1:] = (g * g).cumsum(0).cumsum(1)
    return S, Q

def _rect(I, y, x, h, w):
    """مجموع مستطيل في O(1). يقبل h أو w كمصفوفة لحساب كل مواضع القطع دفعة واحدة"""
    return I[y + h, x + w] - I[y, x + w] - I[y + h, x] + I[y, x]


# ---------- التقسيم الديناميكي ----------
def _k_of(s: int, q: int, n: int) -> int:
    """k من التباين بدون أرقام عشرية: n²·σ² = n·q - s²"""
    v, nn = n * q - s * s, n * n
    if v < 1 * nn:
        return 0
    if v < 36 * nn:
        return 3
    if v < 400 * nn:
        return 2
    return 1

def _leaf(S, Q, y, x, h, w):
    n = h * w
    s, q = int(_rect(S, y, x, h, w)), int(_rect(Q, y, x, h, w))
    return (y, x, h, w, _k_of(s, q, n))

def _candidates(S, Q, y, x, h, w):
    """كل خطوط القطع الممكنة للمنطقة مع SSE لكل خط (الأصغر أفضل)"""
    out = []
    s_tot = int(_rect(S, y, x, h, w))
    q_tot = int(_rect(Q, y, x, h, w))

    def add(axis, L, other, rect_s, rect_q):
        t = np.arange(MIN_SIZE, L - MIN_SIZE + 1)
        s1 = rect_s(t).astype(np.float64)
        q1 = rect_q(t).astype(np.float64)
        s2, q2 = s_tot - s1, q_tot - q1
        n1, n2 = t * other, (L - t) * other
        sse = (q1 - s1 * s1 / n1) + (q2 - s2 * s2 / n2)
        out.extend((float(v), axis, int(p)) for v, p in zip(sse, t))

    if h >= 2 * MIN_SIZE:
        add(0, h, w, lambda t: _rect(S, y, x, t, w), lambda t: _rect(Q, y, x, t, w))
    if w >= 2 * MIN_SIZE:
        add(1, w, h, lambda t: _rect(S, y, x, h, t), lambda t: _rect(Q, y, x, h, t))
    return out

def partition(g: np.ndarray, seed: bytes):
    """يعيد قائمة الكتل (y, x, h, w, k) بترتيب حتمي يعتمد على المحتوى والمفتاح"""
    H, W = g.shape
    S, Q = _integral(g)
    blocks = []
    stack = [(0, 0, H, W)]
    while stack:
        y, x, h, w = stack.pop()
        if h <= MAX_SIZE and w <= MAX_SIZE:
            if h < 2 * MIN_SIZE and w < 2 * MIN_SIZE:
                blocks.append(_leaf(S, Q, y, x, h, w))
                continue
            n = h * w
            s, q = int(_rect(S, y, x, h, w)), int(_rect(Q, y, x, h, w))
            if n * q - s * s <= THRESHOLD * THRESHOLD * n * n:      # σ <= THRESHOLD
                blocks.append(_leaf(S, Q, y, x, h, w))
                continue
            cands = _candidates(S, Q, y, x, h, w)
            cands.sort()
            pick = _key_int(seed, "cut", y, x, h, w) % min(TOP_N, len(cands))
            _, axis, pos = cands[pick]                               # المفتاح يختار الخط
        else:                                                        # قطع إجباري للمنطقة الكبيرة
            axis, pos = (0, h // 2) if h >= w else (1, w // 2)

        if axis == 0:
            stack += [(y + pos, x, h - pos, w), (y, x, pos, w)]
        else:
            stack += [(y, x + pos, h, w - pos), (y, x, h, pos)]
    return blocks


# ---------- توزيع البتات على الكتل والقنوات ----------
def _chunks(shape, blocks, seed: bytes, carrier: np.ndarray):
    """
    يعيد قائمة (فهارس البكسلات بشكل (مجموعات, n), k) بترتيب حتمي.
    كل مجموعة = 2^k-1 بكسل، وكل كتلة تُعالَج لكل قناة (B, G, R) على حدة.
    """
    H, W = shape[0], shape[1]
    order = list(range(len(blocks)))
    random.Random(_key_int(seed, "order")).shuffle(order)
    chunks = []
    for bi in order:
        y, x, h, w, k = blocks[bi]
        if k == 0:
            continue
        n = (1 << k) - 1
        ii, jj = np.meshgrid(np.arange(y, y + h), np.arange(x, x + w), indexing="ij")
        base = (ii * W + jj).ravel() * 3
        for ch in range(3):
            flat = base + ch
            flat = flat[carrier[flat]]                 # القنوات القريبة من 0 أو 255 تُستبعد
            perm = list(range(flat.size))
            random.Random(_key_int(seed, "px", bi, ch)).shuffle(perm)
            flat = flat[np.array(perm, dtype=np.int64)]
            G = flat.size // n
            if G:
                chunks.append((flat[: G * n].reshape(G, n), k))
    return chunks

def _carrier_mask(img: np.ndarray) -> np.ndarray:
    """مصفوفة مسطّحة: True للقنوات التي تقع قيمها داخل [LO, HI] بعد &0xFE (تحمل بتة)"""
    m = img.reshape(-1).astype(np.int64) & 0xFE
    return (m >= LO) & (m <= HI)

def _plan(img: np.ndarray, password: str):
    seed = _seed(password)
    blocks = partition(_gray(img), seed)
    return seed, _chunks(img.shape, blocks, seed, _carrier_mask(img))


# ---------- الحمولة: طول + تحقق + نص، مشفّرة بمفتاح كلمة السر ----------
def _pack(message: str, password: str) -> bytes:
    data = message.encode("utf-8")
    plain = len(data).to_bytes(4, "big") + hashlib.sha256(data).digest()[:4] + data
    ks = _keystream(password, len(plain))
    return (np.frombuffer(plain, np.uint8) ^ np.frombuffer(ks, np.uint8)).tobytes()


# ---------- الإخفاء والاستخراج ----------
def capacity_bytes(img: np.ndarray, password: str) -> int:
    """أكبر عدد بايتات من النص يمكن إخفاؤه في هذه الصورة بهذه الكلمة"""
    _, chunks = _plan(img, password)
    bits = sum(idx.shape[0] * k for idx, k in chunks)
    return max(0, bits // 8 - HEADER)

def embed_image(img: np.ndarray, message: str, password: str) -> np.ndarray:
    _, chunks = _plan(img, password)
    bits = np.unpackbits(np.frombuffer(_pack(message, password), np.uint8))
    cap = sum(idx.shape[0] * k for idx, k in chunks)
    if bits.size > cap:
        raise ValueError(f"الرسالة كبيرة: تحتاج {bits.size // 8} بايت والسعة "
                         f"{max(0, cap // 8 - HEADER)} بايت")

    out = img.copy()
    flat = out.reshape(-1)                       # عرض على نفس الذاكرة
    pos = 0
    for idx, k in chunks:
        if pos >= bits.size:
            break
        n = idx.shape[1]
        need = -(-(bits.size - pos) // k)        # عدد المجموعات المطلوبة
        g_used = min(idx.shape[0], need)
        take = min(g_used * k, bits.size - pos)
        cb = np.zeros(g_used * k, np.int64)
        cb[:take] = bits[pos:pos + take]
        m = cb.reshape(g_used, k) @ (1 << np.arange(k - 1, -1, -1))   # قيمة كل مجموعة
        rows = idx[:g_used]
        lsb = (flat[rows] & 1).astype(np.int64)
        s = np.bitwise_xor.reduce(lsb * np.arange(1, n + 1), axis=1)  # متلازمة Hamming
        d = s ^ m
        r = np.nonzero(d)[0]
        flat[rows[r, d[r] - 1]] ^= 1             # تغيير بت أدنى واحد على الأكثر
        pos += take
    return out

def extract_image(img: np.ndarray, password: str) -> str:
    _, chunks = _plan(img, password)
    flat = img.reshape(-1)
    parts = []
    for idx, k in chunks:
        n = idx.shape[1]
        lsb = (flat[idx] & 1).astype(np.int64)
        s = np.bitwise_xor.reduce(lsb * np.arange(1, n + 1), axis=1)
        parts.append(((s[:, None] >> np.arange(k - 1, -1, -1)) & 1).ravel().astype(np.uint8))
    bits = np.concatenate(parts) if parts else np.zeros(0, np.uint8)

    raw = np.packbits(bits[: (bits.size // 8) * 8]).tobytes()
    if len(raw) < HEADER:
        raise ValueError("لا توجد رسالة مخفية في هذه الصورة")
    ks = _keystream(password, len(raw))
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


def extract_image_robust(img: np.ndarray, password: str, max_shift: int = MAX_SHIFT):
    """
    يجرّب عكس إزاحات السطوع من 0 إلى ±max_shift، ويقبل أول إزاحة يجتاز معها التحقق.
    يعيد (النص، الإزاحة) حيث الإزاحة هي مقدار التغيّر الذي عُوِّض (0 إن لم يتغيّر السطوع).
    """
    if not 0 <= max_shift <= MAX_SHIFT:
        raise ValueError(f"max_shift يجب أن يكون بين 0 و{MAX_SHIFT}")
    src = img.astype(np.int16)
    for k in sorted(range(-max_shift, max_shift + 1), key=abs):
        restored = np.clip(src - k, 0, 255).astype(np.uint8)
        try:
            return extract_image(restored, password), k
        except ValueError:
            continue
    raise ValueError("كلمة السر خاطئة أو لا توجد رسالة مخفية، أو أن السطوع تغيّر أكثر من الحد المسموح")


# ---------- واجهة الملفات ----------
def _read(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"تعذّر قراءة الصورة: {path}")
    return img

def embed(src: str, dst: str, message: str, password: str) -> np.ndarray:
    if not dst.lower().endswith((".png", ".bmp")):
        raise ValueError("احفظ الناتج بصيغة PNG أو BMP، فصيغة JPG تُفسد الرسالة")
    stego_img = embed_image(_read(src), message, password)
    if not cv2.imwrite(dst, stego_img):
        raise IOError(f"تعذّر حفظ الملف: {dst}")
    return stego_img

def extract(src: str, password: str) -> str:
    return extract_image(_read(src), password)

def extract_robust(src: str, password: str):
    return extract_image_robust(_read(src), password)

def capacity(src: str, password: str) -> int:
    return capacity_bytes(_read(src), password)


def main(argv=None):
    ap = argparse.ArgumentParser(description="إخفاء نص داخل صورة بالتقسيم الديناميكي")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capacity", help="عرض السعة بالبايت")
    c.add_argument("src")
    c.add_argument("--password")

    e = sub.add_parser("embed", help="إخفاء رسالة في صورة")
    e.add_argument("src")
    e.add_argument("dst", help="ملف الناتج (PNG أو BMP)")
    e.add_argument("--text", help="نص الرسالة")
    e.add_argument("--file", help="ملف نصي بترميز UTF-8")
    e.add_argument("--password")

    x = sub.add_parser("extract", help="استخراج الرسالة من صورة")
    x.add_argument("src")
    x.add_argument("--password")

    args = ap.parse_args(argv)
    try:
        pw = args.password or getpass.getpass("كلمة السر: ")
        if args.cmd == "capacity":
            print(f"السعة: {capacity(args.src, pw)} بايت")
        elif args.cmd == "embed":
            if args.file:
                msg = open(args.file, encoding="utf-8").read()
            elif args.text is not None:
                msg = args.text
            else:
                msg = sys.stdin.read().rstrip("\n")
            embed(args.src, args.dst, msg, pw)
            print(f"تم الإخفاء في: {args.dst} ({len(msg.encode('utf-8'))} بايت)")
        elif args.cmd == "extract":
            msg, k = extract_robust(args.src, pw)
            if k:
                print(f"ملاحظة: تم تعويض تغيّر في السطوع بمقدار {k:+d}", file=sys.stderr)
            print(msg)
    except (ValueError, IOError, FileNotFoundError) as err:
        print(f"خطأ: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
