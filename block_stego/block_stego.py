#!/usr/bin/env python3
"""
block_stego.py — نظام إخفاء نص داخل صورة بتقسيم الكتل (Block-based) والبت الأقل أهمية (LSB)
لا يستخدم أي تحويل (لا DCT ولا موجات): كل العمل على قيم البكسلات مباشرة.

مراحل الإخفاء:
  1. التقسيم:   تُقسم الصورة إلى كتل مربعة بحجم BLOCK×BLOCK (الافتراضي 8).
  2. التصنيف:   كل كتلة ناعمة أو خشنة حسب الانحراف المعياري للإضاءة داخلها (σ ≥ 8 ⇒ خشنة).
                التصنيف يُحسب من البتات العليا فقط (القيمة >> 3)، والإخفاء لا يمس إلا البتات
                السفلية، فيبقى التصنيف نفسه عند المستقبِل.
  3. السعة:     عدد البتات في كل قناة لونية يحدده المستوى:
                    المستوى 1 (آمن):       ناعمة 1 بت، خشنة 1 بت   ← أقصى تغيير ±1
                    المستوى 2 (متوازن):    ناعمة 1 بت، خشنة 2 بت   ← أقصى تغيير ±3
                    المستوى 3 (سعة عالية): ناعمة 2 بت، خشنة 3 بت   ← أقصى تغيير ±7
                الكتل الخشنة تحمل أكثر لأن تفاصيلها تُخفي التغيير.
  4. الترتيب:   ترتيب الكتل يُخلط بمفتاح مشتق من كلمة السر.
  5. الحمولة:   ملح عشوائي (8 بايت) + رأس مشفّر (16 بايت) + الرسالة مشفّرة (ومضغوطة إن أفاد الضغط).
                الرأس يحمل: الإصدار، الضغط، رقم الجزء، عدد الأجزاء، معرّف الرسالة، الطول، بصمة SHA-256.

إذا كانت الرسالة أكبر من سعة الصورة (بالترتيب):
  1. الضغط (zlib) تلقائياً إن صغّر الرسالة.
  2. رفع المستوى حتى الحد الأعلى المسموح (--max-level).
  3. تكبير الصورة حتى تتسع (--resize).
  4. تقسيم الرسالة على عدة صور (أمر split)، وتُجمع عند الاستخراج.

الاستخدام:
  python block_stego.py capacity  صورة.png
  python block_stego.py plan      صورة.png --text "رسالة"
  python block_stego.py embed     صورة.png ناتج.png --text "رسالة" --password كلمة
  python block_stego.py embed     صورة.png ناتج.png --file رسالة.txt --password كلمة --resize
  python block_stego.py split     صورة1.png صورة2.png --out-dir أجزاء --file رسالة.txt --password كلمة
  python block_stego.py extract   ناتج.png --password كلمة
  python block_stego.py extract   أجزاء/part_1.png أجزاء/part_2.png --password كلمة
  python block_stego.py simulate  صورة.png --text "رسالة" --password كلمة --out simulation.png
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import math
import os
import random
import struct
import sys
import zlib
from dataclasses import dataclass, field

import cv2
import numpy as np

# ============================== الإعدادات ==============================
BLOCK_SIZES = (8, 4, 16)          # الأحجام المدعومة (الأول هو الافتراضي ويُجرَّب أولاً عند الاستخراج)
DEFAULT_BLOCK = 8
TEXTURE_SIGMA = 8                 # الكتلة خشنة إذا كان σ للإضاءة ≥ هذه القيمة
LEVELS = {1: (1, 1), 2: (1, 2), 3: (2, 3)}    # (بتات القناة في الكتلة الناعمة، في الخشنة)
LEVEL_NAMES = {1: "آمن", 2: "متوازن", 3: "سعة عالية"}
DEFAULT_MAX_LEVEL = 2
UPPER_SHIFT = 3                   # التصنيف من (القيمة >> 3)، والإخفاء لا يتجاوز 3 بتات سفلية

VERSION = 1
SALT_LEN = 8
HEADER_FMT = ">BBBBIII"           # إصدار، أعلام، رقم الجزء، عدد الأجزاء، معرّف، طول، بصمة
HEADER_LEN = struct.calcsize(HEADER_FMT)      # 16 بايت
OVERHEAD = SALT_LEN + HEADER_LEN              # 24 بايت تُضاف لكل صورة
FLAG_ZLIB = 1
MAX_PARTS = 255
MAX_UPSCALE = 8.0


class MessageTooLarge(ValueError):
    """الرسالة أكبر من سعة الصورة. تحمل الحجم المطلوب والسعة المتاحة بالبايت."""

    def __init__(self, need_bytes: int, capacity_bytes: int):
        self.need_bytes = need_bytes
        self.capacity_bytes = capacity_bytes
        super().__init__(f"الرسالة أكبر من سعة الصورة: تحتاج {need_bytes} بايت والسعة {capacity_bytes} بايت "
                         f"(ينقصها {need_bytes - capacity_bytes} بايت)")


# ============================== الصورة ==============================
def _as_bgr(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        raise ValueError("الصورة يجب أن تكون 8 بت لكل قناة (uint8)")
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, -1)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError("الصورة يجب أن تكون ملونة (3 قنوات) أو رمادية")
    return np.ascontiguousarray(img[..., :3])

def _check_block(block: int):
    if block not in BLOCK_SIZES:
        raise ValueError(f"حجم الكتلة يجب أن يكون أحد {sorted(BLOCK_SIZES)}")

def _check_level(level: int):
    if level not in LEVELS:
        raise ValueError("المستوى يجب أن يكون 1 أو 2 أو 3")


# ============================== 1+2: التقسيم والتصنيف ==============================
def block_grid(shape, block: int = DEFAULT_BLOCK):
    """عدد الكتل عمودياً وأفقياً. الأطراف التي لا تكمل كتلة كاملة لا تُستخدم"""
    return shape[0] // block, shape[1] // block

def _gray_upper(img: np.ndarray) -> np.ndarray:
    """إضاءة محسوبة من البتات العليا فقط، بأعداد صحيحة"""
    m = (img.astype(np.int64) >> UPPER_SHIFT) << UPPER_SHIFT
    return (29 * m[..., 0] + 150 * m[..., 1] + 77 * m[..., 2]) >> 8

def classify_blocks(img: np.ndarray, block: int = DEFAULT_BLOCK) -> np.ndarray:
    """
    مصفوفة (عدد الكتل عمودياً × أفقياً): True للكتلة الخشنة.
    الشرط σ ≥ T مكتوب بأعداد صحيحة: n·Σg² − (Σg)² ≥ T²·n²
    """
    img = _as_bgr(img)
    nby, nbx = block_grid(img.shape, block)
    if nby == 0 or nbx == 0:
        return np.zeros((nby, nbx), bool)
    g = _gray_upper(img[: nby * block, : nbx * block])
    gb = g.reshape(nby, block, nbx, block).transpose(0, 2, 1, 3).reshape(nby, nbx, -1)
    n = block * block
    s = gb.sum(-1)
    q = (gb * gb).sum(-1)
    return n * q - s * s >= TEXTURE_SIGMA ** 2 * n * n

def bits_map(img: np.ndarray, block: int = DEFAULT_BLOCK, level: int = 2) -> np.ndarray:
    """عدد البتات المخفاة في كل قناة لكل كتلة"""
    _check_level(level)
    smooth_b, textured_b = LEVELS[level]
    return np.where(classify_blocks(img, block), textured_b, smooth_b).astype(np.int64)


# ============================== 3: السعة ==============================
def capacity_bits(img: np.ndarray, block: int = DEFAULT_BLOCK, level: int = 2) -> int:
    return int(bits_map(img, block, level).sum()) * block * block * 3

def capacity_bytes(img: np.ndarray, block: int = DEFAULT_BLOCK, level: int = 2) -> int:
    """أكبر عدد بايتات من الرسالة (بعد الضغط) يمكن إخفاؤه، بعد خصم الملح والرأس"""
    return max(0, capacity_bits(img, block, level) // 8 - OVERHEAD)


# ============================== 4: ترتيب الكتل بالمفتاح ==============================
def _block_order(n_blocks: int, password: str) -> np.ndarray:
    seed = hashlib.sha256(("block-stego|order|" + password).encode("utf-8")).digest()
    order = list(range(n_blocks))
    random.Random(int.from_bytes(seed, "big")).shuffle(order)
    return np.array(order, dtype=np.int64)

def _slots(img: np.ndarray, block: int, level: int, password: str):
    """
    كل خانة = قناة لونية واحدة في بكسل واحد.
    يعيد (فهرس الخانة في الصورة المسطّحة، عدد بتاتها) بالترتيب الذي تُملأ به.
    الكتل بترتيب المفتاح، وداخل الكتلة: صفاً صفاً، ثم القنوات B ثم G ثم R.
    """
    W = img.shape[1]
    bmap = bits_map(img, block, level)
    nby, nbx = bmap.shape
    order = _block_order(nby * nbx, password)
    by, bx = np.divmod(order, max(nbx, 1))
    base = (by * block * W + bx * block) * 3
    dy, dx, ch = np.meshgrid(np.arange(block), np.arange(block), np.arange(3), indexing="ij")
    offsets = ((dy * W + dx) * 3 + ch).ravel()
    idx = (base[:, None] + offsets[None, :]).ravel()
    nb = np.repeat(bmap.ravel()[order], block * block * 3)
    return idx, nb


# ============================== 5: كتابة البتات وقراءتها ==============================
def _write_bits(flat: np.ndarray, idx: np.ndarray, nb: np.ndarray, bits: np.ndarray) -> int:
    """يستبدل البتات السفلية لكل خانة ببتات الحمولة بالترتيب. يعيد عدد الخانات المستخدمة"""
    cum = np.cumsum(nb)
    n = int(np.searchsorted(cum, bits.size)) + 1          # أول خانة يصل عندها المجموع إلى طول الحمولة
    used_idx, used_nb = idx[:n], nb[:n]
    padded = np.zeros(int(cum[n - 1]), np.int64)
    padded[: bits.size] = bits
    starts = cum[:n] - used_nb
    vals = np.zeros(n, np.int64)
    for j in range(int(used_nb.max())):                    # نبني قيمة كل خانة من بتاتها (الأعلى أولاً)
        m = used_nb > j
        vals[m] = (vals[m] << 1) | padded[starts[m] + j]
    mask = (1 << used_nb) - 1
    flat[used_idx] = ((flat[used_idx].astype(np.int64) & ~mask) | vals).astype(np.uint8)
    return n

def _read_bits(flat: np.ndarray, idx: np.ndarray, nb: np.ndarray, n_bits: int):
    """يقرأ أول n_bits بت بالترتيب نفسه، أو None إن كانت السعة أقل"""
    cum = np.cumsum(nb)
    if cum.size == 0 or n_bits > cum[-1]:
        return None
    n = int(np.searchsorted(cum, n_bits)) + 1
    used_nb = nb[:n]
    vals = flat[idx[:n]].astype(np.int64) & ((1 << used_nb) - 1)
    j = np.arange(int(used_nb.max()))
    valid = j[None, :] < used_nb[:, None]
    shifts = np.clip(used_nb[:, None] - 1 - j[None, :], 0, None)
    bits = (vals[:, None] >> shifts) & 1
    return bits[valid][:n_bits].astype(np.uint8)


# ============================== التشفير والحمولة ==============================
def _keystream(password: str, salt: bytes, n: int) -> bytes:
    base = hashlib.sha256(b"block-stego|ks|" + password.encode("utf-8") + b"|" + salt).digest()
    out, counter = bytearray(), 0
    while len(out) < n:
        out += hashlib.sha256(base + counter.to_bytes(8, "big")).digest()
        counter += 1
    return bytes(out[:n])

def _xor(a: bytes, b: bytes) -> bytes:
    return (np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)).tobytes()

def _fingerprint(data: bytes) -> int:
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "big")

def prepare_message(message: str, compress: bool = True):
    """يعيد (الأعلام، البايتات المخزّنة). الضغط يُستخدم فقط إذا صغّر الرسالة فعلاً"""
    data = message.encode("utf-8")
    if compress:
        z = zlib.compress(data, 9)
        if len(z) < len(data):
            return FLAG_ZLIB, z
    return 0, data

def _payload(chunk: bytes, password: str, flags: int, part: int = 1, total: int = 1,
             msg_id: int | None = None) -> bytes:
    salt = os.urandom(SALT_LEN)
    if msg_id is None:
        msg_id = int.from_bytes(os.urandom(4), "big")
    header = struct.pack(HEADER_FMT, VERSION, flags, part, total, msg_id, len(chunk), _fingerprint(chunk))
    body = header + chunk
    return salt + _xor(body, _keystream(password, salt, len(body)))


# ============================== الإخفاء ==============================
@dataclass
class EmbedResult:
    image: np.ndarray
    level: int
    block: int
    compressed: bool
    message_bytes: int       # حجم النص الأصلي بترميز UTF-8
    stored_bytes: int        # الحجم المخزّن بعد الضغط
    capacity_bytes: int      # سعة الصورة في المستوى المستخدم
    blocks_used: int = 0
    blocks_total: int = 0

def _embed_payload(img: np.ndarray, payload: bytes, password: str, block: int, level: int):
    idx, nb = _slots(img, block, level, password)
    bits = np.unpackbits(np.frombuffer(payload, np.uint8))
    if bits.size > int(nb.sum()):
        raise MessageTooLarge(len(payload) - OVERHEAD, max(0, int(nb.sum()) // 8 - OVERHEAD))
    out = img.copy()
    n_slots = _write_bits(out.reshape(-1), idx, nb, bits)
    per_block = block * block * 3
    return out, -(-n_slots // per_block)

def choose_level(img: np.ndarray, stored_bytes: int, block: int = DEFAULT_BLOCK,
                 max_level: int = DEFAULT_MAX_LEVEL) -> int:
    """أقل مستوى يكفي (أفضل جودة)، وإلا MessageTooLarge بسعة الحد الأعلى"""
    _check_level(max_level)
    for level in range(1, max_level + 1):
        if stored_bytes <= capacity_bytes(img, block, level):
            return level
    raise MessageTooLarge(stored_bytes, capacity_bytes(img, block, max_level))

def embed_image(img: np.ndarray, message: str, password: str, level: int | None = None,
                block: int = DEFAULT_BLOCK, max_level: int = DEFAULT_MAX_LEVEL,
                compress: bool = True) -> EmbedResult:
    """
    يخفي الرسالة في الصورة. level=None يختار أقل مستوى يكفي حتى max_level.
    يرفع MessageTooLarge إذا لم تتسع الرسالة.
    """
    img = _as_bgr(img)
    _check_block(block)
    flags, data = prepare_message(message, compress)
    if level is None:
        level = choose_level(img, len(data), block, max_level)
    _check_level(level)
    if len(data) > capacity_bytes(img, block, level):
        raise MessageTooLarge(len(data), capacity_bytes(img, block, level))
    out, used = _embed_payload(img, _payload(data, password, flags), password, block, level)
    nby, nbx = block_grid(img.shape, block)
    return EmbedResult(out, level, block, bool(flags & FLAG_ZLIB), len(message.encode("utf-8")),
                       len(data), capacity_bytes(img, block, level), used, nby * nbx)


# ============================== الاستخراج ==============================
@dataclass
class Part:
    msg_id: int
    part: int
    total: int
    flags: int
    chunk: bytes
    block: int
    level: int

def _read_part(img: np.ndarray, password: str, block: int, level: int):
    idx, nb = _slots(img, block, level, password)
    flat = img.reshape(-1)
    head = _read_bits(flat, idx, nb, OVERHEAD * 8)
    if head is None:
        return None
    head = np.packbits(head).tobytes()
    salt = head[:SALT_LEN]
    header = _xor(head[SALT_LEN:], _keystream(password, salt, HEADER_LEN))
    version, flags, part, total, msg_id, length, fp = struct.unpack(HEADER_FMT, header)
    if version != VERSION or flags & ~FLAG_ZLIB or not 1 <= part <= total:
        return None
    if length > int(nb.sum()) // 8 - OVERHEAD:
        return None
    raw = np.packbits(_read_bits(flat, idx, nb, (OVERHEAD + length) * 8)).tobytes()
    body = _xor(raw[SALT_LEN:], _keystream(password, salt, HEADER_LEN + length))
    chunk = body[HEADER_LEN:]
    if _fingerprint(chunk) != fp:
        return None
    return Part(msg_id, part, total, flags, chunk, block, level)

def read_part(img: np.ndarray, password: str) -> Part:
    """يقرأ الجزء المخفي من صورة واحدة. يجرّب أحجام الكتل والمستويات، والبصمة تحسم الصحيح"""
    img = _as_bgr(img)
    for block in BLOCK_SIZES:
        for level in LEVELS:
            part = _read_part(img, password, block, level)
            if part is not None:
                return part
    raise ValueError("كلمة السر خاطئة، أو لا توجد رسالة مخفية، أو أن الصورة عُدّلت بعد الإخفاء")

def assemble(parts: list[Part]) -> str:
    """يجمع الأجزاء بالترتيب ويفك الضغط ويعيد النص"""
    if not parts:
        raise ValueError("لا توجد أجزاء")
    if len({p.msg_id for p in parts}) > 1:
        raise ValueError("الصور تحمل أجزاء من رسائل مختلفة")
    total = parts[0].total
    have = {p.part: p for p in parts}
    missing = [i for i in range(1, total + 1) if i not in have]
    if missing:
        raise ValueError(f"أجزاء ناقصة: {missing} من أصل {total}")
    data = b"".join(have[i].chunk for i in range(1, total + 1))
    if parts[0].flags & FLAG_ZLIB:
        data = zlib.decompress(data)
    return data.decode("utf-8")

def extract_image(img: np.ndarray, password: str) -> str:
    part = read_part(img, password)
    if part.total > 1:
        raise ValueError(f"هذه الصورة تحمل الجزء {part.part} من {part.total}. مرّر كل الأجزاء معاً")
    return assemble([part])

def extract_images(images: list[np.ndarray], password: str) -> str:
    return assemble([read_part(img, password) for img in images])


# ============================== 6: عندما تكون الرسالة أكبر من الصورة ==============================
@dataclass
class FitPlan:
    message_bytes: int
    stored_bytes: int
    compressed: bool
    capacities: dict                     # المستوى ← السعة بالبايت
    max_level: int
    level: int | None                    # أقل مستوى يكفي ضمن الحد الأعلى، أو None
    image_size: tuple = (0, 0)           # (العرض، الارتفاع)
    scale: float | None = None           # معامل التكبير اللازم عند الحد الأعلى
    new_size: tuple | None = None
    parts: int | None = None             # عدد الصور المطلوبة بالحجم نفسه
    notes: list = field(default_factory=list)

    @property
    def fits(self) -> bool:
        return self.level is not None

    def describe(self) -> str:
        lines = [f"حجم الصورة: {self.image_size[0]}×{self.image_size[1]}",
                 f"حجم الرسالة: {self.message_bytes} بايت"
                 + (f" ← بعد الضغط {self.stored_bytes} بايت" if self.compressed else " (الضغط لا يفيد هنا)"),
                 "السعة: " + " | ".join(f"المستوى {lv} ({LEVEL_NAMES[lv]}): {c:,} بايت"
                                        for lv, c in self.capacities.items())]
        if self.fits:
            lines.append(f"النتيجة: الرسالة تتسع في المستوى {self.level} ({LEVEL_NAMES[self.level]}).")
            return "\n".join(lines)
        cap = self.capacities[self.max_level]
        lines.append(f"النتيجة: الرسالة أكبر من السعة حتى المستوى {self.max_level}، "
                     f"ينقصها {self.stored_bytes - cap:,} بايت. الحلول المتاحة:")
        n = 1
        if self.max_level < 3:
            ok = self.stored_bytes <= self.capacities[3]
            lines.append(f"  {n}. رفع الحد الأعلى إلى المستوى 3 (--max-level 3): السعة {self.capacities[3]:,} بايت "
                         + ("وتكفي، لكن التغيير يصل إلى ±7." if ok else "ولا تكفي أيضاً."))
            n += 1
        if self.scale:
            lines.append(f"  {n}. تكبير الصورة ×{self.scale} إلى {self.new_size[0]}×{self.new_size[1]} (الخيار --resize).")
        else:
            lines.append(f"  {n}. تكبير الصورة لا يكفي حتى ×{MAX_UPSCALE:g}، فالرسالة كبيرة جداً لهذه الصورة.")
        n += 1
        if self.parts:
            lines.append(f"  {n}. تقسيم الرسالة على {self.parts} صور بالحجم والتفاصيل نفسها تقريباً (أمر split).")
            n += 1
        lines.append(f"  {n}. اختصار الرسالة، أو اختيار صورة أكبر أو أغنى بالتفاصيل.")
        return "\n".join(lines)

def _upscale_factor(img: np.ndarray, stored_bytes: int, block: int, level: int):
    """أصغر تكبير تتسع معه الرسالة. التكبير يُنعّم الكتل فتقل نسبة الخشنة، لذلك نجرّب ونقيس"""
    H, W = img.shape[:2]
    have = max(capacity_bits(img, block, level), 1)
    s = max(1.05, math.sqrt((stored_bytes + OVERHEAD) * 8 / have))
    while s <= MAX_UPSCALE:
        size = (int(math.ceil(W * s)), int(math.ceil(H * s)))
        big = cv2.resize(img, size, interpolation=cv2.INTER_CUBIC)
        if capacity_bytes(big, block, level) >= stored_bytes:
            return round(s, 2), size
        s *= 1.05
    return None, None

def plan_fit(img: np.ndarray, message: str, block: int = DEFAULT_BLOCK,
             max_level: int = DEFAULT_MAX_LEVEL, compress: bool = True) -> FitPlan:
    """يحسب هل تتسع الرسالة، وإن لم تتسع: كم تكبيراً أو كم صورة تحتاج"""
    img = _as_bgr(img)
    _check_block(block)
    _check_level(max_level)
    flags, data = prepare_message(message, compress)
    caps = {lv: capacity_bytes(img, block, lv) for lv in LEVELS}
    level = next((lv for lv in range(1, max_level + 1) if len(data) <= caps[lv]), None)
    plan = FitPlan(len(message.encode("utf-8")), len(data), bool(flags & FLAG_ZLIB), caps, max_level, level,
                   (img.shape[1], img.shape[0]))
    if level is None:
        plan.scale, plan.new_size = _upscale_factor(img, len(data), block, max_level)
        cap = caps[max_level]
        plan.parts = math.ceil(len(data) / cap) if cap > 0 else None
    return plan

def upscale_to_fit(img: np.ndarray, message: str, block: int = DEFAULT_BLOCK,
                   max_level: int = DEFAULT_MAX_LEVEL, compress: bool = True) -> np.ndarray:
    """يعيد الصورة مكبّرة بأصغر معامل يكفي (أو كما هي إن كانت تكفي)"""
    plan = plan_fit(img, message, block, max_level, compress)
    if plan.fits:
        return _as_bgr(img)
    if plan.scale is None:
        raise MessageTooLarge(plan.stored_bytes, plan.capacities[max_level])
    return cv2.resize(_as_bgr(img), plan.new_size, interpolation=cv2.INTER_CUBIC)

def split_embed(covers: list[np.ndarray], message: str, password: str, block: int = DEFAULT_BLOCK,
                max_level: int = DEFAULT_MAX_LEVEL, compress: bool = True):
    """
    يوزّع الرسالة على عدة صور. يختار أقل مستوى تكفي فيه السعة الكلية،
    ويملأ الصور بالترتيب. يعيد قائمة (رقم الصورة الأصلية، الصورة الناتجة).
    """
    covers = [_as_bgr(c) for c in covers]
    _check_block(block)
    _check_level(max_level)
    flags, data = prepare_message(message, compress)
    for level in range(1, max_level + 1):
        caps = [capacity_bytes(c, block, level) for c in covers]
        if sum(caps) >= len(data):
            break
    else:
        raise MessageTooLarge(len(data), sum(caps))

    plan, pos = [], 0
    for i, cap in enumerate(caps):
        if pos >= len(data) and plan:
            break
        if cap <= 0:
            continue
        plan.append((i, data[pos:pos + cap]))
        pos += cap
    if len(plan) > MAX_PARTS:
        raise ValueError(f"عدد الأجزاء أكبر من {MAX_PARTS}")
    msg_id = int.from_bytes(os.urandom(4), "big")
    out = []
    for part_no, (i, chunk) in enumerate(plan, 1):
        payload = _payload(chunk, password, flags, part_no, len(plan), msg_id)
        stego, _ = _embed_payload(covers[i], payload, password, block, level)
        out.append((i, stego))
    return out, level


# ============================== قياس الجودة ==============================
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)


# ============================== المحاكاة ==============================
def _ar(text: str) -> str:
    """تشكيل النص العربي لرسمه في matplotlib.
    من الإصدار 3.11 يشكّل matplotlib العربية ويرتّبها بنفسه، فنمرّر النص كما هو؛
    وفي الإصدارات الأقدم نستعمل arabic_reshaper و python-bidi (إن توفرتا)."""
    import matplotlib
    if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except ImportError:
        return text

def _bin(v: int) -> str:
    return format(int(v), "08b")

def simulate(img: np.ndarray, message: str, password: str, block: int = DEFAULT_BLOCK,
             level: int | None = None, max_level: int = DEFAULT_MAX_LEVEL,
             out_path: str = "simulation.png", show_steps: bool = True) -> list[str]:
    """
    يشرح كل مرحلة بالأرقام ويرسم لوحة من 4 أجزاء:
    تصنيف الكتل، الكتل المستخدمة بترتيبها، السعة مقابل الرسالة، أماكن التغيير.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    img = _as_bgr(img)
    H, W = img.shape[:2]
    nby, nbx = block_grid(img.shape, block)
    tex = classify_blocks(img, block)
    plan = plan_fit(img, message, block, max_level)
    steps = []
    steps.append(f"1) التقسيم: الصورة {W}×{H} ← {nby}×{nbx} = {nby * nbx:,} كتلة بحجم {block}×{block}"
                 f" (أطراف غير مستخدمة: {H - nby * block} صف و{W - nbx * block} عمود)")
    steps.append(f"2) التصنيف (σ ≥ {TEXTURE_SIGMA}): خشنة {int(tex.sum()):,} ({tex.mean() * 100:.0f}%)"
                 f"، ناعمة {int((~tex).sum()):,}")
    steps.append(f"3) الرسالة: {plan.message_bytes} بايت"
                 + (f" ← بعد الضغط {plan.stored_bytes} بايت" if plan.compressed else " (بلا ضغط)")
                 + f" + {OVERHEAD} بايت (ملح ورأس) = {(plan.stored_bytes + OVERHEAD) * 8:,} بت")
    steps.append("4) السعة: " + " | ".join(f"م{lv}: {c:,} بايت" for lv, c in plan.capacities.items()))

    result = None
    if level is None and not plan.fits:
        steps.append("5) الرسالة لا تتسع:\n" + plan.describe())
    else:
        result = embed_image(img, message, password, level=level, block=block, max_level=max_level)
        steps.append(f"5) المستوى: {result.level} ({LEVEL_NAMES[result.level]})"
                     + (" لأنه أقل مستوى يكفي، فيعطي أفضل جودة" if level is None else " (اختيار يدوي)"))

    # خط يحتوي أشكال الحروف العربية المتصلة (الخط الافتراضي في بعض الأنظمة لا يحتويها)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Tahoma", "sans-serif"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=100)
    tint = np.zeros((nby, nbx, 3))
    tint[tex] = (1.0, 0.55, 0.1)          # برتقالي للخشنة
    tint[~tex] = (0.15, 0.45, 0.95)       # أزرق للناعمة
    rgb = img[..., ::-1].astype(np.float64) / 255
    over = np.kron(tint, np.ones((block, block, 1)))
    view = rgb.copy()
    view[: nby * block, : nbx * block] = 0.6 * rgb[: nby * block, : nbx * block] + 0.4 * over
    ax = axes[0, 1]
    ax.imshow(view)
    if nbx <= 40 and nby <= 40:                       # شبكة الكتل حين تكون مرئية
        for x in range(nbx + 1):
            ax.axvline(x * block - .5, color="white", lw=.6, alpha=.7)
        for y in range(nby + 1):
            ax.axhline(y * block - .5, color="white", lw=.6, alpha=.7)
    ax.set_title(_ar(f"1) التقسيم والتصنيف: برتقالي خشنة ({tex.mean() * 100:.0f}%)، أزرق ناعمة"), fontsize=12)
    ax.axis("off")

    ax = axes[0, 0]
    if result is not None:
        bmap = bits_map(img, block, result.level)
        order = _block_order(nby * nbx, password)
        per = bmap.ravel()[order] * block * block * 3
        start = np.concatenate([[0], np.cumsum(per)[:-1]])
        need_bits = (result.stored_bytes + OVERHEAD) * 8
        used = start < need_bits
        rank = np.full(nby * nbx, np.nan)
        rank[order[used]] = np.arange(int(used.sum()))
        gray = rgb.mean(-1) * 0.45
        ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
        ax.imshow(np.kron(rank.reshape(nby, nbx), np.ones((block, block))), cmap="viridis",
                  alpha=0.9, extent=(0, nbx * block, nby * block, 0))
        first = order[0]
        fy, fx = divmod(int(first), nbx)
        ax.add_patch(Rectangle((fx * block - .5, fy * block - .5), block, block, fill=False, ec="red", lw=2))
        ax.set_title(_ar(f"2) الكتل المستخدمة بترتيب المفتاح: {int(used.sum())} من {nby * nbx} (الأحمر أولها)"),
                     fontsize=12)
    else:
        ax.set_title(_ar("2) الرسالة لا تتسع في هذه الصورة"), fontsize=12, color="#c62828")
        tips = plan.describe().split("الحلول المتاحة:")[-1].strip().split("\n")
        ax.text(0.98, 0.95, _ar("الحلول المتاحة:"), ha="right", va="top", fontsize=13, weight="bold",
                transform=ax.transAxes)
        for i, line in enumerate(tips):
            ax.text(0.98, 0.84 - i * 0.12, _ar(line.strip()), ha="right", va="top", fontsize=10.5,
                    transform=ax.transAxes, wrap=True)
    ax.axis("off")

    ax = axes[1, 1]
    lv_list = list(plan.capacities)
    caps = [plan.capacities[lv] for lv in lv_list]
    colors = ["#2e7d32" if plan.stored_bytes <= c else "#c62828" for c in caps]
    bars = ax.bar([_ar(f"م{lv} {LEVEL_NAMES[lv]}") for lv in lv_list], caps, color=colors)
    ax.axhline(plan.stored_bytes, color="black", ls="--", lw=1.5,
               label=_ar(f"حجم الرسالة المخزّن: {plan.stored_bytes:,} بايت"))
    ax.legend(loc="upper left", fontsize=10)
    ax.set_ylim(0, max(max(caps), plan.stored_bytes) * 1.15)
    for b, c in zip(bars, caps):
        ax.text(b.get_x() + b.get_width() / 2, c, f"{c:,}", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel(_ar("السعة (بايت)"))
    ax.set_title(_ar("3) السعة في كل مستوى مقابل حجم الرسالة (أخضر يكفي، أحمر لا يكفي)"), fontsize=12)

    ax = axes[1, 0]
    if result is not None:
        diff = np.abs(result.image.astype(int) - img.astype(int)).max(-1)
        mx = max(int(diff.max()), 1)
        ax.imshow(cv2.dilate(diff.astype(np.uint8), np.ones((5, 5), np.uint8)), cmap="magma", vmin=0, vmax=mx)
        p = psnr(img, result.image)
        ax.set_title(_ar(f"4) أماكن التغيير (مكبّرة): أقصى تغيير ±{int(diff.max())}، PSNR = {p:.1f} dB"),
                     fontsize=12)
    elif plan.scale is not None:                      # معاينة حل التكبير
        big = upscale_to_fit(img, message, block, max_level)
        ax.imshow(big[..., ::-1])
        ax.set_title(_ar(f"4) الحل بالتكبير ×{plan.scale:.2f}: {W}×{H} ← {big.shape[1]}×{big.shape[0]}"),
                     fontsize=12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    if result is not None:
        bmap = bits_map(img, block, result.level)
        order = _block_order(nby * nbx, password)
        fy, fx = divmod(int(order[0]), nbx)
        b = int(bmap[fy, fx])
        kind = "خشنة" if tex[fy, fx] else "ناعمة"
        steps.append(f"6) الترتيب بالمفتاح: أول كتلة هي ({fy}, {fx}) أي البكسل ({fy * block}, {fx * block})"
                     f"، وهي {kind} فتحمل {b} بت في كل قناة")
        y0, x0 = fy * block, fx * block
        for px in range(2):
            for ch, name in enumerate("BGR"):
                before = int(img[y0, x0 + px, ch])
                after = int(result.image[y0, x0 + px, ch])
                steps.append(f"     البكسل ({y0}, {x0 + px}) القناة {name}: {before:3d} = {_bin(before)}"
                             f" ← {after:3d} = {_bin(after)} (آخر {b} بت = {_bin(after)[-b:]})")
        diff = np.abs(result.image.astype(int) - img.astype(int))
        steps.append(f"7) الجودة: PSNR = {psnr(img, result.image):.1f} dB، أقصى تغيير ±{int(diff.max())}"
                     f"، بكسلات تغيّرت {np.mean(diff.max(-1) > 0) * 100:.2f}%")
        got = extract_image(result.image, password)
        steps.append(f"8) الاستخراج بكلمة السر نفسها: {'مطابق للرسالة' if got == message else 'غير مطابق'}")
        try:
            extract_image(result.image, password + "x")
            steps.append("9) كلمة سر خاطئة: استُخرج نص! (غير متوقع)")
        except ValueError:
            steps.append("9) كلمة سر خاطئة: رُفض الاستخراج")
    steps.append(f"اللوحة: {out_path}")
    if show_steps:
        print("\n".join(steps))
    return steps


# ============================== الملفات وسطر الأوامر ==============================
def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"تعذّر قراءة الصورة: {path}")
    return img

def write_image(path: str, img: np.ndarray):
    if not path.lower().endswith((".png", ".bmp")):
        raise ValueError("احفظ الناتج بصيغة PNG أو BMP، فصيغة JPG تضغط الصورة وتُتلف البتات المخفية")
    if not cv2.imwrite(path, img):
        raise IOError(f"تعذّر حفظ الملف: {path}")

def _read_message(args) -> str:
    if getattr(args, "file", None):
        with open(args.file, encoding="utf-8") as f:
            return f.read()
    if getattr(args, "text", None) is not None:
        return args.text
    return sys.stdin.read().rstrip("\n")

def _password(args) -> str:
    return args.password if args.password is not None else getpass.getpass("كلمة السر: ")

def _cmd_capacity(args):
    img = read_image(args.src)
    nby, nbx = block_grid(img.shape, args.block)
    tex = classify_blocks(img, args.block)
    print(f"الصورة: {img.shape[1]}×{img.shape[0]} | الكتل: {nby}×{nbx} = {nby * nbx:,} بحجم {args.block}"
          f" | خشنة {tex.mean() * 100:.0f}% | ناعمة {(1 - tex.mean()) * 100:.0f}%")
    for lv in LEVELS:
        c = capacity_bytes(img, args.block, lv)
        print(f"المستوى {lv} ({LEVEL_NAMES[lv]}): {c:,} بايت ≈ {c // 2:,} حرف عربي ≈ {c:,} حرف إنجليزي"
              f" (قبل الضغط) | أقصى تغيير ±{(1 << LEVELS[lv][1]) - 1}")

def _cmd_plan(args):
    plan = plan_fit(read_image(args.src), _read_message(args), args.block, args.max_level, not args.no_compress)
    print(plan.describe())
    return 0 if plan.fits else 2

def _cmd_embed(args):
    img = read_image(args.src)
    message = _read_message(args)
    pw = _password(args)
    compress = not args.no_compress
    if args.level is None:
        plan = plan_fit(img, message, args.block, args.max_level, compress)
        if not plan.fits:
            if not args.resize:
                print(plan.describe())
                return 2
            img = upscale_to_fit(img, message, args.block, args.max_level, compress)
            print(f"كُبّرت الصورة ×{plan.scale} إلى {img.shape[1]}×{img.shape[0]} لتتسع الرسالة")
    res = embed_image(img, message, pw, args.level, args.block, args.max_level, compress)
    write_image(args.dst, res.image)
    print(f"تم الإخفاء في: {args.dst}")
    print(f"المستوى {res.level} ({LEVEL_NAMES[res.level]}) | الرسالة {res.message_bytes} بايت"
          + (f" ← مضغوطة {res.stored_bytes} بايت" if res.compressed else "")
          + f" | استُخدم {res.stored_bytes + OVERHEAD:,} من {res.capacity_bytes + OVERHEAD:,} بايت"
          f" ({(res.stored_bytes + OVERHEAD) / (res.capacity_bytes + OVERHEAD) * 100:.1f}%)"
          f" | كتل {res.blocks_used:,} من {res.blocks_total:,} | PSNR {psnr(img, res.image):.1f} dB")
    return 0

def _cmd_split(args):
    covers = [read_image(p) for p in args.covers]
    out, level = split_embed(covers, _read_message(args), _password(args), args.block, args.max_level,
                             not args.no_compress)
    os.makedirs(args.out_dir, exist_ok=True)
    for n, (i, img) in enumerate(out, 1):
        path = os.path.join(args.out_dir, f"part_{n}.png")
        write_image(path, img)
        print(f"الجزء {n}/{len(out)} ← {path} (الغلاف: {args.covers[i]})")
    print(f"المستوى {level} ({LEVEL_NAMES[level]}). أرسل الأجزاء كلها، فالاستخراج يحتاجها جميعاً")
    return 0

def _cmd_extract(args):
    pw = _password(args)
    print(extract_images([read_image(p) for p in args.src], pw))
    return 0

def _cmd_simulate(args):
    simulate(read_image(args.src), _read_message(args), _password(args), args.block, args.level,
             args.max_level, args.out)
    return 0

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="إخفاء نص في صورة بتقسيم الكتل وطريقة LSB")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, message=True, level=True):
        p.add_argument("--block", type=int, default=DEFAULT_BLOCK, choices=sorted(BLOCK_SIZES),
                       help="حجم الكتلة (افتراضي 8)")
        if message:
            p.add_argument("--text", help="نص الرسالة")
            p.add_argument("--file", help="ملف نصي UTF-8")
            p.add_argument("--max-level", type=int, default=DEFAULT_MAX_LEVEL, choices=[1, 2, 3],
                           help="أعلى مستوى مسموح عند الاختيار التلقائي (افتراضي 2)")
            p.add_argument("--no-compress", action="store_true", help="تعطيل الضغط")
        if level:
            p.add_argument("--level", type=int, choices=[1, 2, 3], help="مستوى ثابت بدل الاختيار التلقائي")

    p = sub.add_parser("capacity", help="سعة الصورة في كل مستوى")
    p.add_argument("src"); common(p, message=False, level=False)
    p.set_defaults(func=_cmd_capacity)

    p = sub.add_parser("plan", help="هل تتسع الرسالة؟ وما الحلول إن لم تتسع")
    p.add_argument("src"); common(p, level=False)
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser("embed", help="إخفاء رسالة في صورة")
    p.add_argument("src"); p.add_argument("dst", help="الناتج PNG أو BMP")
    common(p); p.add_argument("--password")
    p.add_argument("--resize", action="store_true", help="كبّر الصورة تلقائياً إذا لم تتسع الرسالة")
    p.set_defaults(func=_cmd_embed)

    p = sub.add_parser("split", help="توزيع رسالة كبيرة على عدة صور")
    p.add_argument("covers", nargs="+"); p.add_argument("--out-dir", required=True)
    common(p, level=False); p.add_argument("--password")
    p.set_defaults(func=_cmd_split)

    p = sub.add_parser("extract", help="استخراج الرسالة (صورة واحدة أو كل الأجزاء)")
    p.add_argument("src", nargs="+"); p.add_argument("--password")
    p.set_defaults(func=_cmd_extract)

    p = sub.add_parser("simulate", help="محاكاة مرحلة بمرحلة مع لوحة صور")
    p.add_argument("src"); common(p); p.add_argument("--password")
    p.add_argument("--out", default="simulation.png")
    p.set_defaults(func=_cmd_simulate)

    args = ap.parse_args(argv)
    try:
        return args.func(args) or 0
    except (ValueError, IOError, FileNotFoundError) as err:
        print(f"خطأ: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
