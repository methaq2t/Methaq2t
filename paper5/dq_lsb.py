"""
DQ-LSB: hiding a text message with dynamic quadtree partitioning, a message-driven
depth map and message compression (aimed at small cover images).

1. Dynamic partitioning.  The cover is cut into T x T blocks (T = 32, or 16 when
   the image is smaller than 128 pixels).  A block is split into four while it is
   larger than 4 x 4 and its activity per pixel is above half the mean activity
   per pixel of the whole image (TAU = 1/2).  Activity = sum of absolute horizontal and vertical differences of
   u = p >> 3 inside the block, per pixel.  The threshold follows the image's own mean,
   so the partition adapts to each image without a tuned constant: smooth regions
   stay in large blocks, edges and texture end in small ones.
   Embedding changes at most the three lowest bits, so u, the partition, the
   ranking and the depth map are identical in the cover and in the stego image.
2. Ranking.  Leaves are visited by descending activity, ties broken by the key;
   inside a leaf the samples (pixels x colour channels) follow a key-driven order.
3. Message-driven depth map.  The first 128 ranked samples carry the 16-byte header
   at one bit each.  For a body of B bits over the remaining N' samples,
   b0 = (B - 1) // N' and E = B - b0 N': the first E ranked samples carry b0 + 1
   bits and the others b0 (at most 3).  A message that fits at one bit per sample
   uses only the busiest samples; a longer one adds a second bit to the busiest
   samples only, instead of doubling the depth of every sample.
4. Compression.  A text message is packed with msg_codec (one-byte Arabic coding +
   best of DEFLATE / LZMA2 / BZIP2, or plain UTF-8 when shorter) before encryption.
5. Payload.  Header = salt (8) || E_K(length (4) || CRC-32 (4)); body = E_K(packed
   message), SHA-256 counter-mode keystream.  A wrong key gives a wrong length or
   a CRC mismatch, and no message.
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "block_stego", "RB-LSB_package"))
import msg_codec as C  # noqa: E402

MIN_SIDE = 4
TAU = (1, 2)                     # split when activity per pixel > TAU * image mean (num, den)
SHIFT = 3                        # partition and ranking from bits 3..7
MAX_DEPTH = 3                    # embedding uses at most bits 0..2
SALT_LEN = 8
LEN_CRC = struct.Struct(">II")
OVERHEAD = SALT_LEN + LEN_CRC.size   # 16-byte header
HEAD_SAMPLES = 8 * OVERHEAD          # header at one bit per sample


class MessageTooLarge(ValueError):
    pass


# ------------------------------------------------------------------ keys
def _kb(key):
    return key.encode("utf-8") if isinstance(key, str) else bytes(key)


def _rng(key, tag):
    d = hashlib.sha256(b"dq-lsb|" + tag.encode() + b"|" + _kb(key)).digest()
    return np.random.default_rng(int.from_bytes(d[:16], "big"))


def _keystream(key, salt, n):
    base = hashlib.sha256(b"dq-lsb|ks|" + _kb(key) + b"|" + salt).digest()
    out = b"".join(hashlib.sha256(base + i.to_bytes(8, "big")).digest() for i in range(-(-n // 32)))
    return np.frombuffer(out[:n], np.uint8)


# ------------------------------------------------------------------ partition
def top_side(shape):
    return 32 if min(shape[:2]) >= 128 else 16


def _integrals(img):
    u = (img >> SHIFT).astype(np.int64)
    dh = np.abs(np.diff(u, axis=1)).sum(axis=2)
    dv = np.abs(np.diff(u, axis=0)).sum(axis=2)
    Ih = np.pad(dh, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    Iv = np.pad(dv, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return Ih, Iv


def _block_sum(Ih, Iv, y, x, s):
    """Sum of |differences| of u inside the s x s block(s) at (y, x)."""
    h = Ih[y + s, x + s - 1] - Ih[y, x + s - 1] - Ih[y + s, x] + Ih[y, x]
    v = Iv[y + s - 1, x + s] - Iv[y, x + s] - Iv[y + s - 1, x] + Iv[y, x]
    return h + v


def partition(img: np.ndarray, top=None):
    """Quadtree leaves (N, 3): y, x, side, and their activity sums (N,).  Integer-exact."""
    a = img if img.ndim == 3 else img[..., None]
    top = top or top_side(a.shape)
    H, W = (a.shape[0] // top) * top, (a.shape[1] // top) * top
    Ih, Iv = _integrals(a[:H, :W])
    total, area = int(Ih[H, W - 1] + Iv[H - 1, W]), H * W
    ys, xs = np.meshgrid(np.arange(0, H, top), np.arange(0, W, top), indexing="ij")
    cur = np.stack([ys.ravel(), xs.ravel()], 1)
    s, leaves, sums = top, [], []
    while cur.size:
        S = _block_sum(Ih, Iv, cur[:, 0], cur[:, 1], s).astype(np.int64)
        split = (S * area * TAU[1] > total * s * s * TAU[0]) if s > MIN_SIDE else np.zeros(len(cur), bool)
        keep = cur[~split]
        leaves.append(np.column_stack([keep, np.full(len(keep), s)]))
        sums.append(S[~split])
        h = s // 2
        c = cur[split]
        cur = np.concatenate([c, c + [0, h], c + [h, 0], c + [h, h]]) if c.size else np.empty((0, 2), np.int64)
        s = h
    return np.concatenate(leaves).astype(np.int64), np.concatenate(sums)


def ranked_samples(img: np.ndarray, key):
    """All usable samples in visiting order, the leaves in that order and their activity."""
    a = img if img.ndim == 3 else img[..., None]
    H, W, Cc = a.shape
    leaves, sums = partition(a)
    act = sums / (leaves[:, 2] ** 2)                     # dyadic rationals: exact in float
    tie = _rng(key, "tie").permutation(len(leaves))
    order = np.lexsort((tie, -act))
    leaves = leaves[order]
    offs = {}
    for s in np.unique(leaves[:, 2]):
        s = int(s)
        perm = _rng(key, f"within{s}").permutation(s * s * Cc)
        dy, rem = np.divmod(perm, s * Cc)
        dx, ch = np.divmod(rem, Cc)
        offs[s] = (dy * W + dx) * Cc + ch
    base = (leaves[:, 0] * W + leaves[:, 1]) * Cc
    samples = np.concatenate([base[i] + offs[int(leaves[i, 2])] for i in range(len(leaves))])
    return samples, leaves, act[order]


def depth_map(n_body_samples: int, body_bits: int) -> np.ndarray:
    if body_bits == 0:
        return np.zeros(n_body_samples, np.int8)
    b0 = (body_bits - 1) // n_body_samples
    if b0 + 1 > MAX_DEPTH:
        raise MessageTooLarge(f"needs {body_bits} bits, capacity {MAX_DEPTH * n_body_samples}")
    e = body_bits - b0 * n_body_samples
    d = np.full(n_body_samples, b0, np.int8)
    d[:e] = b0 + 1
    return d


def usable_samples(img):
    a = img if img.ndim == 3 else img[..., None]
    t = top_side(a.shape)
    return (a.shape[0] // t) * t * (a.shape[1] // t) * t * a.shape[2]


def capacity_bytes(img, depth=MAX_DEPTH):
    """Largest packed message (bytes) at this maximum depth."""
    return max(0, depth * (usable_samples(img) - HEAD_SAMPLES) // 8)


# ------------------------------------------------------------------ bit I/O
def _slots(samples, depths, n_bits):
    d_all = depths.astype(np.int64)
    cum = np.cumsum(d_all)
    m = int(np.searchsorted(cum, n_bits) + 1) if n_bits else 0
    s, d = samples[:m], d_all[:m]
    rep = np.repeat(np.arange(m), d)
    start = np.repeat(np.cumsum(d) - d, d)
    bitpos = np.repeat(d, d) - 1 - (np.arange(rep.size) - start)
    return s, d, rep, bitpos


def _write(flat, samples, depths, data: bytes):
    bits = np.unpackbits(np.frombuffer(data, np.uint8)).astype(np.int64)
    s, d, rep, bitpos = _slots(samples, depths, bits.size)
    vals = np.zeros(rep.size, np.int64)
    vals[: bits.size] = bits
    value = np.zeros(s.size, np.int64)
    np.add.at(value, rep, vals << bitpos)
    mask = (1 << d) - 1
    flat[s] = ((flat[s].astype(np.int64) & ~mask) | value).astype(np.uint8)


def _read(flat, samples, depths, n_bytes):
    n_bits = 8 * n_bytes
    s, d, rep, bitpos = _slots(samples, depths, n_bits)
    bits = ((flat[s].astype(np.int64)[rep] >> bitpos) & 1)[:n_bits].astype(np.uint8)
    return np.packbits(bits).tobytes()


# ------------------------------------------------------------------ public API
def pack_message(message, compress=True):
    if isinstance(message, str):
        return C.pack(message, compress)
    return bytes(message), {"original": len(message), "packed": len(message), "method": "raw bytes"}


def embed(img: np.ndarray, message, key, compress=True, salt=None):
    """Return (stego, info).  message: str (packed with msg_codec) or bytes (hidden as they are)."""
    data, cinfo = pack_message(message, compress)
    salt = os.urandom(SALT_LEN) if salt is None else salt
    ks = _keystream(key, salt, LEN_CRC.size + len(data))
    head = salt + (np.frombuffer(LEN_CRC.pack(len(data), zlib.crc32(data)), np.uint8) ^ ks[:LEN_CRC.size]).tobytes()
    body = (np.frombuffer(data, np.uint8) ^ ks[LEN_CRC.size:]).tobytes()
    samples, leaves, _ = ranked_samples(img, key)
    if samples.size <= HEAD_SAMPLES:
        raise MessageTooLarge("image too small")
    dmap = depth_map(samples.size - HEAD_SAMPLES, 8 * len(body))
    out = np.ascontiguousarray(img).copy()
    flat = out.reshape(-1)
    _write(flat, samples[:HEAD_SAMPLES], np.ones(HEAD_SAMPLES, np.int8), head)
    if body:
        _write(flat, samples[HEAD_SAMPLES:], dmap, body)
    top = int(dmap.max()) if body else 1
    info = {"leaves": int(len(leaves)), "payload_bytes": OVERHEAD + len(body), "max_depth": top,
            "deep_samples": int((dmap == top).sum()) if body else 0,
            "samples_used": HEAD_SAMPLES + int((dmap > 0).sum()), "compression": cinfo}
    return out, info


def extract(stego: np.ndarray, key, as_text=True):
    flat = np.ascontiguousarray(stego).reshape(-1)
    samples, _, _ = ranked_samples(stego, key)
    head = _read(flat, samples[:HEAD_SAMPLES], np.ones(HEAD_SAMPLES, np.int8), OVERHEAD)
    salt = head[:SALT_LEN]
    n_body = samples.size - HEAD_SAMPLES
    ks8 = _keystream(key, salt, LEN_CRC.size)
    length, crc = LEN_CRC.unpack((np.frombuffer(head[SALT_LEN:], np.uint8) ^ ks8).tobytes())
    if 8 * length > MAX_DEPTH * n_body:
        raise ValueError("no valid message for this key")
    dmap = depth_map(n_body, 8 * length)
    raw = _read(flat, samples[HEAD_SAMPLES:], dmap, length) if length else b""
    ks = _keystream(key, salt, LEN_CRC.size + length)
    data = (np.frombuffer(raw, np.uint8) ^ ks[LEN_CRC.size:]).tobytes()
    if zlib.crc32(data) != crc:
        raise ValueError("no valid message for this key")
    return C.unpack(data) if as_text else data
