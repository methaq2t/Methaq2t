"""
RB-LSB: ranked-block LSB steganography for text messages.

The cover is divided into non-overlapping b x b blocks.  Every block gets a
complexity score computed only from the bits ABOVE the embedding depth k, so
embedding never changes the score.  Blocks are ranked from the most to the
least complex (ties broken by a key-seeded permutation) and the message fills
them in that order, k bits per colour sample.  k is the smallest depth
(1..4) whose capacity holds the message, so a short message touches only the
busiest blocks of the image with 1-bit changes.

Payload layout (all bits written MSB first):
    salt (8 bytes, clear) || E_K( length (4) || CRC-32 (4) || message )
E_K is a SHA-256 counter-mode keystream derived from the key and the salt.

The receiver needs only the key and the block size; it recomputes the ranking
from the stego image, tries k = 1..4 and accepts the depth whose CRC matches.

Other placement modes (used as baselines in the paper):
    "rank"          proposed: blocks by descending complexity
    "block-raster"  blocks in raster order
    "block-random"  blocks in key-random order
    "seq"           whole image, raster order, no blocks
    "scatter"       whole image, key-random sample order, no blocks
"""
from __future__ import annotations

import hashlib
import os
import struct
import zlib

import numpy as np

SALT_LEN = 8
HDR = struct.Struct(">II")                      # length, crc32
OVERHEAD = SALT_LEN + HDR.size                  # 16 bytes
MAX_K = 4
MODES = ("rank", "block-raster", "block-random", "seq", "scatter")


class MessageTooLarge(ValueError):
    pass


# ------------------------------------------------------------------ keys
def _key_bytes(key) -> bytes:
    return key.encode("utf-8") if isinstance(key, str) else bytes(key)


def _rng(key, tag: str) -> np.random.Generator:
    d = hashlib.sha256(b"rb-lsb|" + tag.encode() + b"|" + _key_bytes(key)).digest()
    return np.random.default_rng(int.from_bytes(d[:16], "big"))


def _keystream(key, salt: bytes, n: int) -> np.ndarray:
    base = hashlib.sha256(b"rb-lsb|ks|" + _key_bytes(key) + b"|" + salt).digest()
    out = b"".join(hashlib.sha256(base + i.to_bytes(8, "big")).digest() for i in range(-(-n // 32)))
    return np.frombuffer(out[:n], np.uint8)


# ------------------------------------------------------------------ blocks
def _as3(img: np.ndarray) -> np.ndarray:
    return img[..., None] if img.ndim == 2 else img


def block_complexity(img: np.ndarray, b: int, k: int) -> np.ndarray:
    """Sum of absolute horizontal and vertical differences inside each block,
    computed on p >> k (bits above the embedding depth).  Row-major blocks."""
    a = _as3(img)
    H, W, C = a.shape
    nby, nbx = H // b, W // b
    u = (a[: nby * b, : nbx * b] >> k).astype(np.int32).reshape(nby, b, nbx, b, C)
    dh = np.abs(np.diff(u, axis=3)).sum(axis=(1, 3, 4))
    dv = np.abs(np.diff(u, axis=1)).sum(axis=(1, 3, 4))
    return (dh + dv).ravel()


def block_order(img: np.ndarray, b: int, k: int, key, mode: str = "rank") -> np.ndarray:
    a = _as3(img)
    nb = (a.shape[0] // b) * (a.shape[1] // b)
    tie = _rng(key, "tie").permutation(nb)
    if mode == "rank":
        return np.lexsort((tie, -block_complexity(a, b, k)))
    if mode == "block-raster":
        return np.arange(nb)
    if mode == "block-random":
        return tie
    raise ValueError(mode)


def sample_positions(img: np.ndarray, b: int, k: int, key, mode: str = "rank") -> np.ndarray:
    """Flat indices (into img.reshape(-1)) of the samples in embedding order."""
    a = _as3(img)
    H, W, C = a.shape
    if mode == "seq":
        return np.arange(H * W * C)
    if mode == "scatter":
        return _rng(key, "scatter").permutation(H * W * C)
    nbx = W // b
    order = block_order(a, b, k, key, mode)
    by, bx = np.divmod(order, nbx)
    base = (by * b * W + bx * b) * C
    s = _rng(key, "within").permutation(b * b * C)          # same visiting order in every block
    dy, rem = np.divmod(s, b * C)
    dx, ch = np.divmod(rem, C)
    offs = (dy * W + dx) * C + ch
    return (base[:, None] + offs[None, :]).ravel()


def n_samples(img: np.ndarray, b: int, mode: str = "rank") -> int:
    a = _as3(img)
    if mode in ("seq", "scatter"):
        return a.size
    return (a.shape[0] // b) * (a.shape[1] // b) * b * b * a.shape[2]


def capacity_bytes(img: np.ndarray, k: int, b: int = 8, mode: str = "rank") -> int:
    return max(0, n_samples(img, b, mode) * k // 8 - OVERHEAD)


def choose_depth(img: np.ndarray, n_bytes: int, b: int = 8, mode: str = "rank") -> int:
    for k in range(1, MAX_K + 1):
        if n_bytes <= capacity_bytes(img, k, b, mode):
            return k
    raise MessageTooLarge(f"{n_bytes} bytes > {capacity_bytes(img, MAX_K, b, mode)} bytes at k={MAX_K}")


# ------------------------------------------------------------------ bit I/O
def _write(flat: np.ndarray, pos: np.ndarray, k: int, data: bytes) -> int:
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    m = -(-bits.size // k)
    bits = np.concatenate([bits, np.zeros(m * k - bits.size, np.uint8)]).reshape(m, k)
    vals = (bits * (1 << np.arange(k - 1, -1, -1))).sum(1).astype(np.uint8)
    p = pos[:m]
    flat[p] = (flat[p] & np.uint8(0xFF ^ ((1 << k) - 1))) | vals
    return m


def _read(flat: np.ndarray, pos: np.ndarray, k: int, n_bytes: int) -> bytes:
    m = -(-n_bytes * 8 // k)
    v = flat[pos[:m]] & ((1 << k) - 1)
    bits = ((v[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8).ravel()[: n_bytes * 8]
    return np.packbits(bits).tobytes()


# ------------------------------------------------------------------ public API
def build_payload(message, key, salt: bytes | None = None) -> bytes:
    data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
    salt = os.urandom(SALT_LEN) if salt is None else salt
    body = HDR.pack(len(data), zlib.crc32(data)) + data
    enc = (np.frombuffer(body, np.uint8) ^ _keystream(key, salt, len(body))).tobytes()
    return salt + enc


def embed(img: np.ndarray, message, key, b: int = 8, k: int | None = None,
          mode: str = "rank", salt: bytes | None = None):
    """Return (stego, info).  k=None picks the smallest depth that fits."""
    payload = build_payload(message, key, salt)
    n_msg = len(payload) - OVERHEAD
    if k is None:
        k = choose_depth(img, n_msg, b, mode)
    elif n_msg > capacity_bytes(img, k, b, mode):
        raise MessageTooLarge(f"{n_msg} bytes > {capacity_bytes(img, k, b, mode)} bytes at k={k}")
    out = np.ascontiguousarray(img).copy()
    flat = out.reshape(-1)
    pos = sample_positions(out, b, k, key, mode)
    m = _write(flat, pos, k, payload)
    per_block = b * b * _as3(img).shape[2]
    info = {"k": k, "samples": m, "blocks": -(-m // per_block) if mode not in ("seq", "scatter") else None,
            "payload_bytes": len(payload), "bits_per_sample": len(payload) * 8 / _as3(img).size}
    return out, info


def extract(stego: np.ndarray, key, blocks=(8, 4, 16), mode: str = "rank", as_text: bool = True):
    """Recover the message; raises ValueError if no (b, k) gives a valid CRC."""
    flat = np.ascontiguousarray(stego).reshape(-1)
    for b in blocks:
        for k in range(1, MAX_K + 1):
            pos = sample_positions(stego, b, k, key, mode)
            head = _read(flat, pos, k, OVERHEAD)
            salt = head[:SALT_LEN]
            ks = _keystream(key, salt, HDR.size)
            length, crc = HDR.unpack((np.frombuffer(head[SALT_LEN:], np.uint8) ^ ks).tobytes())
            if length > capacity_bytes(stego, k, b, mode):
                continue
            raw = _read(flat, pos, k, OVERHEAD + length)
            ks = _keystream(key, salt, HDR.size + length)
            body = (np.frombuffer(raw[SALT_LEN:], np.uint8) ^ ks).tobytes()
            data = body[HDR.size:]
            if zlib.crc32(data) == crc:
                return data.decode("utf-8") if as_text else data
    raise ValueError("no valid message for this key")
