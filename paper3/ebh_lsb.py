"""
EBH-LSB: encrypted, block-ranked, Hamming-coded LSB steganography for text.

Pipeline (sender):
  1. Keys.  Two keys come from the password with PBKDF2-HMAC-SHA256:
       layout key = PBKDF2(password, fixed label)        -> block tie-breaks, visiting order
       cipher key = PBKDF2(password, random 16-byte salt) -> AES-256-GCM
  2. Encryption.  The message is encrypted and authenticated with AES-256-GCM
     (random 12-byte nonce).  GCM is a stream mode, so there is no padding;
     the header is authenticated as associated data.
  3. Blocks.  The cover is cut into b x b blocks.  Each block is scored by the
     absolute differences between neighbouring samples of p >> 1 (bits 1-7),
     so flipping least significant bits never changes the score and the
     receiver rebuilds the same ranking from the stego image.  Blocks are
     visited from the most to the least complex (ties broken by the layout
     key); inside a block the samples are visited in a key-driven order.
  4. Coding.  A 33-byte header (salt, nonce, masked p and length) is written
     with plain 1-bit LSB at the start of that order.  The ciphertext follows,
     coded with the binary Hamming code of length n = 2^p - 1: each group of
     n least significant bits carries p message bits and needs at most one
     flip.  p is the largest value (<= P_MAX) whose groups still fit in the
     first fraction RHO of the ordered samples; p = 1 is plain LSB.

Receiver: password -> layout key -> ranking -> header -> p, length ->
syndromes -> ciphertext -> AES-GCM decryption.  A wrong password or a clean
image fails the GCM tag check instead of returning text.

The "mode" and "p" arguments exist for the baselines of the paper:
  mode "rank" (proposed), "scatter" (key-random samples), "seq" (raster order)
  p=None (automatic, proposed) or a fixed p (p=1: plain LSB replacement).
"""
from __future__ import annotations

import functools
import hashlib
import os

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

SALT_LEN, NONCE_LEN, META_LEN, TAG_LEN = 16, 12, 5, 16
HEADER_LEN = SALT_LEN + NONCE_LEN + META_LEN          # 33 bytes, written with p = 1
HEADER_BITS = 8 * HEADER_LEN
OVERHEAD = HEADER_LEN + TAG_LEN                        # 49 bytes per message
KDF_ITERS = 600_000
P_MAX = 9                                              # n = 511
RHO = 0.5                                              # share of the ordered samples the code may span
MODES = ("rank", "scatter", "seq")


class MessageTooLarge(ValueError):
    pass


# ------------------------------------------------------------------ keys
def _pw(password) -> bytes:
    return password.encode("utf-8") if isinstance(password, str) else bytes(password)


@functools.lru_cache(maxsize=64)
def layout_key(password) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", _pw(password), b"EBH-LSB/layout/v1", KDF_ITERS)


@functools.lru_cache(maxsize=1024)
def cipher_key(password, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", _pw(password), b"EBH-LSB/cipher/v1" + salt, KDF_ITERS)


def _rng(lkey: bytes, tag: str) -> np.random.Generator:
    d = hashlib.sha256(b"EBH-LSB|" + tag.encode() + b"|" + lkey).digest()
    return np.random.default_rng(int.from_bytes(d[:16], "big"))


def _meta_mask(lkey: bytes, salt: bytes, nonce: bytes) -> np.ndarray:
    return np.frombuffer(hashlib.sha256(b"EBH-LSB|meta|" + lkey + salt + nonce).digest()[:META_LEN], np.uint8)


# ------------------------------------------------------------------ blocks and order
def _as3(img):
    return img[..., None] if img.ndim == 2 else img


def block_complexity(img: np.ndarray, b: int = 8, shift: int = 1) -> np.ndarray:
    """Sum of |horizontal| + |vertical| differences of p >> shift inside each block (row-major)."""
    a = _as3(img)
    H, W, C = a.shape
    nby, nbx = H // b, W // b
    u = (a[: nby * b, : nbx * b] >> shift).astype(np.int32).reshape(nby, b, nbx, b, C)
    return (np.abs(np.diff(u, axis=3)).sum(axis=(1, 3, 4)) + np.abs(np.diff(u, axis=1)).sum(axis=(1, 3, 4))).ravel()


def sample_order(img: np.ndarray, lkey: bytes, b: int = 8, mode: str = "rank") -> np.ndarray:
    """Flat indices of the samples in visiting order."""
    a = _as3(img)
    H, W, C = a.shape
    if mode == "seq":
        return np.arange(H * W * C)
    if mode == "scatter":
        return _rng(lkey, "scatter").permutation(H * W * C)
    if mode != "rank":
        raise ValueError(mode)
    nby, nbx = H // b, W // b
    tie = _rng(lkey, "tie").permutation(nby * nbx)
    order = np.lexsort((tie, -block_complexity(a, b)))
    by, bx = np.divmod(order, nbx)
    base = (by * b * W + bx * b) * C
    s = _rng(lkey, "within").permutation(b * b * C)
    dy, rem = np.divmod(s, b * C)
    dx, ch = np.divmod(rem, C)
    return (base[:, None] + ((dy * W + dx) * C + ch)[None, :]).ravel()


# ------------------------------------------------------------------ Hamming coding
def choose_p(body_bits: int, samples: int, rho: float = RHO) -> int:
    """Largest p whose groups fit in rho * samples; p = 1 if only the whole order fits."""
    for p in range(P_MAX, 0, -1):
        if -(-body_bits // p) * ((1 << p) - 1) <= rho * samples:
            return p
    if body_bits <= samples:
        return 1
    raise MessageTooLarge(f"{body_bits} bits > {samples} samples")


def _syndromes(lsb: np.ndarray) -> np.ndarray:
    """lsb: (G, n) array of 0/1.  Syndrome = XOR of the 1-based positions holding a 1."""
    n = lsb.shape[1]
    idx = np.arange(1, n + 1, dtype=np.int32)
    return np.bitwise_xor.reduce(lsb.astype(np.int32) * idx, axis=1)


def _bits_to_ints(bits: np.ndarray, p: int) -> np.ndarray:
    g = -(-bits.size // p)
    bits = np.concatenate([bits, np.zeros(g * p - bits.size, np.uint8)]).reshape(g, p)
    return (bits.astype(np.int32) << np.arange(p - 1, -1, -1)).sum(1)


def _ints_to_bits(v: np.ndarray, p: int) -> np.ndarray:
    return ((v[:, None] >> np.arange(p - 1, -1, -1)) & 1).astype(np.uint8).ravel()


def hamming_embed(flat: np.ndarray, pos: np.ndarray, bits: np.ndarray, p: int) -> int:
    """Write bits into the LSBs at pos (n = 2^p - 1 per group).  Returns the number of flips."""
    n = (1 << p) - 1
    m = _bits_to_ints(bits, p)
    P = pos[: m.size * n].reshape(m.size, n)
    j = _syndromes(flat[P] & 1) ^ m
    rows = np.nonzero(j)[0]
    flat[P[rows, j[rows] - 1]] ^= np.uint8(1)
    return int(rows.size)


def hamming_extract(flat: np.ndarray, pos: np.ndarray, n_bits: int, p: int) -> np.ndarray:
    n = (1 << p) - 1
    g = -(-n_bits // p)
    return _ints_to_bits(_syndromes(flat[pos[: g * n].reshape(g, n)] & 1), p)[:n_bits]


# ------------------------------------------------------------------ public API
def capacity_bytes(img: np.ndarray, b: int = 8, mode: str = "rank") -> int:
    a = _as3(img)
    n = a.size if mode != "rank" else (a.shape[0] // b) * (a.shape[1] // b) * b * b * a.shape[2]
    return max(0, (n - HEADER_BITS) // 8 - TAG_LEN)


def embed(img: np.ndarray, message, password, b: int = 8, mode: str = "rank", p: int | None = None,
          rho: float = RHO, salt: bytes | None = None, nonce: bytes | None = None, encrypt: bool = True):
    """Return (stego, info).  encrypt=False writes the message bytes in clear (experiments only)."""
    data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
    lkey = layout_key(password)
    out = np.ascontiguousarray(img).copy()
    flat = out.reshape(-1)
    pos = sample_order(out, lkey, b, mode)
    salt = os.urandom(SALT_LEN) if salt is None else salt
    nonce = os.urandom(NONCE_LEN) if nonce is None else nonce
    body_len = len(data) + (TAG_LEN if encrypt else 0)
    avail = pos.size - HEADER_BITS
    if p is None:
        p = choose_p(8 * body_len, avail, rho)
    if -(-8 * body_len // p) * ((1 << p) - 1) > avail:
        raise MessageTooLarge(f"{body_len} bytes do not fit with p={p}")
    meta = bytes([p]) + body_len.to_bytes(4, "big")
    body = AESGCM(cipher_key(password, salt)).encrypt(nonce, data, salt + nonce + meta) if encrypt else data
    header = salt + nonce + (np.frombuffer(meta, np.uint8) ^ _meta_mask(lkey, salt, nonce)).tobytes()
    flips = hamming_embed(flat, pos[:HEADER_BITS], np.unpackbits(np.frombuffer(header, np.uint8)), 1)
    n = (1 << p) - 1
    groups = -(-8 * body_len // p)
    flips += hamming_embed(flat, pos[HEADER_BITS:], np.unpackbits(np.frombuffer(body, np.uint8)), p)
    used = HEADER_BITS + groups * n
    a = _as3(img)
    per_block = b * b * a.shape[2]
    info = {"p": p, "n": n, "groups": groups, "samples_used": used, "flips": flips,
            "share_of_order": used / pos.size, "blocks_used": -(-used // per_block) if mode == "rank" else None,
            "payload_bytes": HEADER_LEN + body_len, "bits_per_sample": 8 * (HEADER_LEN + body_len) / a.size}
    return out, info


def read_header(stego: np.ndarray, password, b: int = 8, mode: str = "rank"):
    lkey = layout_key(password)
    flat = np.ascontiguousarray(stego).reshape(-1)
    pos = sample_order(stego, lkey, b, mode)
    head = np.packbits(hamming_extract(flat, pos, HEADER_BITS, 1)).tobytes()
    salt, nonce = head[:SALT_LEN], head[SALT_LEN:SALT_LEN + NONCE_LEN]
    meta = (np.frombuffer(head[SALT_LEN + NONCE_LEN:], np.uint8) ^ _meta_mask(lkey, salt, nonce)).tobytes()
    return flat, pos, salt, nonce, meta


def extract(stego: np.ndarray, password, b: int = 8, mode: str = "rank", as_text: bool = True,
            encrypted: bool = True):
    """Recover the message.  Raises ValueError for a wrong password or an image without a message."""
    flat, pos, salt, nonce, meta = read_header(stego, password, b, mode)
    p, body_len = meta[0], int.from_bytes(meta[1:], "big")
    if not 1 <= p <= P_MAX or body_len < (TAG_LEN if encrypted else 1) or \
            -(-8 * body_len // p) * ((1 << p) - 1) > pos.size - HEADER_BITS:
        raise ValueError("no valid message for this password")
    body = np.packbits(hamming_extract(flat, pos[HEADER_BITS:], 8 * body_len, p)).tobytes()
    if encrypted:
        try:
            body = AESGCM(cipher_key(password, salt)).decrypt(nonce, body, salt + nonce + meta)
        except InvalidTag:
            raise ValueError("no valid message for this password") from None
    return body.decode("utf-8") if as_text else body
