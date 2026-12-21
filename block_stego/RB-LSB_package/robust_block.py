"""
Robust block layer: a short text message that survives resizing and
brightness / contrast / colour changes. Spatial domain, no transform (no DCT).

Why LSB cannot survive these operations
    Resizing recomputes every pixel by interpolation, and brightness / colour
    edits pass every value through a curve, so the low bits are rewritten.
    A bit must therefore live in a quantity these operations keep.

What this layer uses
    1. A RELATIVE grid: the image is divided into G x G blocks whose borders are
       fractions of the height and width, so after resizing (even a stretch)
       each block still covers the same part of the scene.
    2. The mean luminance of each block, minus the mean of its 8 neighbours
       (a block-level high-pass that removes the scene's own brightness and
       slow gradients). A brightness shift cancels in it; contrast scales it.
    3. Spreading: every payload bit owns many key-chosen blocks spread over
       the image, each with a key-chosen sign (+1/-1). The bit is read as the
       SIGN of the correlation sum, so contrast or gamma changes do not flip it.
    4. Informed, texture-weighted embedding: a smooth bump (raised cosine, no
       block edges) is added equally to R, G and B; each bit gets only as much
       change as it needs to reach a safety margin, more in textured blocks and
       less in smooth ones.
    5. The payload is CRC-32 + message, encrypted with a key stream. The
       receiver needs only the key: it tries every grid size and every length
       and keeps the one whose CRC matches; the strength level is not needed.

Capacity is small by nature (tens of bytes for 512 x 512, hundreds for
photos of several megapixels): robustness is bought with redundancy.
"""
from __future__ import annotations

import hashlib
import zlib

import numpy as np

GRIDS = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384)
MIN_CELL = 4.0           # smallest block side, pixels of the cover
CHIPS_MIN = 10           # fewest blocks per payload bit
MARGIN = 2.0             # target correlation per block, grey levels (set by `strength`)
A_MAX = 16.0             # largest mean change of one block, grey levels
WT_MIN = 0.25            # smallest share of the change given to a smooth block
CAP_FLAT = 1.5           # a flat block may change by at most ~1 grey level ...
CAP_PER_SD = 2.0         # ... plus this many times its own std (busy blocks hide more)
CHIPS_GOOD = 24          # preferred blocks per payload bit when the image is large enough
WEIGHTED = False         # optional 1/activity weighting at detection (off: tested worse)
INNER = 1.0              # fraction of a block used for measuring (whole block: consistent after resizing)
TAPER = 0.3              # Tukey window: fraction of the block that is tapered (set by `strength`)
# strength -> (margin, taper): 1 light (best quality), 2 medium, 3 strong (survives halving the size)
STRENGTH = {1: (1.5, 0.3), 2: (2.0, 0.3), 3: (3.0, 0.5)}
CRC_BYTES = 4


class MessageTooLarge(ValueError):
    pass


# ------------------------------------------------------------------ keys
def _kb(key):
    return key.encode("utf-8") if isinstance(key, str) else bytes(key)


def _rng(key, tag):
    d = hashlib.sha256(b"rb-robust|" + tag + b"|" + _kb(key)).digest()
    return np.random.default_rng(int.from_bytes(d[:16], "big"))


def _keystream(key, tag, n):
    base = hashlib.sha256(b"rb-robust|ks|" + tag + b"|" + _kb(key)).digest()
    out = b"".join(hashlib.sha256(base + i.to_bytes(4, "big")).digest() for i in range(-(-n // 32)))
    return np.frombuffer(out[:n], np.uint8)


# ------------------------------------------------------------------ grid
def luminance(img):
    img = img.astype(np.float64)
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def _edges(n, G):
    return np.round(np.arange(G + 1) * n / G).astype(int)


def _inner(a, b):
    m = (b - a) * (1 - INNER) / 2
    i0 = int(np.floor(a + m + 0.5))
    return i0, max(int(np.floor(b - m + 0.5)), i0 + 1)


def _means(Y, G):
    """Mean of the central part of every block (G x G)."""
    H, W = Y.shape
    ys, xs = _edges(H, G), _edges(W, G)
    cs = np.zeros((H + 1, W + 1))
    cs[1:, 1:] = np.cumsum(np.cumsum(Y, 0), 1)
    yi = np.array([_inner(ys[i], ys[i + 1]) for i in range(G)])
    xi = np.array([_inner(xs[j], xs[j + 1]) for j in range(G)])
    y0, y1 = yi[:, :1], yi[:, 1:]
    x0, x1 = xi[:, 0][None], xi[:, 1][None]
    return (cs[y1, x1] - cs[y0, x1] - cs[y1, x0] + cs[y0, x0]) / ((y1 - y0) * (x1 - x0))


def _highpass(M):
    P = np.pad(M, 1, mode="edge")
    nb = sum(P[1 + dy:P.shape[0] - 1 + dy, 1 + dx:P.shape[1] - 1 + dx]
             for dy in (-1, 0, 1) for dx in (-1, 0, 1)) - M
    return M - nb / 8.0


def _weights(Y, G):
    """Detection weight per block: 1 / local activity (std inside the block + 3 grey levels).
    Contrast changes scale every weight alike, so the sign of the sums is unchanged."""
    m = _means(Y, G)
    sd = np.sqrt(np.maximum(_means(Y * Y, G) - m * m, 0))
    if not WEIGHTED:
        return np.ones(G * G)
    return (1.0 / (sd + 3.0)).ravel()


def _layout(G, nbits, key):
    """block -> (payload bit index or -1, chip sign). All blocks are shared by the nbits bits."""
    n = G * G
    perm = _rng(key, b"perm%d" % G).permutation(n)
    chip = _rng(key, b"chip%d" % G).integers(0, 2, n) * 2 - 1
    owner = np.full(n, -1)
    per = n // nbits
    owner[perm[:per * nbits]] = np.arange(per * nbits) % nbits
    return owner, chip


def capacity_bytes(shape, G):
    return max(0, (G * G) // (CHIPS_MIN * 8) - CRC_BYTES)


def _grids_for(shape):
    H, W = shape[:2]
    return [G for G in GRIDS if min(H, W) / G >= MIN_CELL]


def choose_grid(shape, n_bytes):
    """Coarsest grid (largest blocks, most robust to resizing) that holds the message."""
    ok = _grids_for(shape)
    for G in ok:                                       # coarsest grid with enough blocks per bit
        if G * G >= 8 * (n_bytes + CRC_BYTES) * CHIPS_GOOD:
            return G
    for G in ok:
        if n_bytes <= capacity_bytes(shape, G):
            return G
    best = max(ok) if ok else GRIDS[0]
    raise MessageTooLarge(f"{n_bytes} bytes > {capacity_bytes(shape, best)} bytes "
                          f"(robust capacity of a {shape[1]}x{shape[0]} image)")


# ------------------------------------------------------------------ embed / extract
def _shrink(img, f):
    import cv2
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def embed_verified(img, message, key, strength=2):
    """Embed, then check the result before handing it over: the message must be
    extracted from the stego image itself and from a shrunk copy (to 0.75 at
    strength 2, to 0.5 at strength 3). If a grid fails, the next finer grid is
    tried; if none passes, MessageTooLarge is raised instead of returning an
    image whose message would not come back."""
    data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
    first = choose_grid(img.shape, len(data))
    grids = [G for G in _grids_for(img.shape) if G >= first and len(data) <= capacity_bytes(img.shape, G)]
    shrink = {1: 0.75, 2: 0.75, 3: 0.5}[strength]
    for G in grids:
        st, info = embed(img, data, key, G=G, strength=strength)
        try:
            ok = extract(st, key, as_text=False) == data and extract(_shrink(st, shrink), key, as_text=False) == data
        except ValueError:
            ok = False
        if ok:
            info["verified"] = True
            return st, info
    raise MessageTooLarge(f"{len(data)} bytes: too long for robust mode at strength {strength} in a "
                          f"{img.shape[1]}x{img.shape[0]} image (shorten the message or use a larger image)")


def embed(img, message, key, G=None, passes=8, strength=2):
    global MARGIN, TAPER
    MARGIN, TAPER = STRENGTH[strength]
    data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
    if G is None:
        G = choose_grid(img.shape, len(data))
    elif len(data) > capacity_bytes(img.shape, G):
        raise MessageTooLarge(f"{len(data)} bytes > {capacity_bytes(img.shape, G)} bytes at G={G}")
    body = zlib.crc32(data).to_bytes(4, "big") + data
    pb = np.unpackbits(np.frombuffer(body, np.uint8) ^ _keystream(key, b"%d|%d" % (G, len(data)), len(body)))
    bits = pb.astype(np.int64) * 2 - 1                               # +1 / -1
    owner, chip = _layout(G, bits.size, key)
    used = owner >= 0
    own, cj = owner[used], chip[used]
    nper = np.bincount(own, minlength=bits.size).astype(np.float64)

    H, W = img.shape[:2]
    ys, xs = _edges(H, G), _edges(W, G)
    # texture weight per block: more change where the image is busy
    Y0 = luminance(img)
    sd = np.sqrt(np.maximum(_means(Y0 * Y0, G) - _means(Y0, G) ** 2, 0)).ravel()
    # perceptual masking: no change in smooth blocks, more in busy ones, capped by the block's own texture
    wt_all = np.clip((sd + 1.0) / (np.median(sd) + 1.0), WT_MIN, 3.0)
    cap_all = np.minimum(A_MAX, CAP_FLAT + CAP_PER_SD * sd)
    wt = wt_all[used]
    wsum = np.bincount(own, weights=wt, minlength=bits.size)

    def bump(a, b):
        """Tukey window: flat centre, raised-cosine edges that fall to zero (no visible block edges)."""
        n = b - a
        x = (np.arange(n) + 0.5) / n
        w = np.ones(n)
        e = TAPER / 2
        lo, hi = x < e, x > 1 - e
        w[lo] = 0.5 - 0.5 * np.cos(np.pi * x[lo] / e)
        w[hi] = 0.5 - 0.5 * np.cos(np.pi * (1 - x[hi]) / e)
        i0, i1 = _inner(a, b)
        return w / w[i0 - a:i1 - a].mean()           # mean over the measured part = 1
    by = [bump(ys[i], ys[i + 1]) for i in range(G)]
    bx = [bump(xs[j], xs[j + 1]) for j in range(G)]

    out = img.astype(np.float64)
    amp = np.zeros(G * G)                             # accumulated mean change per block
    for _ in range(passes):
        Yc = luminance(np.clip(np.round(out), 0, 255))
        vw = _weights(Yc, G)[used]                     # detection weights, as the receiver will see them
        gain = np.bincount(own, weights=vw * wt, minlength=bits.size) + 1e-12
        target = MARGIN * np.bincount(own, weights=vw, minlength=bits.size)
        Mh = _highpass(_means(Yc, G)).ravel()
        s = np.bincount(own, weights=vw * cj * Mh[used], minlength=bits.size)
        need = target - bits * s                       # missing weighted correlation per bit
        need[need < 0] = 0.0
        step = np.zeros(G * G)
        # spread each bit's missing correlation over its blocks in proportion to texture
        step[used] = bits[own] * cj * wt * need[own] / gain[own]
        new = np.clip(amp + step, -cap_all, cap_all)
        step, amp = new - amp, new
        if not np.any(step):
            break
        D = np.zeros((H, W))
        S = step.reshape(G, G)
        for i in range(G):
            nz = np.nonzero(S[i])[0]
            for j in nz:
                D[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] += S[i, j] * np.outer(by[i], bx[j])
        out += D[..., None]
    stego = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return stego, {"G": G, "bytes": len(data), "chips_per_bit": int(nper.min()),
                   "capacity": capacity_bytes(img.shape, G)}


def extract(img, key, grids=GRIDS, as_text=True, return_info=False):
    """Try every grid and every message length; accept the one whose CRC-32 matches."""
    Y = luminance(img)
    for G in grids:
        if min(Y.shape) < 2 * G:                      # blocks would be smaller than 2 pixels
            continue
        Mh = _highpass(_means(Y, G)).ravel() * _weights(Y, G)
        n = G * G
        perm = _rng(key, b"perm%d" % G).permutation(n)
        chip = _rng(key, b"chip%d" % G).integers(0, 2, n) * 2 - 1
        v = (chip * Mh)[perm]                          # chip-weighted values in layout order
        for L in range(1, capacity_bytes(None, G) + 1):
            nbits = 8 * (L + CRC_BYTES)
            per = n // nbits
            s = v[:per * nbits].reshape(per, nbits).sum(0)
            bits = (s > 0).astype(np.uint8)
            body = (np.packbits(bits) ^ _keystream(key, b"%d|%d" % (G, L), L + CRC_BYTES)).tobytes()
            if int.from_bytes(body[:4], "big") == zlib.crc32(body[4:]):
                data = body[4:]
                try:
                    res = data.decode("utf-8") if as_text else data
                except UnicodeDecodeError:
                    continue
                return (res, {"G": G, "length": L}) if return_info else res
    raise ValueError("no robust message found for this key")
