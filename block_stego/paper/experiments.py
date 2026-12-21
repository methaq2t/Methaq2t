#!/usr/bin/env python3
"""
Experiments for the paper "Texture-Adaptive Block-Based LSB Steganography with
Classification Invariance and Payload-Overflow Handling".

Run:  python experiments.py            (writes results/*.json and figures/*.png)
Every number reported in the paper is produced by this script.
"""
import json
import math
import os
import random
import sys
import time
import zlib

import cv2
import numpy as np
import skimage
from scipy import stats
from skimage import io as skio
from skimage.metrics import structural_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import block_stego as BS  # noqa: E402

RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
SKD = os.path.join(os.path.dirname(skimage.__file__), "data")
SOURCES = ["astronaut.png", "chelsea.png", "coffee.png", "hubble_deep_field.jpg",
           "ihc.png", "motorcycle_left.png", "retina.jpg", "rocket.jpg"]
CROP = 256
PW = "paper-key-2026"
SEED = 20261211
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def save(name, obj):
    with open(os.path.join(RES, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


# ------------------------------------------------------------------ data
def load_sources():
    out = {}
    for f in SOURCES:
        im = skio.imread(os.path.join(SKD, f))[..., :3]
        out[f.split(".")[0]] = np.ascontiguousarray(im[..., ::-1])      # RGB -> BGR (as OpenCV)
    return out

def make_crops(srcs):
    res = []
    for name, im in srcs.items():
        H, W = im.shape[:2]
        for i in range(H // CROP):
            for j in range(W // CROP):
                res.append((f"{name}_{i}{j}", np.ascontiguousarray(im[i * CROP:(i + 1) * CROP, j * CROP:(j + 1) * CROP])))
    return res


# ------------------------------------------------------------------ metrics
def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)

def ssim(a, b):
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))

def smooth_mse(cover, stego, block=8):
    """MSE restricted to pixels of blocks the cover classifies as smooth"""
    tex = BS.classify_blocks(cover, block)
    nby, nbx = tex.shape
    m = np.kron(~tex, np.ones((block, block), bool))
    d = (stego[: nby * block, : nbx * block].astype(np.float64) - cover[: nby * block, : nbx * block]) ** 2
    return float(d[m].mean()) if m.any() else 0.0


# ------------------------------------------------------------------ embedders (payload = random bits)
def rand_bytes(rng, nbits):
    return rng.integers(0, 256, (nbits + 7) // 8, dtype=np.uint8).tobytes()

def emb_lsbr_seq(img, nbits, rng):
    flat = img.reshape(-1).copy()
    bits = rng.integers(0, 2, nbits, dtype=np.uint8)
    flat[:nbits] = (flat[:nbits] & 0xFE) | bits
    return flat.reshape(img.shape)

def emb_lsbr_rand(img, nbits, rng):
    flat = img.reshape(-1).copy()
    idx = rng.permutation(flat.size)[:nbits]
    flat[idx] = (flat[idx] & 0xFE) | rng.integers(0, 2, nbits, dtype=np.uint8)
    return flat.reshape(img.shape)

def emb_lsbm_rand(img, nbits, rng):
    flat = img.reshape(-1).astype(np.int16)
    idx = rng.permutation(flat.size)[:nbits]
    bits = rng.integers(0, 2, nbits)
    cur = flat[idx]
    s = rng.choice([-1, 1], nbits)
    s[cur == 0] = 1
    s[cur == 255] = -1
    change = (cur & 1) != bits
    flat[idx[change]] = cur[change] + s[change]
    return flat.astype(np.uint8).reshape(img.shape)

def emb_uniform_k(img, nbits, k, rng):
    flat = img.reshape(-1).copy()
    n = -(-nbits // k)
    if n > flat.size:
        return None
    idx = rng.permutation(flat.size)[:n]
    vals = rng.integers(0, 1 << k, n).astype(np.uint8)
    flat[idx] = (flat[idx] & (0xFF ^ ((1 << k) - 1))) | vals
    return flat.reshape(img.shape)

def emb_proposed(img, nbits, level, rng, block=8):
    out, _ = BS._embed_payload(img, rand_bytes(rng, nbits), PW, block, level)
    return out

def slots_from_map(W, bmap, order, block):
    nby, nbx = bmap.shape
    by, bx = np.divmod(order, nbx)
    base = (by * block * W + bx * block) * 3
    dy, dx, ch = np.meshgrid(np.arange(block), np.arange(block), np.arange(3), indexing="ij")
    offs = ((dy * W + dx) * 3 + ch).ravel()
    idx = (base[:, None] + offs[None, :]).ravel()
    nb = np.repeat(bmap.ravel()[order], block * block * 3)
    return idx, nb

def emb_random_alloc(img, nbits, level, rng, block=8):
    """Ablation: same bit budget per block class as the proposed level, but the
    high-bit blocks are chosen at random instead of by texture"""
    bmap = BS.bits_map(img, block, level)
    perm = rng.permutation(bmap.size)
    rmap = bmap.ravel()[perm].reshape(bmap.shape)
    order = BS._block_order(bmap.size, PW)
    idx, nb = slots_from_map(img.shape[1], rmap, order, block)
    if nbits > nb.sum():
        return None
    out = img.copy()
    BS._write_bits(out.reshape(-1), idx, nb, np.unpackbits(np.frombuffer(rand_bytes(rng, nbits), np.uint8))[:nbits])
    return out


# ------------------------------------------------------------------ structural steganalysis
def _f(G):
    return np.abs(np.diff(G, axis=1)).sum(1)

def rs_estimate(ch):
    """RS analysis (Fridrich, Goljan, Du 2001), mask [0 1 1 0], groups of 4 in rows"""
    x = ch.astype(np.int64)
    W4 = x.shape[1] - x.shape[1] % 4
    g = x[:, :W4].reshape(-1, 4)
    mask = np.array([False, True, True, False])

    def counts(G, flip):
        G2 = G.copy()
        G2[:, mask] = flip(G[:, mask])
        f0, f1 = _f(G), _f(G2)
        return np.mean(f1 > f0), np.mean(f1 < f0)

    def all4(G):
        rm, sm = counts(G, lambda v: v ^ 1)
        rn, sn = counts(G, lambda v: ((v + 1) ^ 1) - 1)
        return rm, sm, rn, sn

    rm0, sm0, rn0, sn0 = all4(g)
    rm1, sm1, rn1, sn1 = all4(g ^ 1)
    d0, d1, dn0, dn1 = rm0 - sm0, rm1 - sm1, rn0 - sn0, rn1 - sn1
    a, b, c = 2 * (d1 + d0), dn0 - dn1 - d1 - 3 * d0, d0 - dn0
    if abs(a) < 1e-12:
        xr = -c / b if b else 0.0
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            xr = -b / (2 * a)
        else:
            r1, r2 = (-b + math.sqrt(disc)) / (2 * a), (-b - math.sqrt(disc)) / (2 * a)
            xr = r1 if abs(r1) < abs(r2) else r2
    return xr / (xr - 0.5) if xr != 0.5 else 1.0

def ws_estimate(ch):
    """Weighted-stego analysis (Fridrich & Goljan 2004; weights of Ker & Boehme 2008)"""
    s = ch.astype(np.float64)
    c = s[1:-1, 1:-1]
    nb = np.stack([s[:-2, 1:-1], s[2:, 1:-1], s[1:-1, :-2], s[1:-1, 2:]])
    F = nb.mean(0)
    w = 1.0 / (5.0 + nb.var(0))
    w /= w.sum()
    sign = 2 * (c.astype(np.int64) & 1) - 1          # s - s_bar
    return float(2 * np.sum(w * sign * (c - F)))

def spa_estimate(ch):
    """Sample pair analysis (Dumitrescu, Wu, Wang 2003), horizontal and vertical pairs"""
    x = ch.astype(np.int64)
    u = np.concatenate([x[:, :-1].ravel(), x[:-1, :].ravel()])
    v = np.concatenate([x[:, 1:].ravel(), x[1:, :].ravel()])
    P = u.size
    ve = (v % 2) == 0
    X = np.count_nonzero((ve & (u < v)) | (~ve & (u > v)))
    Y = np.count_nonzero((ve & (u > v)) | (~ve & (u < v)))
    K = np.count_nonzero((u // 2) == (v // 2))
    a, b, c = 0.5 * K, 2 * X - P, Y - X
    if a == 0:
        return 0.0
    disc = b * b - 4 * a * c
    if disc < 0:
        return float(-b / (2 * a))
    r1, r2 = (-b + math.sqrt(disc)) / (2 * a), (-b - math.sqrt(disc)) / (2 * a)
    return float(r1 if abs(r1) < abs(r2) else r2)

def chi_square_p(img):
    """Westfeld-Pfitzmann chi-square attack on the pooled histogram: high p = embedding likely"""
    h = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    ev, od = h[0::2], h[1::2]
    ex = (ev + od) / 2
    m = ex > 4
    if m.sum() < 2:
        return 0.0
    chi = np.sum((ev[m] - ex[m]) ** 2 / ex[m])
    return float(1 - stats.chi2.cdf(chi, m.sum() - 1))

def detect(img):
    chans = [img[..., k] for k in range(3)]
    return {"RS": float(np.mean([rs_estimate(c) for c in chans])),
            "WS": float(np.mean([ws_estimate(c) for c in chans])),
            "SPA": float(np.mean([spa_estimate(c) for c in chans])),
            "Chi2": chi_square_p(img)}

def auc(cover, stego):
    c, s = np.asarray(cover), np.asarray(stego)
    return float((s[:, None] > c[None, :]).mean() + 0.5 * (s[:, None] == c[None, :]).mean())


# ------------------------------------------------------------------ experiments
def exp_dataset(srcs, crops):
    rows = []
    for name, im in srcs.items():
        H, W = im.shape[:2]
        tex = BS.classify_blocks(im, 8)
        caps = {lv: BS.capacity_bits(im, 8, lv) for lv in (1, 2, 3)}
        rows.append({"image": name, "W": W, "H": H, "crops": sum(c[0].startswith(name + "_") for c in crops),
                     "textured_pct": 100 * float(tex.mean()),
                     **{f"bpp_L{lv}": caps[lv] / (H * W) for lv in caps},
                     **{f"kB_L{lv}": BS.capacity_bytes(im, 8, lv) / 1024 for lv in caps}})
    save("dataset", {"sources": rows, "n_crops": len(crops), "crop": CROP})
    return rows

def exp_capacity(crops):
    out = {}
    for block in (4, 8, 16):
        tex, bpp = [], {1: [], 2: [], 3: []}
        for _, im in crops:
            tex.append(100 * float(BS.classify_blocks(im, block).mean()))
            for lv in (1, 2, 3):
                bpp[lv].append(BS.capacity_bits(im, block, lv) / (im.shape[0] * im.shape[1]))
        out[block] = {"textured_pct_mean": np.mean(tex), "textured_pct_min": np.min(tex), "textured_pct_max": np.max(tex),
                      **{f"bpp_L{lv}_mean": np.mean(bpp[lv]) for lv in bpp},
                      **{f"bpp_L{lv}_min": np.min(bpp[lv]) for lv in bpp},
                      **{f"bpp_L{lv}_max": np.max(bpp[lv]) for lv in bpp}}
    # threshold sensitivity at block 8
    thr = {}
    orig = BS.TEXTURE_SIGMA
    for T in (4, 6, 8, 12, 16):
        BS.TEXTURE_SIGMA = T
        tex = [100 * float(BS.classify_blocks(im, 8).mean()) for _, im in crops]
        b2 = [BS.capacity_bits(im, 8, 2) / CROP ** 2 for _, im in crops]
        thr[T] = {"textured_pct_mean": np.mean(tex), "bpp_L2_mean": np.mean(b2)}
    BS.TEXTURE_SIGMA = orig
    save("capacity", {"by_block": out, "by_threshold": thr})
    return out, thr

def exp_full_capacity_quality(crops):
    """Quality when each level is filled to its full capacity, per block size"""
    rng = np.random.default_rng(SEED)
    out = {}
    for block in (4, 8, 16):
        for lv in (1, 2, 3):
            p, s, mx, sm, ch = [], [], [], [], []
            for _, im in crops:
                nbits = BS.capacity_bits(im, block, lv)
                st = emb_proposed(im, nbits, lv, rng, block)
                d = np.abs(st.astype(int) - im.astype(int))
                p.append(psnr(im, st)); s.append(ssim(im, st)); mx.append(int(d.max()))
                sm.append(smooth_mse(im, st, block)); ch.append(100 * float((d > 0).mean()))
            out[f"b{block}_L{lv}"] = {"psnr": np.mean(p), "psnr_std": np.std(p), "ssim": np.mean(s), "ssim_std": np.std(s),
                                      "max_abs": max(mx), "smooth_mse": np.mean(sm), "changed_pct": np.mean(ch)}
    save("full_capacity_quality", out)
    return out

def exp_equal_payload(crops):
    """Equal-payload comparison: alpha = message bits per colour sample"""
    rng = np.random.default_rng(SEED + 1)
    alphas = [0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
    out = {}
    for a in alphas:
        rec = {m: {"psnr": [], "ssim": [], "smooth_mse": []} for m in ("LSBR", "U2", "U3", "RandAlloc", "Proposed")}
        levels, skipped = [], 0
        for _, im in crops:
            nbits = int(a * im.size)
            lv = next((l for l in (1, 2, 3) if nbits <= BS.capacity_bits(im, 8, l)), None)
            if lv is None:
                skipped += 1
                continue
            levels.append(lv)
            cand = {"LSBR": emb_lsbr_rand(im, nbits, rng) if a <= 1 else None,
                    "U2": emb_uniform_k(im, nbits, 2, rng),
                    "U3": emb_uniform_k(im, nbits, 3, rng),
                    "RandAlloc": emb_random_alloc(im, nbits, lv, rng) if lv > 1 else None,
                    "Proposed": emb_proposed(im, nbits, lv, rng)}
            for m, st in cand.items():
                if st is None:
                    continue
                rec[m]["psnr"].append(psnr(im, st)); rec[m]["ssim"].append(ssim(im, st))
                rec[m]["smooth_mse"].append(smooth_mse(im, st))
        out[a] = {"n": len(levels), "skipped": skipped, "levels": {str(l): levels.count(l) for l in (1, 2, 3)},
                  **{m: {k: (float(np.mean(v)) if v else None) for k, v in r.items()} | {"n": len(r["psnr"])} for m, r in rec.items()}}
    save("equal_payload", out)
    return out

def naive_classify(img, block=8, T=8):
    g = (29 * img[..., 0].astype(np.int64) + 150 * img[..., 1] + 77 * img[..., 2]) >> 8
    nby, nbx = img.shape[0] // block, img.shape[1] // block
    gb = g[: nby * block, : nbx * block].reshape(nby, block, nbx, block).transpose(0, 2, 1, 3).reshape(nby, nbx, -1)
    n = block * block
    s, q = gb.sum(-1), (gb * gb).sum(-1)
    return n * q - s * s >= T * T * n * n

def exp_invariance(crops):
    """Class flips caused by embedding: proposed (upper bits) vs a naive full-precision classifier"""
    rng = np.random.default_rng(SEED + 2)
    out = {}
    for lv in (2, 3):
        smooth_b, tex_b = BS.LEVELS[lv]
        for frac in (0.1, 0.5, 1.0):
            prop_flips = naive_flips = naive_fail = prop_fail = 0
            total_blocks = 0
            for _, im in crops:
                order = BS._block_order((CROP // 8) ** 2, PW)
                # proposed
                nbits = int(frac * BS.capacity_bits(im, 8, lv))
                payload = rng.integers(0, 2, nbits).astype(np.uint8)
                idx, nb = BS._slots(im, 8, lv, PW)
                st = im.copy(); BS._write_bits(st.reshape(-1), idx, nb, payload)
                prop_flips += int((BS.classify_blocks(im) != BS.classify_blocks(st)).sum())
                idx2, nb2 = BS._slots(st, 8, lv, PW)
                rb = BS._read_bits(st.reshape(-1), idx2, nb2, nbits)
                prop_fail += int(rb is None or not np.array_equal(rb, payload))
                # naive: same allocation rule, classifier reads all 8 bits
                nmap = np.where(naive_classify(im), tex_b, smooth_b)
                idx, nb = slots_from_map(CROP, nmap, order, 8)
                nbits_n = int(frac * nb.sum())
                payload = rng.integers(0, 2, nbits_n).astype(np.uint8)
                stn = im.copy(); BS._write_bits(stn.reshape(-1), idx, nb, payload)
                nmap2 = np.where(naive_classify(stn), tex_b, smooth_b)
                naive_flips += int((nmap != nmap2).sum())
                idx2, nb2 = slots_from_map(CROP, nmap2, order, 8)
                rb = BS._read_bits(stn.reshape(-1), idx2, nb2, nbits_n)
                naive_fail += int(rb is None or not np.array_equal(rb, payload))
                total_blocks += nmap.size
            out[f"L{lv}_{int(frac * 100)}"] = {"blocks": total_blocks, "images": len(crops),
                                               "proposed_flips": prop_flips, "proposed_failures": prop_fail,
                                               "naive_flips": naive_flips, "naive_flip_pct": 100 * naive_flips / total_blocks,
                                               "naive_failures": naive_fail}
    # agreement of the two classifiers on covers
    agree = [float((naive_classify(im) == BS.classify_blocks(im)).mean()) for _, im in crops]
    out["cover_agreement_pct"] = 100 * float(np.mean(agree))
    save("invariance", out)
    return out

def exp_steganalysis(crops):
    rng = np.random.default_rng(SEED + 3)
    alphas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    methods = {"LSBR-seq": emb_lsbr_seq, "LSBR-rand": emb_lsbr_rand, "LSBM-rand": emb_lsbm_rand,
               "Proposed": lambda im, n, r: emb_proposed(im, n, 1, r)}
    cover = [detect(im) for _, im in crops]
    res = {"cover_mean": {k: float(np.mean([c[k] for c in cover])) for k in cover[0]},
           "cover_std": {k: float(np.std([c[k] for c in cover])) for k in cover[0]}, "by": {}}
    for m, fn in methods.items():
        for a in alphas:
            st = [detect(fn(im, int(a * im.size), rng)) for _, im in crops]
            res["by"][f"{m}|{a}"] = {
                **{f"mean_{k}": float(np.mean([s[k] for s in st])) for k in st[0]},
                **{f"std_{k}": float(np.std([s[k] for s in st])) for k in st[0]},
                **{f"auc_{k}": auc([c[k] for c in cover], [s[k] for s in st]) for k in st[0]}}
    save("steganalysis", res)
    return res

def exp_compression():
    out = {}
    for lang in ("ar", "en"):
        t = open(os.path.join(HERE, "data", f"corpus_{lang}.txt"), encoding="utf-8").read()
        rows = []
        for n in (32, 64, 128, 256, 512, 1024, 2048, len(t)):
            s = t[:n].encode("utf-8")
            z = zlib.compress(s, 9)
            rows.append({"chars": min(n, len(t)), "bytes": len(s), "zlib": len(z), "ratio": len(z) / len(s),
                         "stored": min(len(z), len(s)), "bytes_per_char": len(s) / min(n, len(t))})
        out[lang] = rows
    rb = np.random.default_rng(SEED).integers(0, 256, 4096, dtype=np.uint8).tobytes()
    out["random_4096"] = {"zlib": len(zlib.compress(rb, 9)), "ratio": len(zlib.compress(rb, 9)) / 4096}
    save("compression", out)
    return out

def rand_ascii(n, seed):
    r = random.Random(seed)
    return "".join(r.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(n))

def exp_upscale(crops):
    out = {}
    sub = crops[::3]
    for r in (1.1, 1.25, 1.5, 2.0, 3.0, 4.0):
        s_meas, s_theo, tex_before, tex_after, ok, psn = [], [], [], [], 0, []
        for k, (_, im) in enumerate(sub):
            cap = BS.capacity_bytes(im, 8, 2)
            stored = int(r * cap)
            msg = rand_ascii(stored, k)
            s, size = BS._upscale_factor(im, stored, 8, 2)
            if s is None:
                continue
            big = cv2.resize(im, size, interpolation=cv2.INTER_CUBIC)
            s_meas.append(s)
            s_theo.append(math.sqrt((stored + BS.OVERHEAD) * 8 / BS.capacity_bits(im, 8, 2)))
            tex_before.append(100 * float(BS.classify_blocks(im).mean())); tex_after.append(100 * float(BS.classify_blocks(big).mean()))
            res = BS.embed_image(big, msg, PW, max_level=2, compress=False)
            ok += int(BS.extract_image(res.image, PW) == msg)
            psn.append(psnr(big, res.image))
        out[r] = {"n": len(s_meas), "scale_mean": np.mean(s_meas), "scale_max": np.max(s_meas),
                  "sqrt_r_mean": np.mean(s_theo), "ratio_mean": float(np.mean(np.array(s_meas) / np.array(s_theo))),
                  "textured_before": np.mean(tex_before), "textured_after": np.mean(tex_after),
                  "roundtrip_ok": ok, "psnr_mean": np.mean(psn)}
    save("upscale", out)
    return out

def exp_split(crops):
    out = {}
    rng = random.Random(SEED)
    pool = [im for _, im in crops]
    for r in (1.5, 2.0, 3.0, 5.0, 8.0):
        trials, parts_used, ok, missing_detected, theo = 0, [], 0, 0, []
        for t in range(10):
            covers = rng.sample(pool, 10)
            cap = BS.capacity_bytes(covers[0], 8, 2)
            msg = rand_ascii(int(r * cap), 1000 + t)
            try:
                parts, level = BS.split_embed(covers, msg, PW, max_level=2, compress=False)
            except BS.MessageTooLarge:
                continue
            trials += 1
            imgs = [p[1] for p in parts]
            parts_used.append(len(imgs))
            caps = sorted((BS.capacity_bytes(c, 8, 2) for c in covers), reverse=True)
            need, n = len(msg), 0
            while need > 0 and n < len(caps):
                need -= caps[n]; n += 1
            theo.append(n)
            rng.shuffle(imgs)
            ok += int(BS.extract_images(imgs, PW) == msg)
            if len(imgs) > 1:
                try:
                    BS.extract_images(imgs[1:], PW)
                except ValueError:
                    missing_detected += 1
        out[r] = {"trials": trials, "parts_mean": float(np.mean(parts_used)), "parts_min_possible_mean": float(np.mean(theo)),
                  "reassembled_ok": ok, "missing_part_detected": missing_detected}
    save("split", out)
    return out

def attack(img, kind, rng):
    if kind == "none":
        return img
    if kind == "png_resave":
        return cv2.imdecode(cv2.imencode(".png", img)[1], cv2.IMREAD_COLOR)
    if kind.startswith("jpeg"):
        q = int(kind[4:])
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    if kind == "brightness+1":
        return np.clip(img.astype(int) + 1, 0, 255).astype(np.uint8)
    if kind == "noise_sigma1":
        return np.clip(np.round(img + rng.normal(0, 1, img.shape)), 0, 255).astype(np.uint8)
    if kind == "resize_0.9":
        return cv2.resize(img, (int(img.shape[1] * 0.9), int(img.shape[0] * 0.9)), interpolation=cv2.INTER_AREA)
    if kind == "crop_1col":
        return np.ascontiguousarray(img[:, 1:])
    if kind == "flip_1_bit":
        out = img.copy(); y, x, c = rng.integers(0, img.shape[0]), rng.integers(0, img.shape[1]), rng.integers(0, 3)
        out[y, x, c] ^= 1
        return out
    raise ValueError(kind)

def exp_integrity(crops):
    rng = np.random.default_rng(SEED + 4)
    msg = open(os.path.join(HERE, "data", "corpus_ar.txt"), encoding="utf-8").read()[:600]
    kinds = ["none", "png_resave", "jpeg95", "jpeg75", "brightness+1", "noise_sigma1", "resize_0.9", "crop_1col", "flip_1_bit"]
    out = {k: {"correct": 0, "rejected": 0, "wrong_output": 0} for k in kinds}
    stegos = []
    for _, im in crops:
        st = BS.embed_image(im, msg, PW).image
        stegos.append(st)
        for k in kinds:
            try:
                got = BS.extract_image(attack(st, k, rng), PW)
                out[k]["correct" if got == msg else "wrong_output"] += 1
            except ValueError:
                out[k]["rejected"] += 1
    wrong_pw = {"trials": 0, "accepted": 0}
    for i in range(200):
        try:
            BS.extract_image(stegos[i % len(stegos)], f"guess-{i}")
            wrong_pw["accepted"] += 1
        except ValueError:
            pass
        wrong_pw["trials"] += 1
    clean = {"trials": 0, "accepted": 0}
    for _, im in crops:
        try:
            BS.extract_image(im, PW)
            clean["accepted"] += 1
        except ValueError:
            pass
        clean["trials"] += 1
    save("integrity", {"attacks": out, "wrong_password": wrong_pw, "clean_cover": clean, "message_chars": len(msg)})
    return out, wrong_pw, clean

def exp_runtime(srcs, crops):
    corpus = open(os.path.join(HERE, "data", "corpus_ar.txt"), encoding="utf-8").read()
    imgs = {"256x256": crops[0][1], "512x512 (astronaut)": srcs["astronaut"], "1000x872 (hubble)": srcs["hubble_deep_field"]}
    out = {}
    for name, im in imgs.items():
        for size in (1024, 16384):
            msg = (corpus * (size // len(corpus.encode()) + 2))
            msg = msg.encode()[:size].decode("utf-8", "ignore")
            msg = msg + rand_ascii(size // 2, 7)          # limit compressibility
            try:
                BS.embed_image(im, msg, PW, max_level=3)
            except BS.MessageTooLarge:
                continue
            te, tx = [], []
            for _ in range(5):
                t0 = time.perf_counter(); r = BS.embed_image(im, msg, PW, max_level=3); te.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); got = BS.extract_image(r.image, PW); tx.append(time.perf_counter() - t0)
                assert got == msg
            out[f"{name}|{len(msg.encode())}"] = {"embed_ms": 1000 * float(np.median(te)), "extract_ms": 1000 * float(np.median(tx)),
                                                  "level": r.level}
    save("runtime", out)
    return out

def fig_example(crops):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    name, im = next(c for c in crops if c[0] == "astronaut_00")
    rng = np.random.default_rng(SEED + 5)
    st = emb_proposed(im, BS.capacity_bits(im, 8, 2), 2, rng)
    tex = BS.classify_blocks(im)
    tint = np.zeros((*tex.shape, 3)); tint[tex] = (1.0, 0.45, 0.1); tint[~tex] = (0.1, 0.45, 0.95)
    rgb = im[..., ::-1] / 255.0
    over = 0.55 * rgb + 0.45 * np.kron(tint, np.ones((8, 8, 1)))
    diff = np.abs(st.astype(int) - im.astype(int)).max(-1)
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9), dpi=150)
    for a, (pic, t) in zip(ax, [(rgb, "(a) Cover (256 x 256)"), (over, "(b) Blocks: textured (orange), smooth (blue)"),
                                (st[..., ::-1] / 255.0, f"(c) Stego, level 2 full: {psnr(im, st):.2f} dB, SSIM {ssim(im, st):.4f}"),
                                (diff, "(d) |stego - cover| (0 to 3, magnified)")]):
        a.imshow(pic, cmap="magma" if pic is diff else None, vmin=0, vmax=3 if pic is diff else None)
        a.set_title(t, fontsize=9); a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_example.png"))
    plt.close(fig)


def main():
    t0 = time.time()
    srcs = load_sources()
    crops = make_crops(srcs)
    print("crops:", len(crops))
    exp_dataset(srcs, crops); print("dataset", time.time() - t0)
    exp_capacity(crops); print("capacity", time.time() - t0)
    exp_full_capacity_quality(crops); print("full quality", time.time() - t0)
    exp_equal_payload(crops); print("equal payload", time.time() - t0)
    exp_invariance(crops); print("invariance", time.time() - t0)
    exp_steganalysis(crops); print("steganalysis", time.time() - t0)
    exp_compression(); print("compression", time.time() - t0)
    exp_upscale(crops); print("upscale", time.time() - t0)
    exp_split(crops); print("split", time.time() - t0)
    exp_integrity(crops); print("integrity", time.time() - t0)
    exp_runtime(srcs, crops); print("runtime", time.time() - t0)
    fig_example(crops); print("figure", time.time() - t0)


if __name__ == "__main__":
    main()
