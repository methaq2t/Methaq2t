"""
Experiments of paper 5: dynamic quadtree partitioning + message compression for
small cover images.  Writes results/*.json and prints short summaries.

Methods (same key, same encryption overhead of 16 bytes, depth limited to 3 bits):
  SEQ    sequential (raster) LSB, smallest uniform depth k that holds the message
  RB     fixed 8 x 8 blocks ranked by complexity, smallest uniform k (rb_stego)
  RB4    the same with fixed 4 x 4 blocks
  DQ     proposed: dynamic quadtree + message-driven depth map, no compression
  RB+C   RB with the message packed by msg_codec
  DQ+C   proposed with compression

python3 experiments5.py            # about 2-3 minutes
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from skimage.metrics import structural_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "block_stego", "RB-LSB_package")
sys.path.insert(0, HERE)
sys.path.insert(0, PKG)
import dq_lsb as D  # noqa: E402
import msg_codec as C  # noqa: E402
import rb_stego as RB  # noqa: E402

KEY = "paper5-key-2027"
SEED = 20270102
IMAGES = ["baboon", "peppers", "splash", "sailboat", "house", "tree", "jellybeans"]
SIZES = [64, 128, 256]
LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8192]
METHODS = ["SEQ", "RB", "RB4", "DQ", "RB+C", "DQ+C"]
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def save(name, obj):
    with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


def load_texts():
    t = {}
    for p in sorted(glob.glob(os.path.join(HERE, "..", "paper4", "texts", "*.txt"))):
        with open(p, encoding="utf-8") as f:
            t[os.path.basename(p)[:-4]] = f.read().strip()
    ar = "\n".join(v for k, v in sorted(t.items()) if k.startswith("ar_"))
    return {"Arabic": ar, "English": t["en_paper2"]}


def load_images():
    d = os.path.join(PKG, "data", "images_sipi")
    return {n: cv2.imread(os.path.join(d, n + ".png")) for n in IMAGES}


def resized(img, side):
    return img if img.shape[0] == side else cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ measures
def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b) ** 2))
    return (math.inf if m == 0 else 10 * math.log10(255 ** 2 / m)), m


def chi2_hist(cover, stego):
    """Chi-square between the stego and cover histograms, as defined by Masud et al."""
    E = np.bincount(cover.reshape(-1), minlength=256).astype(np.float64)
    O = np.bincount(stego.reshape(-1), minlength=256).astype(np.float64)
    k = E > 0
    return float(((O[k] - E[k]) ** 2 / E[k]).sum())


def ssim(a, b):
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def smooth_mask(cover):
    """The smoother half of the samples: lowest 3 x 3 local variance in the cover (method-independent)."""
    f = cover.astype(np.float64)
    var = cv2.blur(f * f, (3, 3)) - cv2.blur(f, (3, 3)) ** 2
    tie = np.random.default_rng(SEED).random(var.size)
    order = np.lexsort((tie, var.reshape(-1)))
    m = np.zeros(var.size, bool)
    m[order[: var.size // 2]] = True
    return m.reshape(cover.shape)


# ------------------------------------------------------------------ methods
def run(method, img, text, salt):
    """Return (stego, info dict) or None when the message does not fit at depth <= 3."""
    packed = method.endswith("+C")
    data = C.pack(text, True)[0] if packed else text.encode("utf-8")
    if method.startswith("DQ"):
        try:
            st, info = D.embed(img, data, KEY, salt=salt)
        except D.MessageTooLarge:
            return None
        ok = D.extract(st, KEY, as_text=False) == data
        return st, {"bytes": len(data), "depth": info["max_depth"], "deep": info["deep_samples"], "ok": ok}
    mode = "seq" if method == "SEQ" else "rank"
    b = 4 if method == "RB4" else 8
    try:
        k = RB.choose_depth(img, len(data), b, mode)
    except RB.MessageTooLarge:
        return None
    if k > D.MAX_DEPTH:
        return None
    st, info = RB.embed(img, data, KEY, b=b, k=k, mode=mode, salt=salt)
    ok = RB.extract(st, KEY, blocks=(b,), mode=mode, as_text=False) == data
    return st, {"bytes": len(data), "depth": k, "deep": info["samples"], "ok": ok}


# ------------------------------------------------------------------ experiments
def exp_partition(imgs):
    rows = []
    for n, img in imgs.items():
        for side in SIZES + [512]:
            im = resized(img, side)
            leaves, _ = D.partition(im)
            area = leaves[:, 2] ** 2
            rows.append({"image": n, "side": side, "top": D.top_side(im.shape), "leaves": int(len(leaves)),
                         "area_share": {int(s): float(area[leaves[:, 2] == s].sum() / area.sum()) for s in (32, 16, 8, 4)},
                         "count": {int(s): int((leaves[:, 2] == s).sum()) for s in (32, 16, 8, 4)}})
    save("partition", rows)
    return rows


def exp_tau(imgs, texts):
    """Split threshold TAU (fraction of the image mean activity): leaves and share of changes in the smoother half."""
    cases = [(256, 2048, False), (256, 8192, False), (128, 4096, True), (128, 2048, False), (64, 1024, True)]
    rows = []
    keep = D.TAU
    for side, L, packed in cases:
        data = C.pack(texts["Arabic"][:L], True)[0] if packed else texts["Arabic"][:L].encode()
        prep = [(resized(img, side),) for img in imgs.values()]
        prep = [(im, smooth_mask(im)) for (im,) in prep]
        for tau in [(1, 1), (1, 2), (1, 4)]:
            D.TAU = tau
            sh, lv = [], []
            for im, sm in prep:
                st, info = D.embed(im, data, KEY, salt=b"tau-test")
                ch = st != im
                sh.append((ch & sm).sum() / ch.sum())
                lv.append(info["leaves"])
            rows.append({"side": side, "chars": L, "packed": packed, "bytes": len(data), "tau": f"{tau[0]}/{tau[1]}",
                         "leaves": float(np.mean(lv)), "smooth_share": float(np.mean(sh))})
    D.TAU = keep
    save("tau", rows)
    return rows


def exp_compression(texts):
    rows = []
    for lang, t in texts.items():
        for L in LENGTHS + [len(t)]:
            m = t[:L]
            p, info = C.pack(m, True)
            rows.append({"lang": lang, "chars": len(m), "utf8": len(m.encode()), "packed": len(p),
                         "method": info["method"], "bpc_utf8": len(m.encode()) / len(m), "bpc_packed": len(p) / len(m)})
    save("compression", rows)
    return rows


def exp_embedding(imgs, texts):
    rng = np.random.default_rng(SEED)
    rows = []
    for side in SIZES:
        for n, img in imgs.items():
            im = resized(img, side)
            smooth = smooth_mask(im)
            for lang, t in texts.items():
                for L in LENGTHS:
                    m = t[:L]
                    salt = rng.bytes(8)
                    for meth in METHODS:
                        r = run(meth, im, m, salt)
                        row = {"side": side, "image": n, "lang": lang, "chars": L, "method": meth, "fits": r is not None}
                        if r:
                            st, info = r
                            p, mse = psnr(im, st)
                            ch = st != im
                            row.update(info, psnr=p, mse=mse, ssim=ssim(im, st), chi2=chi2_hist(im, st),
                                       changed=int(ch.sum()),
                                       smooth_share=float((ch & smooth).sum() / max(1, ch.sum())))
                        rows.append(row)
        print("embedding", side, "done", flush=True)
    save("embedding", rows)
    return rows


def exp_density(imgs):
    """PSNR against payload density (bits per sample) with random payloads, 128 x 128."""
    rng = np.random.default_rng(SEED + 1)
    dens = [round(x, 2) for x in np.arange(0.1, 2.95, 0.1)]
    rows = []
    for n, img in imgs.items():
        im = resized(img, 128)
        N = D.usable_samples(im) - D.HEAD_SAMPLES
        for d in dens:
            nbytes = int(d * N / 8)
            data = rng.bytes(nbytes)
            salt = rng.bytes(8)
            for meth in ["SEQ", "RB", "DQ"]:
                if meth == "DQ":
                    st, info = D.embed(im, data, KEY, salt=salt)
                    depth = info["max_depth"]
                else:
                    mode = "seq" if meth == "SEQ" else "rank"
                    k = RB.choose_depth(im, nbytes, 8, mode)
                    st, _ = RB.embed(im, data, KEY, k=k, mode=mode, salt=salt)
                    depth = k
                rows.append({"image": n, "density": d, "method": meth, "psnr": psnr(im, st)[0], "depth": depth})
    save("density", rows)
    return rows


def exp_smallest(texts):
    """Smallest square colour cover (side step 8) whose DQ-LSB capacity holds the message at depth 1 and at depth 3."""
    rows = []
    for lang, t in texts.items():
        for L in [1024, 4096, 8192, 15416]:
            m = t[:L]
            for packed in (False, True):
                data = C.pack(m, True)[0] if packed else m.encode()
                out = {"lang": lang, "chars": len(m), "packed": packed, "bytes": len(data)}
                for k in (1, 3):
                    side = 16
                    while D.capacity_bytes(np.zeros((side, side, 3), np.uint8), k) < len(data):
                        side += 8
                    out[f"side_k{k}"] = side
                rows.append(out)
    save("smallest", rows)
    return rows


def exp_sources(imgs, texts):
    """Payloads of the sources on the four 512 x 512 covers (English text), DQ and DQ+C."""
    cases = [("Mohammed et al.", 1024), ("Mohammed et al.", 2048), ("Mohammed et al.", 3072),
             ("Yakoob", 2500), ("Masud et al.", 10000), ("Rahman et al.", 16000)]
    rng = np.random.default_rng(SEED + 2)
    big = {n: im for n, im in imgs.items() if im.shape[0] == 512}
    rows = []
    for src, nbytes in cases:
        m = texts["English"][:nbytes]
        for meth in ["RB", "DQ", "DQ+C"]:
            ps, bs = [], []
            for n, im in big.items():
                st, info = run(meth, im, m, rng.bytes(8))
                ps.append(psnr(im, st)[0])
                bs.append(info["bytes"])
            rows.append({"source": src, "payload": nbytes, "method": meth, "psnr": float(np.mean(ps)), "bytes": int(np.mean(bs))})
    # Kareem et al.: Lena 256 x 256 -> our 256 x 256 covers; Gowda: 1 kB and 10 kB texts
    small = {n: resized(im, 256) for n, im in imgs.items()}
    for src, nbytes in [("Kareem et al. (256 x 256)", 1024), ("Gowda (1 kB)", 1024), ("Gowda (10 kB)", 10240)]:
        m = texts["English"][:nbytes]
        for meth in ["RB", "DQ", "DQ+C"]:
            ps = [psnr(im, run(meth, im, m, rng.bytes(8))[0])[0] for im in small.values()]
            rows.append({"source": src, "payload": nbytes, "method": meth, "psnr": float(np.mean(ps)), "cover": 256})
    save("sources", rows)
    return rows


def exp_reliability(imgs, texts):
    rng = np.random.default_rng(SEED + 3)
    wrong = 0
    im = resized(imgs["peppers"], 128)
    st, _ = D.embed(im, texts["Arabic"][:1000], KEY, salt=rng.bytes(8))
    for i in range(200):
        try:
            D.extract(st, f"wrong-{i}")
            wrong += 1
        except ValueError:
            pass
    special = ["", "a", "سلام", "😀 emoji + عربي", "\x00nul", "٠١٢٣ أرقام", "x" * 5000]
    sp_ok = 0
    for s in special:
        st, _ = D.embed(im, s, KEY, salt=rng.bytes(8))
        sp_ok += D.extract(st, KEY) == s
    # the partition is identical in cover and stego at the largest depth
    same = 0
    for n, img in imgs.items():
        for side in SIZES:
            c = resized(img, side)
            st, _ = D.embed(c, rng.bytes(D.capacity_bytes(c) - 64), KEY, salt=rng.bytes(8))
            a, _ = D.partition(c)
            b, _ = D.partition(st)
            same += int(a.shape == b.shape and (a == b).all())
    res = {"wrong_keys_accepted": wrong, "wrong_keys_tried": 200, "special_ok": sp_ok, "special_total": len(special),
           "partition_identical": same, "partition_cases": len(imgs) * len(SIZES)}
    save("reliability", res)
    return res


def exp_time(imgs, texts):
    rng = np.random.default_rng(SEED + 4)
    rows = []
    for side in SIZES + [512]:
        im = resized(imgs["peppers"], side)
        m = texts["Arabic"][:1024]
        for meth in ["RB", "DQ", "DQ+C"]:
            te, tx = [], []
            for _ in range(5):
                t0 = time.perf_counter()
                data = C.pack(m, True)[0] if meth.endswith("+C") else m.encode()
                try:
                    if meth.startswith("DQ"):
                        st, _ = D.embed(im, data, KEY, salt=rng.bytes(8))
                        t1 = time.perf_counter()
                        D.extract(st, KEY, as_text=False)
                    else:
                        st, _ = RB.embed(im, data, KEY, salt=rng.bytes(8))
                        t1 = time.perf_counter()
                        RB.extract(st, KEY, as_text=False)
                except (D.MessageTooLarge, RB.MessageTooLarge):
                    te = None
                    break
                t2 = time.perf_counter()
                te.append(1000 * (t1 - t0))
                tx.append(1000 * (t2 - t1))
            rows.append({"side": side, "method": meth, "embed_ms": float(np.median(te)) if te else None,
                         "extract_ms": float(np.median(tx)) if te else None})
    save("time", rows)
    return rows


def summary(emb):
    import collections
    g = collections.defaultdict(list)
    for r in emb:
        g[(r["lang"], r["side"], r["chars"], r["method"])].append(r)
    for lang in ("Arabic", "English"):
        print(f"\n{lang}: mean PSNR over 7 images (fits/7, max depth)")
        for side in SIZES:
            for L in LENGTHS:
                cells = []
                for meth in METHODS:
                    rs = g[(lang, side, L, meth)]
                    ok = [r for r in rs if r["fits"]]
                    if len(ok) == len(rs):
                        cells.append(f"{meth}:{np.mean([r['psnr'] for r in ok]):6.2f}/{max(r['depth'] for r in ok)}")
                    else:
                        cells.append(f"{meth}: {len(ok)}/7 fit")
                print(f"  {side:3d} {L:5d} " + "  ".join(cells))
    bad = [r for r in emb if r["fits"] and not r["ok"]]
    print("extraction failures:", len(bad), "of", sum(r["fits"] for r in emb))


if __name__ == "__main__":
    t0 = time.time()
    imgs, texts = load_images(), load_texts()
    exp_partition(imgs)
    exp_tau(imgs, texts)
    exp_compression(texts)
    emb = exp_embedding(imgs, texts)
    summary(emb)
    exp_density(imgs)
    exp_smallest(texts)
    exp_sources(imgs, texts)
    print(exp_reliability(imgs, texts))
    exp_time(imgs, texts)
    print(f"done in {time.time() - t0:.0f} s")
