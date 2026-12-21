"""
Experiments for "Hiding Message in an Image Using Block-Based Method".
Every number in the paper comes from this script (results/*.json, figures/*.png).
Run:  python3 experiments2.py
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import skimage
from skimage import io as skio
from skimage.metrics import structural_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "paper"))
import rb_stego as RB                                    # noqa: E402
from experiments import rs_estimate, ws_estimate, spa_estimate, auc   # noqa: E402  (paper 1 detectors)

RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
IMD = os.path.join(HERE, "data", "images")
SKD = os.path.join(os.path.dirname(skimage.__file__), "data")
KEY = "block-key-2026"
SEED = 20261212
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

AR_TEXT = open(os.path.join(os.path.dirname(HERE), "paper", "data", "corpus_ar.txt"), encoding="utf-8").read()


def save(name, obj):
    with open(os.path.join(RES, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


# ------------------------------------------------------------------ data
def load_images():
    out = {}
    for name in ("baboon", "peppers", "fruits", "tulips"):
        out[name] = cv2.imread(os.path.join(IMD, name + ".png"), cv2.IMREAD_COLOR)
    for f, name in (("astronaut.png", "astronaut"), ("coffee.png", "coffee"),
                    ("chelsea.png", "chelsea"), ("motorcycle_left.png", "motorcycle")):
        out[name] = np.ascontiguousarray(skio.imread(os.path.join(SKD, f))[..., :3][..., ::-1])
    return out


def make_crops(imgs, size=128):
    extra = {"ihc": np.ascontiguousarray(skio.imread(os.path.join(SKD, "ihc.png"))[..., :3][..., ::-1])}
    res = []
    for name, im in {**imgs, **extra}.items():
        H, W = im.shape[:2]
        for i in range(H // size):
            for j in range(W // size):
                res.append((f"{name}_{i}_{j}", np.ascontiguousarray(im[i * size:(i + 1) * size, j * size:(j + 1) * size])))
    return res


def message_bytes(n):
    raw = AR_TEXT.encode("utf-8")
    return (raw * (n // len(raw) + 1))[:n]


# ------------------------------------------------------------------ metrics
def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b):
    m = mse(a, b)
    return float("inf") if m == 0 else 10 * math.log10(255 ** 2 / m)


def ssim(a, b):
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def smooth_mask(cover, b=8):
    """Pixels of the least complex half of the blocks (complexity on bits above 4,
    so the same mask is used for every depth k)."""
    cx = RB.block_complexity(cover, b, 4)
    H, W = cover.shape[:2]
    nby, nbx = H // b, W // b
    low = (cx <= np.median(cx)).reshape(nby, nbx)
    m = np.zeros((H, W), bool)
    m[: nby * b, : nbx * b] = np.kron(low, np.ones((b, b), bool))
    return m


def smooth_mse(cover, stego, m):
    d = (stego.astype(np.float64) - cover) ** 2
    return float(d[m].mean())


def detect(img):
    ch = [img[..., c] for c in range(3)]
    return {"RS": float(np.mean([rs_estimate(c) for c in ch])),
            "SPA": float(np.mean([spa_estimate(c) for c in ch])),
            "WS": float(np.mean([ws_estimate(c) for c in ch]))}


def salt(rng):
    return rng.integers(0, 256, RB.SALT_LEN, dtype=np.uint8).tobytes()


# ------------------------------------------------------------------ experiments
def exp_dataset(imgs, crops):
    rows = []
    for n, im in imgs.items():
        cx = RB.block_complexity(im, 8, 1) / (2 * 8 * 7 * 3)       # mean |difference| per pair, in units of 2 levels
        rows.append({"image": n, "H": im.shape[0], "W": im.shape[1],
                     "mean_complexity": float(cx.mean()), "median_complexity": float(np.median(cx))})
    save("dataset", {"images": rows, "n_crops": len(crops), "crop": 128})


def exp_capacity(imgs):
    rows = []
    for n, im in imgs.items():
        r = {"image": n, "pixels": im.shape[0] * im.shape[1]}
        for k in range(1, 5):
            r[f"k{k}_bytes"] = RB.capacity_bytes(im, k, 8)
        rows.append(r)
    save("capacity", rows)


METHODS = [("seq", None), ("scatter", None), ("block-raster", None), ("block-random", None), ("rank", None),
           ("rank", 4)]


def mname(mode, k):
    return f"{mode}" + (f"-k{k}" if k else "")


def exp_quality(imgs):
    """Quality against payload on the eight full images."""
    rng = np.random.default_rng(SEED)
    fixed = [1024, 2048, 3072, 8192]
    rel = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 3.9]
    out = {}
    for n, im in imgs.items():
        m = smooth_mask(im)
        cap1 = RB.capacity_bytes(im, 1, 8)
        sizes = [("B", s) for s in fixed] + [("R", int(r * cap1)) for r in rel]
        for tag, nbytes in sizes:
            key = f"{tag}{nbytes if tag == 'B' else rel[[int(r * cap1) for r in rel].index(nbytes)]}"
            msg = message_bytes(nbytes)
            s = salt(rng)
            for mode, k in METHODS:
                try:
                    st, info = RB.embed(im, msg, KEY, b=8, k=k, mode=mode, salt=s)
                except RB.MessageTooLarge:
                    continue
                ok = RB.extract(st, KEY, blocks=(8,), mode=mode, as_text=False) == msg
                out.setdefault(key, {}).setdefault(mname(mode, k), []).append({
                    "image": n, "bytes": nbytes, "k": info["k"], "bps": info["bits_per_sample"],
                    "mse": mse(im, st), "psnr": psnr(im, st), "ssim": ssim(im, st),
                    "smooth_mse": smooth_mse(im, st, m), "ok": ok})
    summ = {}
    for key, d in out.items():
        summ[key] = {}
        for meth, rows in d.items():
            summ[key][meth] = {f: float(np.mean([r[f] for r in rows])) for f in ("bps", "mse", "psnr", "ssim", "smooth_mse")}
            summ[key][meth]["k"] = sorted({r["k"] for r in rows})
            summ[key][meth]["n"] = len(rows)
            summ[key][meth]["all_ok"] = all(r["ok"] for r in rows)
    save("quality_raw", out)
    save("quality", summ)


def exp_sources(imgs):
    """Baboon and Peppers with 1, 2, 3 KB messages, as in the YUV block paper [S1];
    also the PSNR that the YUV<->RGB integer round trip of [S1] costs by itself."""
    rng = np.random.default_rng(SEED + 1)

    def rgb2yuv(bgr):
        B, G, R = [bgr[..., i].astype(np.int64) for i in range(3)]
        Y = ((66 * R + 129 * G + 25 * B + 128) >> 8) + 16
        U = ((-38 * R - 74 * G + 112 * B + 128) >> 8) + 128
        V = ((112 * R - 94 * G - 18 * B + 128) >> 8) + 128
        return Y, U, V

    def yuv2rgb(Y, U, V):
        C, D, E = Y - 16, U - 128, V - 128
        R = np.clip((298 * C + 409 * E + 128) >> 8, 0, 255)
        G = np.clip((298 * C - 100 * D - 208 * E + 128) >> 8, 0, 255)
        B = np.clip((298 * C + 516 * D + 128) >> 8, 0, 255)
        return np.stack([B, G, R], -1).astype(np.uint8)

    rows = []
    for n in ("baboon", "peppers"):
        im = imgs[n]
        rt = yuv2rgb(*rgb2yuv(im))
        for kb in (1, 2, 3):
            msg = message_bytes(kb * 1024)
            s = salt(rng)
            st, info = RB.embed(im, msg, KEY, salt=s)
            st4, _ = RB.embed(im, msg, KEY, k=4, salt=s)
            rows.append({"image": n, "kb": kb, "k": info["k"], "mse": mse(im, st), "psnr": psnr(im, st),
                         "ssim": ssim(im, st), "psnr_k4": psnr(im, st4), "mse_k4": mse(im, st4),
                         "yuv_roundtrip_psnr": psnr(im, rt), "yuv_roundtrip_mse": mse(im, rt)})
    save("sources_comparison", rows)


def exp_duohide(imgs):
    """Secret sizes of the DuoHide thesis [6] (Lena 512 cover, Table 4.3) on Baboon and Peppers (512 x 512)."""
    rng = np.random.default_rng(SEED + 5)
    sizes_kb = [4.8, 12.5, 32.9, 107, 349, 490, 689]
    rows = []
    for n in ("baboon", "peppers"):
        im = imgs[n]
        for kb in sizes_kb:
            nbytes = int(kb * 1024)
            r = {"image": n, "kb": kb, "ratio": nbytes / im.size}
            try:
                st, info = RB.embed(im, message_bytes(nbytes), KEY, salt=salt(rng))
                r.update({"k": info["k"], "psnr": psnr(im, st), "fits": True})
            except RB.MessageTooLarge:
                r.update({"fits": False})
            rows.append(r)
    save("duohide_comparison", rows)


def exp_blocksize(imgs):
    rng = np.random.default_rng(SEED + 2)
    out = {}
    for n, im in imgs.items():
        m = smooth_mask(im)
        cap1 = RB.capacity_bytes(im, 1, 8)
        for label, nbytes in (("2KB", 2048), ("10%", int(0.1 * cap1)), ("50%", int(0.5 * cap1))):
            msg = message_bytes(nbytes)
            s = salt(rng)
            for b in (4, 8, 16):
                st, info = RB.embed(im, msg, KEY, b=b, salt=s)
                ok = RB.extract(st, KEY, blocks=(b,), as_text=False) == msg
                out.setdefault(label, {}).setdefault(str(b), []).append(
                    {"image": n, "psnr": psnr(im, st), "ssim": ssim(im, st), "smooth_mse": smooth_mse(im, st, m), "ok": ok})
    summ = {lab: {b: {f: float(np.mean([r[f] for r in rows])) for f in ("psnr", "ssim", "smooth_mse")} | {"all_ok": all(r["ok"] for r in rows)}
                  for b, rows in d.items()} for lab, d in out.items()}
    save("blocksize", summ)


def exp_steganalysis(crops):
    rng = np.random.default_rng(SEED + 3)
    rates = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    modes = ["seq", "scatter", "block-random", "rank"]
    cover = [detect(c) for _, c in crops]
    res = {"cover_mean": {d: float(np.mean([c[d] for c in cover])) for d in ("RS", "SPA", "WS")}, "by": {}}
    for a in rates:
        for mode in modes:
            est = []
            for _, c in crops:
                nbytes = int(a * c.size / 8) - RB.OVERHEAD
                st, _ = RB.embed(c, rng.integers(0, 256, nbytes, dtype=np.uint8).tobytes(), KEY, mode=mode, salt=salt(rng))
                est.append(detect(st))
            res["by"][f"{mode}|{a}"] = {**{f"mean_{d}": float(np.mean([e[d] for e in est])) for d in ("RS", "SPA", "WS")},
                                        **{f"auc_{d}": auc([c[d] for c in cover], [e[d] for e in est]) for d in ("RS", "SPA", "WS")}}
    save("steganalysis", res)


def exp_integrity(imgs):
    rng = np.random.default_rng(SEED + 4)
    texts = {"ar": AR_TEXT[:1500], "en": "Hiding message in an image using a block-based method. " * 30}
    exact = total = 0
    for n, im in imgs.items():
        for lang, t in texts.items():
            for mode in RB.MODES:
                st, _ = RB.embed(im, t, KEY, mode=mode, salt=salt(rng))
                total += 1
                exact += RB.extract(st, KEY, mode=mode, blocks=(8,)) == t
    im = imgs["peppers"]
    st, _ = RB.embed(im, texts["ar"], KEY, salt=salt(rng))
    wrong = 0
    for i in range(200):
        try:
            RB.extract(st, f"wrong-key-{i}")
            wrong += 1
        except ValueError:
            pass
    clean = 0
    for n, c in imgs.items():
        try:
            RB.extract(c, KEY)
            clean += 1
        except ValueError:
            pass
    # default extractor (tries b = 8, 4, 16) on a b = 4 and a b = 16 stego image
    other_b = all(RB.extract(RB.embed(im, texts["en"], KEY, b=b, salt=salt(rng))[0], KEY) == texts["en"] for b in (4, 16))
    save("integrity", {"round_trips": total, "exact": exact, "wrong_keys_tested": 200, "wrong_keys_accepted": wrong,
                       "clean_covers_tested": len(imgs), "clean_covers_accepted": clean, "other_block_sizes_found": other_b})


def exp_runtime(imgs):
    im = imgs["peppers"]
    rows = []
    for label, nbytes in (("2 KB", 2048), ("50% of k=1", RB.capacity_bytes(im, 1) // 2), ("k=4 full", RB.capacity_bytes(im, 4))):
        msg = message_bytes(nbytes)
        te, tx = [], []
        for _ in range(7):
            t0 = time.perf_counter(); st, info = RB.embed(im, msg, KEY); te.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); RB.extract(st, KEY, as_text=False); tx.append(time.perf_counter() - t0)
        rows.append({"payload": label, "bytes": nbytes, "k": info["k"], "embed_ms": 1000 * float(np.median(te)),
                     "extract_ms": 1000 * float(np.median(tx))})
    save("runtime", rows)


def fig_locations(imgs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    im = imgs["peppers"]
    msg = message_bytes(3072)
    s = b"figsalt!"
    panels = [(im[..., ::-1], "(a) Cover: Peppers 512 x 512")]
    cx = RB.block_complexity(im, 8, 1).reshape(64, 64)
    panels.append((np.log1p(cx), "(b) Block complexity (brighter = busier)"))
    for mode, title in (("seq", "(c) Sequential LSB"), ("block-random", "(d) Blocks in key order"), ("rank", "(e) Proposed: ranked blocks")):
        st, _ = RB.embed(im, msg, KEY, mode=mode, salt=s)
        ch = (st != im).any(-1)
        vis = im[..., ::-1].astype(float) / 255 * 0.35 + 0.65
        vis[ch] = (0.85, 0.1, 0.1)
        panels.append((vis, title + f": {int(ch.sum()):,} px changed"))
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9), dpi=150)
    for a, (p, t) in zip(ax, panels):
        a.imshow(p, cmap="magma" if p.ndim == 2 else None, interpolation="nearest")
        a.set_title(t, fontsize=8.5)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_locations.png"))
    plt.close(fig)


def fig_testimages(imgs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    names = {"baboon": "Baboon", "peppers": "Peppers", "fruits": "Fruits", "tulips": "Tulips",
             "astronaut": "Astronaut", "coffee": "Coffee", "chelsea": "Chelsea", "motorcycle": "Motorcycle"}
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.4), dpi=150)
    for a, (k, im) in zip(ax.ravel(), imgs.items()):
        a.imshow(im[..., ::-1])
        a.set_title(f"({'abcdefgh'[list(imgs).index(k)]}) {names[k]}, {im.shape[0]} x {im.shape[1]}", fontsize=10)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_testimages.png"))
    plt.close(fig)


def fig_visual(imgs):
    """Cover, three stego images (RB-LSB) and histograms for Baboon and Peppers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    rows = []
    fig, ax = plt.subplots(2, 5, figsize=(19, 7.6), dpi=130, gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.25]})
    for r, n in enumerate(("baboon", "peppers")):
        im = imgs[n]
        cap1 = RB.capacity_bytes(im, 1)
        cases = [("8 KB message", 8192), ("1.5 bits/sample", int(1.5 * cap1)), ("3.9 bits/sample", int(3.9 * cap1))]
        ax[r, 0].imshow(im[..., ::-1]); ax[r, 0].set_title(f"({'ab'[r]}1) {n.capitalize()}: cover", fontsize=10)
        stegos = []
        for c, (lab, nb) in enumerate(cases, start=1):
            st, info = RB.embed(im, message_bytes(nb), KEY, salt=b"visual!!")
            assert RB.extract(st, KEY, as_text=False) == message_bytes(nb)
            p, s = psnr(im, st), ssim(im, st)
            rows.append({"image": n, "case": lab, "bytes": nb, "k": info["k"], "psnr": p, "ssim": s})
            stegos.append((lab, info["k"], st))
            ax[r, c].imshow(st[..., ::-1])
            ax[r, c].set_title(f"({'ab'[r]}{c + 1}) Stego, {lab} (k = {info['k']})\nPSNR {p:.2f} dB, SSIM {s:.4f}", fontsize=10)
        for a in ax[r, :4]:
            a.axis("off")
        h = ax[r, 4]
        bins = np.arange(257)
        h.plot(bins[:-1], np.bincount(im[..., 2].ravel(), minlength=256), color="0.25", lw=1.4, label="Cover")
        for (lab, k, st), col in zip(stegos[1:], ("tab:blue", "tab:red")):
            h.plot(bins[:-1], np.bincount(st[..., 2].ravel(), minlength=256), color=col, lw=0.9, alpha=0.85, label=f"Stego, {lab} (k = {k})")
        h.set_title(f"({'ab'[r]}5) Red-channel histogram", fontsize=10)
        h.set_xlabel("Pixel value"); h.set_ylabel("Count"); h.set_xlim(0, 255)
        h.legend(fontsize=8, frameon=False)
        h.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_visual.png"))
    plt.close(fig)
    save("visual", rows)


def main():
    t0 = time.time()
    imgs = load_images()
    crops = make_crops(imgs)
    print("images", len(imgs), "crops", len(crops))
    exp_dataset(imgs, crops); print("dataset", round(time.time() - t0, 1))
    exp_capacity(imgs); print("capacity", round(time.time() - t0, 1))
    exp_quality(imgs); print("quality", round(time.time() - t0, 1))
    exp_sources(imgs); print("sources", round(time.time() - t0, 1))
    exp_duohide(imgs); print("duohide", round(time.time() - t0, 1))
    exp_blocksize(imgs); print("blocksize", round(time.time() - t0, 1))
    exp_integrity(imgs); print("integrity", round(time.time() - t0, 1))
    exp_runtime(imgs); print("runtime", round(time.time() - t0, 1))
    fig_locations(imgs); print("figure", round(time.time() - t0, 1))
    fig_testimages(imgs); fig_visual(imgs); print("figures", round(time.time() - t0, 1))
    exp_steganalysis(crops); print("steganalysis", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
