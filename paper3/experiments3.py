"""
Experiments for "Hiding a Secret and Encrypted Message in an Image Using a
Block-Based Method" (EBH-LSB).  Every number in the paper comes from this script.

Images and crops are the USC-SIPI set of the RB-LSB package
(../block_stego/RB-LSB_package/data/images_sipi).  Run:  python3 experiments3.py
Results: results/*.json, figures: figures/*.png
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import chi2 as chi2_dist

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "block_stego", "RB-LSB_package")
sys.path.insert(0, HERE)
sys.path.insert(0, PKG)
import ebh_lsb as EB                                             # noqa: E402
import run_experiments as P                                      # noqa: E402  (package helpers: images, SSIM, masks)
from steganalysis import rs_estimate, ws_estimate, spa_estimate, auc   # noqa: E402

P.configure("sipi")
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
PW = "EBH-2026-key"
SEED = 20261221

# name: (mode, p, rho, encrypt)   p=None means automatic
METHODS = {
    "SEQ-LSB": ("seq", 1, None),
    "SCATTER-LSB": ("scatter", 1, None),
    "BR-LSB": ("rank", 1, None),
    "H-LSB": ("scatter", None, 1.0),
    "EBH-LSB": ("rank", None, EB.RHO),
}
ABS_KB = (0.5, 1, 2, 4, 8, 16)
REL_BPS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def save(name, obj):
    with open(os.path.join(RES, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


def rnd(rng, n):
    return rng.integers(0, 256, n, dtype=np.uint8).tobytes()


def ncc(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float((a * b).sum() / (a * a).sum())


def seq3(img, data):
    """3-LSB replacement in raster order (the 3-LSB variant of [Mustafa 2023])."""
    out = img.copy().reshape(-1)
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    m = -(-bits.size // 3)
    bits = np.concatenate([bits, np.zeros(3 * m - bits.size, np.uint8)]).reshape(m, 3)
    v = (bits * np.array([4, 2, 1])).sum(1).astype(np.uint8)
    out[:m] = (out[:m] & 0xF8) | v
    return out.reshape(img.shape)


def run(img, data, method, rng, encrypt=True):
    mode, p, rho = METHODS[method]
    st, info = EB.embed(img, data, PW, mode=mode, p=p, rho=rho or EB.RHO,
                        salt=rnd(rng, EB.SALT_LEN), nonce=rnd(rng, EB.NONCE_LEN), encrypt=encrypt)
    return st, info


def quality_row(cover, st, mask):
    d = st.astype(np.float64) - cover
    return {"mse": float(np.mean(d * d)), "psnr": P.psnr(cover, st), "ssim": P.ssim(cover, st),
            "ncc": ncc(cover, st), "changed": int(np.count_nonzero(d)), "smooth_mse": P.smooth_mse(cover, st, mask),
            "max_abs": int(np.abs(d).max())}


# ------------------------------------------------------------------ bound
def max_entropy_distortion(alpha):
    """Smallest mean squared change per sample that can carry alpha bits per sample:
    the maximum-entropy integer change distribution p(k) ~ exp(-lam k^2)."""
    if alpha <= 0:
        return 0.0
    k = np.arange(-40, 41)

    def ent_and_d(lam):
        w = np.exp(-lam * k * k)
        q = w / w.sum()
        nz = q > 0
        return float(-(q[nz] * np.log2(q[nz])).sum()), float((q * k * k).sum())

    lo, hi = 1e-6, 60.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        h, _ = ent_and_d(mid)
        if h > alpha:
            lo = mid
        else:
            hi = mid
    return ent_and_d(math.sqrt(lo * hi))[1]


def psnr_bound(alpha):
    return 10 * math.log10(255 ** 2 / max_entropy_distortion(alpha))


def psnr_lsb(alpha):
    return 10 * math.log10(2 * 255 ** 2 / alpha)


def psnr_hamming(alpha, p):
    """Plain Hamming coding of rate p/(2^p-1) spread over all samples."""
    n = (1 << p) - 1
    flips_per_sample = alpha / p * (1 - 1 / (n + 1))
    return 10 * math.log10(255 ** 2 / flips_per_sample)


# ------------------------------------------------------------------ experiments
def exp_dataset(imgs, crops):
    rows = []
    for n, im in imgs.items():
        rows.append({"image": n, "label": P.LABELS[n], "h": im.shape[0], "w": im.shape[1],
                     "samples": int(im.size), "complexity": float(EB.block_complexity(im).mean() / (2 * 8 * 7 * 3)),
                     "capacity_bytes": EB.capacity_bytes(im)})
    save("dataset", {"images": rows, "n_crops": len(crops), "crop": 128})


def exp_quality(imgs):
    rng = np.random.default_rng(SEED)
    out = {}
    payloads = [("B%g" % kb, lambda im, kb=kb: int(kb * 1024)) for kb in ABS_KB] + \
               [("R%g" % a, lambda im, a=a: int(a * im.size / 8) - EB.OVERHEAD) for a in REL_BPS]
    for key, nbytes in payloads:
        out[key] = {}
        for name, im in imgs.items():
            mask = P.smooth_mask(im)
            n = nbytes(im)
            data = P.message_bytes(n)
            res = {}
            for m in METHODS:
                st, info = run(im, data, m, rng)
                row = quality_row(im, st, mask)
                mode = METHODS[m][0]
                row.update({"p": info["p"], "share": info["share_of_order"], "flips": info["flips"],
                            "ok": EB.extract(st, PW, mode=mode, as_text=False) == data,
                            "bps": 8 * (n + EB.OVERHEAD) / im.size})
                res[m] = row
            st = seq3(im, rnd(rng, n + EB.OVERHEAD))          # same number of (random, encrypted) bytes
            res["SEQ-3LSB"] = quality_row(im, st, mask)
            res["SEQ-3LSB"]["bps"] = 8 * (n + EB.OVERHEAD) / im.size
            out[key][name] = res
        print("quality", key, flush=True)
    save("quality_raw", out)
    summ = {}
    for key, per in out.items():
        summ[key] = {}
        for m in list(METHODS) + ["SEQ-3LSB"]:
            vals = [per[n][m] for n in per]
            summ[key][m] = {f: float(np.mean([v[f] for v in vals])) for f in ("mse", "psnr", "ssim", "ncc", "smooth_mse", "bps", "changed")}
            summ[key][m]["psnr_min"] = float(min(v["psnr"] for v in vals))
            summ[key][m]["psnr_max"] = float(max(v["psnr"] for v in vals))
            if m in METHODS:
                summ[key][m]["p"] = sorted({int(v["p"]) for v in vals})
                summ[key][m]["all_ok"] = all(v["ok"] for v in vals)
                summ[key][m]["share"] = float(np.mean([v["share"] for v in vals]))
            summ[key][m]["smooth_zero_images"] = int(sum(v["smooth_mse"] == 0 for v in vals))
    save("quality", summ)


def exp_rho(imgs):
    """Effect of the code span RHO (share of the ranked order the Hamming groups may use)."""
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for kb in (1, 4, 16):
        out[str(kb)] = {}
        for rho in (0.1, 0.25, 0.5, 0.75, 1.0):
            rows = []
            for name, im in imgs.items():
                mask = P.smooth_mask(im)
                data = P.message_bytes(int(kb * 1024))
                st, info = EB.embed(im, data, PW, rho=rho, salt=rnd(rng, 16), nonce=rnd(rng, 12))
                r = quality_row(im, st, mask)
                r["p"] = info["p"]
                rows.append(r)
            out[str(kb)][str(rho)] = {"psnr": float(np.mean([r["psnr"] for r in rows])),
                                      "ssim_loss": float(np.mean([1 - r["ssim"] for r in rows])),
                                      "smooth_mse": float(np.mean([r["smooth_mse"] for r in rows])),
                                      "p": sorted({int(r["p"]) for r in rows})}
    save("rho", out)


def bit_balance(data):
    b = np.unpackbits(np.frombuffer(data, np.uint8))
    return float(b.mean())


def chi2_attack(img, frac=1.0):
    """Westfeld-Pfitzmann chi-square (pairs-of-values) attack on the first `frac` of the
    samples in raster order, all channels pooled.  Returns (probability of embedding,
    chi-square statistic per degree of freedom).  A low statistic means equalised pairs."""
    flat = np.ascontiguousarray(img).reshape(-1)
    flat = flat[: max(1, int(frac * flat.size))]
    h = np.bincount(flat, minlength=256).astype(np.float64)
    e = (h[0::2] + h[1::2]) / 2
    o = h[0::2]
    k = e > 4
    df = max(int(k.sum()) - 1, 1)
    stat = float(((o[k] - e[k]) ** 2 / e[k]).sum())
    return float(1 - chi2_dist.cdf(stat, df)), stat / df


def exp_encryption(imgs):
    rng = np.random.default_rng(SEED + 2)
    plain = P.message_bytes(4096)
    out = {"plain_ones": bit_balance(plain)}
    # ciphertext balance (AES-GCM output of the same 4 KB)
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    c = AESGCM(EB.cipher_key(PW, rnd(rng, 16))).encrypt(rnd(rng, 12), plain, b"")
    out["cipher_ones"] = bit_balance(c)
    # quality and chi-square with plaintext versus ciphertext, same placement (SEQ-LSB and EBH-LSB)
    rows = {}
    for m in ("SEQ-LSB", "EBH-LSB"):
        for enc in (False, True):
            ps, cs, chi = [], [], []
            for name, im in imgs.items():
                n = int(0.25 * im.size / 8) - EB.OVERHEAD
                data = P.message_bytes(n)
                st, info = run(im, data, m, rng, encrypt=enc)
                ps.append(P.psnr(im, st))
                cs.append(int(np.count_nonzero(st != im)))
                chi.append(chi2_attack(st, 0.1)[0])          # first 10 % of the raster order
            rows[f"{m}|{'cipher' if enc else 'plain'}"] = {"psnr": float(np.mean(ps)), "changed": float(np.mean(cs)),
                                                           "chi2_p": float(np.mean(chi))}
    out["by"] = rows
    out["cover_chi2_p"] = float(np.mean([chi2_attack(im, 0.1)[0] for im in imgs.values()]))
    # overhead in bytes for a 1 KB message
    out["overhead_gcm"] = EB.OVERHEAD
    # run time
    t0 = time.perf_counter()
    for i in range(5):
        EB.cipher_key.__wrapped__(PW, bytes([i]) * 16)
    out["kdf_ms"] = 1000 * (time.perf_counter() - t0) / 5
    big = P.message_bytes(16384)
    t0 = time.perf_counter()
    for _ in range(50):
        AESGCM(bytes(32)).encrypt(bytes(12), big, b"")
    out["aes_gcm_16kb_ms"] = 1000 * (time.perf_counter() - t0) / 50
    im = imgs["peppers"]
    for kb in (2, 16):
        data = P.message_bytes(kb * 1024)
        te, tx = [], []
        for _ in range(5):
            EB.layout_key.cache_clear(); EB.cipher_key.cache_clear()
            t0 = time.perf_counter(); st, _ = EB.embed(im, data, PW); te.append(time.perf_counter() - t0)
            EB.layout_key.cache_clear(); EB.cipher_key.cache_clear()
            t0 = time.perf_counter(); EB.extract(st, PW, as_text=False); tx.append(time.perf_counter() - t0)
        out[f"embed_ms_{kb}kb"] = 1000 * float(np.median(te))
        out[f"extract_ms_{kb}kb"] = 1000 * float(np.median(tx))
    save("encryption", out)


def exp_integrity(imgs):
    rng = np.random.default_rng(SEED + 3)
    texts = {"ar": "اجتماع الفريق الساعة الثامنة مساءً في القاعة الكبرى.", "en": "Meeting at 8 PM in the main hall. Code 7731."}
    exact = total = 0
    for name, im in imgs.items():
        for t in texts.values():
            for m in METHODS:
                st, _ = run(im, t.encode(), m, rng)
                total += 1
                exact += EB.extract(st, PW, mode=METHODS[m][0]) == t
    st, info = EB.embed(imgs["peppers"], texts["ar"], PW)
    wrong = 0
    for i in range(200):
        try:
            EB.extract(st, f"wrong-{i}")
            wrong += 1
        except ValueError:
            pass
    clean = 0
    for im in imgs.values():
        try:
            EB.extract(im, PW)
            clean += 1
        except ValueError:
            pass
    # tamper: flip one used LSB of the body
    lk = EB.layout_key(PW)
    pos = EB.sample_order(st, lk)
    detected = 0
    for i in range(50):
        t = st.copy().reshape(-1)
        t[pos[EB.HEADER_BITS + int(rng.integers(0, info["samples_used"] - EB.HEADER_BITS))]] ^= 1
        try:
            EB.extract(t.reshape(st.shape), PW)
        except ValueError:
            detected += 1
    save("integrity", {"exact": exact, "total": total, "wrong_keys_accepted": wrong, "wrong_keys": 200,
                       "clean_accepted": clean, "clean": len(imgs), "tamper_detected": detected, "tamper": 50})


def exp_steganalysis(crops):
    rng = np.random.default_rng(SEED + 4)
    names = ("SCATTER-LSB", "BR-LSB", "H-LSB", "EBH-LSB")
    cov = {"RS": [], "SPA": [], "WS": [], "CHI": []}
    for _, c in crops:
        d = P.detect(c)
        for k in ("RS", "SPA", "WS"):
            cov[k].append(d[k])
        cov["CHI"].append(-chi2_attack(c)[1])
    out = {"cover_mean": {k: float(np.mean(v)) for k, v in cov.items()}, "by": {}}
    for a in (0.02, 0.05, 0.1, 0.2, 0.3):
        for m in names:
            st_s = {"RS": [], "SPA": [], "WS": [], "CHI": []}
            flips = []
            for _, c in crops:
                n = int(a * c.size / 8) - EB.OVERHEAD
                st, info = run(c, rnd(rng, n), m, rng)
                flips.append(info["flips"] / c.size)
                d = P.detect(st)
                for k in ("RS", "SPA", "WS"):
                    st_s[k].append(d[k])
                st_s["CHI"].append(-chi2_attack(st)[1])
            row = {"change_rate": float(np.mean(flips))}
            for k in st_s:
                row["mean_" + k] = float(np.mean(st_s[k]))
                row["auc_" + k] = float(auc(cov[k], st_s[k]))
            out["by"][f"{m}|{a}"] = row
        print("steganalysis", a, flush=True)
    save("steganalysis", out)


def exp_bound():
    alphas = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    rows = [{"alpha": a, "bound": psnr_bound(a), "lsb": psnr_lsb(a) if a <= 1 else None} for a in alphas]
    # reported results of previous studies whose payload and cover size are stated
    prev = [
        # source, cover, samples, payload bytes, reported PSNR (dB), note
        ("Rahman et al. 2022", "512x512 RGB, 12 images", 786432, 16000, (75.876, 90.676), "Table 5, 16 KB"),
        ("Rahman et al. 2022", "512x512 RGB, Images 1-4", 786432, 4000, (84.223, 88.033), "Table 4, 4 KB"),
        ("Gowda 2016", "1280x780 RGB", 2995200, 1024, (77.15, 77.15), "Table III, LSB, 1 kB"),
        ("Gowda 2016", "1280x780 RGB", 2995200, 10240, (71.14, 71.14), "Table III, LSB, 10 kB"),
        ("Gowda 2016", "1280x780 RGB", 2995200, 102400, (63.25, 63.25), "Table III, LSB, 100 kB"),
        ("Mohammed et al. 2017", "512x512 RGB (Baboon, Peppers)", 786432, 1024, (48.80, 48.94), "Table 6, 1 KB"),
        ("Mohammed et al. 2017", "512x512 RGB (Baboon, Peppers)", 786432, 3072, (45.98, 46.13), "Table 8, 3 KB"),
        ("Al-Bayati 2016", "Lena 512x512 RGB, one of two covers", 786432, 2458, (53.51, 53.67), "Table 4.3, 4.8 KB split"),
        ("Al-Bayati 2016", "Lena 512x512 RGB, one of two covers", 786432, 54784, (39.87, 39.87), "Table 4.3, 107 KB split"),
        ("Qasem 2014", "Lena 512x512 RGB", 786432, 81101, (43.50, 43.50), "Table 5-1, 79.2 KB, Embed-All"),
        ("Yakoob 2025", "Lena 225x224 RGB", 151200, 2500, (55.04, 55.07), "Table V, 2500 B"),
        ("Elhanafi et al. 2022", "COCO 640x427 RGB (PVD)", 819840, 2625, (43.81, 51.89), "Tables 3-5, about 21,000 bits"),
        ("Sabbah 2016", "rice 256x256 grey, full 1-bit", 65536, 8192, (51.16, 51.16), "Table 2.1"),
    ]
    prow = []
    for src, cover, n, b, (lo, hi), note in prev:
        a = 8 * b / n
        prow.append({"source": src, "cover": cover, "samples": n, "bytes": b, "alpha": a, "reported_lo": lo,
                     "reported_hi": hi, "bound": psnr_bound(a), "lsb": psnr_lsb(a) if a <= 1 else None,
                     "excess_hi": hi - psnr_bound(a), "note": note})
    save("bound", {"curve": rows, "previous": prow,
                   "hamming": {p: [psnr_hamming(a, p) for a in alphas] for p in range(1, 10)}})


def exp_previous(imgs):
    """EBH-LSB and SEQ-LSB at the cover size and payload of previous studies (512 x 512 images).
    Payload = total bytes written, overhead included, as in the studies."""
    rng = np.random.default_rng(SEED + 6)
    big = {n: im for n, im in imgs.items() if im.shape[0] == 512}
    cases = [("Mohammed et al. [7]", "1 KB", 1024), ("Mohammed et al. [7]", "2 KB", 2048), ("Mohammed et al. [7]", "3 KB", 3072),
             ("Yakoob [10]", "2,500 B", 2500), ("Elhanafi et al. [12]", "0.0256 bps", int(0.0256 * 786432 / 8)),
             ("Al-Bayati [9]", "4.8 KB over two covers", 2458), ("Al-Bayati [9]", "107 KB over two covers", 54784),
             ("Rahman et al. [4]", "4,000 B", 4000), ("Rahman et al. [4]", "16,000 B", 16000),
             ("Qasem [14]", "79.2 KB", 81101), ("Sabbah [5]", "full 1-bit capacity", 98255 + EB.OVERHEAD)]
    out = []
    for src, label, total in cases:
        n = total - EB.OVERHEAD
        row = {"source": src, "payload": label, "bytes": total, "alpha": 8 * total / 786432, "bound": psnr_bound(8 * total / 786432)}
        for m in ("SEQ-LSB", "EBH-LSB"):
            vals, ps = [], []
            for name, im in big.items():
                st, info = run(im, P.message_bytes(n), m, rng)
                assert EB.extract(st, PW, mode=METHODS[m][0], as_text=False) == P.message_bytes(n)
                vals.append(P.psnr(im, st))
                ps.append(info["p"])
            row[m] = {"mean": float(np.mean(vals)), "min": float(min(vals)), "max": float(max(vals)), "p": sorted(set(ps))}
        out.append(row)
    save("previous", out)


def fig_changes(imgs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED + 5)
    im = imgs["peppers"]
    data = P.message_bytes(2048)
    smooth = P.smooth_mask(im)
    grey = 0.45 * im[..., ::-1].mean(axis=2) + 70
    base = np.stack([grey] * 3, axis=2)
    base[smooth] = np.array([205, 225, 245])                                         # pale blue: smooth half
    panels = [("Cover (Peppers, 512 x 512)", None, None)]
    for m, lab in (("SEQ-LSB", "SEQ-LSB"), ("BR-LSB", "BR-LSB (ranked, p = 1)"), ("EBH-LSB", "EBH-LSB (ranked + Hamming)")):
        st, info = run(im, data, m, rng)
        ch = np.any(st != im, axis=2)
        n = int(np.count_nonzero(st != im))
        ns = int(np.count_nonzero((st != im)[smooth]))
        panels.append((f"{lab}\n{n:,} changed samples ({ns:,} in the smooth half)\nPSNR {P.psnr(im, st):.1f} dB", ch, None))
    fig, ax = plt.subplots(1, 4, figsize=(16, 5.6), dpi=150)
    for a, (t, ch, _) in zip(ax, panels):
        if ch is None:
            a.imshow(im[..., ::-1])
        else:
            a.imshow(base.astype(np.uint8))
            ys, xs = np.nonzero(ch)
            a.scatter(xs, ys, s=1.6, c="#d62728", linewidths=0)
        a.set_title(t, fontsize=10)
        a.axis("off")
    fig.text(0.5, 0.02, "Grey: complex half of the 8 x 8 blocks;  pale blue: least complex half;  red: changed pixels (2 KB message)",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig(os.path.join(FIG, "fig_changes.png"))
    plt.close(fig)


def main():
    only = set(sys.argv[1:])
    if only:
        imgs = P.load_images()
        crops = P.make_crops(imgs)
        for name in ("dataset", "bound", "integrity", "encryption", "quality", "rho", "previous", "figure", "steganalysis"):
            if name in only:
                {"dataset": lambda: exp_dataset(imgs, crops), "bound": exp_bound, "integrity": lambda: exp_integrity(imgs),
                 "encryption": lambda: exp_encryption(imgs), "quality": lambda: exp_quality(imgs),
                 "rho": lambda: exp_rho(imgs), "previous": lambda: exp_previous(imgs), "figure": lambda: fig_changes(imgs),
                 "steganalysis": lambda: exp_steganalysis(crops)}[name]()
                print(name, "done", flush=True)
        return
    t0 = time.time()
    imgs = P.load_images()
    crops = P.make_crops(imgs)
    print("images", len(imgs), "crops", len(crops), flush=True)
    exp_dataset(imgs, crops)
    exp_bound(); print("bound", round(time.time() - t0, 1), flush=True)
    exp_integrity(imgs); print("integrity", round(time.time() - t0, 1), flush=True)
    exp_encryption(imgs); print("encryption", round(time.time() - t0, 1), flush=True)
    exp_quality(imgs); print("quality", round(time.time() - t0, 1), flush=True)
    exp_rho(imgs); print("rho", round(time.time() - t0, 1), flush=True)
    exp_previous(imgs); print("previous", round(time.time() - t0, 1), flush=True)
    fig_changes(imgs); print("figure", round(time.time() - t0, 1), flush=True)
    exp_steganalysis(crops); print("steganalysis", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
