"""
Histogram chi-square (as defined by Masud et al.) for the placements of the RB-LSB paper,
on the same 76 crops (128 x 128) and payloads as its Section 5.5.
Replaces the RS / SPA / WS detectors in the version of the paper whose references are
limited to the supplied sources.   python3 chi2_experiment.py  ->  results/chi2.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "block_stego", "RB-LSB_package")
sys.path.insert(0, PKG)
import rb_stego as RB                  # noqa: E402
import run_experiments as E            # noqa: E402

RATES = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
MODES = ["seq", "scatter", "block-raster", "block-random", "rank"]


def chi2_hist(cover, stego):
    """Sum over grey levels v with E_v > 0 of (O_v - E_v)^2 / E_v, per channel, summed."""
    total = 0.0
    for c in range(cover.shape[2]):
        E_ = np.bincount(cover[..., c].ravel(), minlength=256).astype(np.float64)
        O_ = np.bincount(stego[..., c].ravel(), minlength=256).astype(np.float64)
        k = E_ > 0
        total += float(((O_[k] - E_[k]) ** 2 / E_[k]).sum())
    return total


def pairs_balance(stego):
    """Share of the 128 value pairs (2i, 2i+1) whose counts differ by less than 10 % (LSB equalisation)."""
    out = []
    for c in range(stego.shape[2]):
        h = np.bincount(stego[..., c].ravel(), minlength=256).astype(np.float64).reshape(128, 2)
        s = h.sum(1)
        ok = s > 20
        out.append(float(np.mean(np.abs(h[ok, 0] - h[ok, 1]) / s[ok] < 0.1)))
    return float(np.mean(out))


def main():
    E.configure("sipi")
    imgs = E.load_images()
    crops = E.make_crops(imgs)
    assert len(crops) == 76, len(crops)
    rng = np.random.default_rng(E.SEED + 3)
    res = {"cover_pairs": float(np.mean([pairs_balance(c) for _, c in crops])), "by": {}}
    for a in RATES:
        for mode in MODES:
            chi, pb = [], []
            for _, c in crops:
                nbytes = int(a * c.size / 8) - RB.OVERHEAD
                st, _ = RB.embed(c, rng.integers(0, 256, nbytes, dtype=np.uint8).tobytes(), E.KEY, mode=mode,
                                 salt=E.salt(rng))
                chi.append(chi2_hist(c, st))
                pb.append(pairs_balance(st))
            res["by"][f"{mode}|{a}"] = {"chi2_mean": float(np.mean(chi)), "chi2_median": float(np.median(chi)),
                                        "pairs_balanced": float(np.mean(pb))}
            print(mode, a, round(np.mean(chi), 1), round(np.median(chi), 1), round(np.mean(pb), 3), flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "chi2.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("cover pairs balanced", round(res["cover_pairs"], 3))


if __name__ == "__main__":
    main()
