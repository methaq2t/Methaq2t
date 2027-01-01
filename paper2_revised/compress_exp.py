"""
Revised RB-LSB paper, Section 5.10: packing a text message that does not fit the cover.
msg_codec (one-byte Arabic coding + best of DEFLATE / LZMA2 / BZIP2) before RB-LSB, on the seven covers at
their own size and resized to 128 x 128.      python3 compress_exp.py  ->  results/packing.json
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "block_stego", "RB-LSB_package")
sys.path.insert(0, PKG)
import msg_codec as C                   # noqa: E402
import rb_stego as RB                   # noqa: E402
import run_experiments as E             # noqa: E402

KEY = "revised-key-2027"


def texts():
    ar = "\n".join(open(p, encoding="utf-8").read().strip()
                   for p in sorted(glob.glob(os.path.join(HERE, "..", "paper4", "texts", "ar_*.txt"))))
    en = open(os.path.join(HERE, "..", "paper4", "texts", "en_paper2.txt"), encoding="utf-8").read().strip()
    return {"Arabic": ar, "English": en}


def main():
    E.configure("sipi")
    imgs = E.load_images()
    small = {n: cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA) for n, im in imgs.items()}
    T = texts()
    rng = np.random.default_rng(E.SEED + 21)
    sizes, runs = [], []
    for lang, t in T.items():
        for L in (1000, 4000, 15416, len(t)):
            if L > len(t) or (lang == "Arabic" and L == len(t) and L == 15416 and any(s["lang"] == lang and s["chars"] == L for s in sizes)):
                continue
            m = t[:L]
            packed, info = C.pack(m, True)
            row = {"lang": lang, "chars": len(m), "utf8": len(m.encode()), "packed": len(packed), "method": info["method"]}
            if any(s["lang"] == lang and s["chars"] == len(m) for s in sizes):
                continue
            sizes.append(row)
            for group, covers in (("native", imgs), ("128", small)):
                for n, im in covers.items():
                    for mode, data in (("plain", m.encode()), ("packed", packed)):
                        r = {"lang": lang, "chars": len(m), "cover": group, "image": n, "side": im.shape[0], "mode": mode,
                             "bytes": len(data)}
                        try:
                            st, inf = RB.embed(im, data, KEY, salt=E.salt(rng))
                            back = RB.extract(st, KEY, as_text=False)
                            r.update(fits=True, k=inf["k"], psnr=E.psnr(im, st), ssim=E.ssim(im, st),
                                     ok=(back == data and (mode == "plain" or C.unpack(back) == m)))
                        except RB.MessageTooLarge:
                            r.update(fits=False)
                        runs.append(r)
    # smallest square cover (multiple of 8) holding each message at k = 1 and at k = 4
    smallest = []
    for s in sizes:
        for mode, nb in (("plain", s["utf8"]), ("packed", s["packed"])):
            out = {"lang": s["lang"], "chars": s["chars"], "mode": mode, "bytes": nb}
            for k in (1, 4):
                side = 8
                while RB.capacity_bytes(np.zeros((side, side, 3), np.uint8), k) < nb:
                    side += 8
                out[f"side_k{k}"] = side
            smallest.append(out)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "packing.json"), "w") as f:
        json.dump({"sizes": sizes, "runs": runs, "smallest": smallest}, f, indent=1)
    for s in sizes:
        print(s)
    import collections
    g = collections.defaultdict(list)
    for r in runs:
        g[(r["lang"], r["chars"], r["cover"], r["side"], r["mode"])].append(r)
    for k, rs in sorted(g.items()):
        fit = [r for r in rs if r["fits"]]
        print(k, f"fits {len(fit)}/{len(rs)}", "k", sorted({r['k'] for r in fit}) if fit else "-",
              round(float(np.mean([r["psnr"] for r in fit])), 2) if fit else "-", all(r.get("ok", True) for r in fit))
    for s in smallest:
        print(s)


if __name__ == "__main__":
    main()
