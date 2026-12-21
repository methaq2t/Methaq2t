"""
Robustness test: the robust block layer against RB-LSB under resizing and
brightness / contrast / colour changes, on the eight test images.

    py -3.14 robust_eval.py
Writes results/robust_eval.json and prints a table.
"""
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rb_stego as RB                    # noqa: E402
import robust_block as R                 # noqa: E402
import run_experiments as E                                  # noqa: E402
from run_experiments import load_images, ssim, psnr          # noqa: E402

KEY = "robust-key-2026"
MSG_SHORT = "موعدنا غداً"                                             # 11 chars, 21 bytes
MSG_LONG = "اجتماع الساعة الخامسة"                                     # 21 chars, 40 bytes


def resize(a, fx, fy=None):
    fy = fx if fy is None else fy
    interp = cv2.INTER_AREA if fx * fy < 1 else cv2.INTER_CUBIC
    return cv2.resize(a, None, fx=fx, fy=fy, interpolation=interp)


def bright(a, c):
    return np.clip(a.astype(np.int16) + c, 0, 255).astype(np.uint8)


def contrast(a, g):
    f = a.astype(np.float64)
    return np.clip(np.round((f - f.mean()) * g + f.mean()), 0, 255).astype(np.uint8)


def gamma(a, g):
    return np.clip(np.round(255 * (a / 255.0) ** g), 0, 255).astype(np.uint8)


def hsv(a, sat=1.0, hue=0):
    h = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.int16)
    h[..., 0] = (h[..., 0] + hue) % 180
    h[..., 1] = np.clip(np.round(h[..., 1] * sat), 0, 255)
    return cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR)


def gray(a):
    return cv2.cvtColor(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def jpeg(a, q):
    return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def noise(a, s, seed=0):
    n = np.random.default_rng(seed).normal(0, s, a.shape)
    return np.clip(np.round(a + n), 0, 255).astype(np.uint8)


ATTACKS = [
    ("No change", lambda a: a),
    ("Resize 0.5x", lambda a: resize(a, 0.5)),
    ("Resize 0.75x", lambda a: resize(a, 0.75)),
    ("Resize 1.5x", lambda a: resize(a, 1.5)),
    ("Resize 2x", lambda a: resize(a, 2.0)),
    ("Resize 0.8 x 1.2 (stretch)", lambda a: resize(a, 1.2, 0.8)),
    ("Brightness +30", lambda a: bright(a, 30)),
    ("Brightness -30", lambda a: bright(a, -30)),
    ("Contrast x1.3", lambda a: contrast(a, 1.3)),
    ("Contrast x0.7", lambda a: contrast(a, 0.7)),
    ("Gamma 0.7", lambda a: gamma(a, 0.7)),
    ("Gamma 1.5", lambda a: gamma(a, 1.5)),
    ("Saturation x0.5", lambda a: hsv(a, sat=0.5)),
    ("Saturation x1.5", lambda a: hsv(a, sat=1.5)),
    ("Hue shift +20", lambda a: hsv(a, hue=10)),
    ("Grayscale", gray),
    ("JPEG quality 90", lambda a: jpeg(a, 90)),
    ("JPEG quality 75", lambda a: jpeg(a, 75)),
    ("Noise sigma 3", lambda a: noise(a, 3)),
    ("Resize 0.6x + brightness +20 + saturation x1.3", lambda a: hsv(bright(resize(a, 0.6), 20), sat=1.3)),
]


def ok_robust(img, msg):
    try:
        return R.extract(img, KEY) == msg
    except ValueError:
        return False


def ok_lsb(img, msg):
    try:
        return RB.extract(img, KEY) == msg
    except ValueError:
        return False


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(E.DATASETS), default="sipi")
    E.configure(ap.parse_args().dataset)
    imgs = load_images()
    out = {"runs": {}}
    runs = [("short", MSG_SHORT, 2), ("short", MSG_SHORT, 3), ("long", MSG_LONG, 2), ("long", MSG_LONG, 3)]
    for label, msg, strength in runs:
        tag = f"{label}|strength{strength}"
        st_r, st_l, q = {}, {}, []
        for n, im in imgs.items():
            try:
                sr, info = R.embed_verified(im, msg, KEY, strength=strength)
            except R.MessageTooLarge:
                print(f"  {tag}: {n} refused by the embedder's self-check (message too long for this image)")
                continue
            sl, _ = RB.embed(im, msg, KEY, salt=b"robusttt")
            st_r[n], st_l[n] = sr, sl
            q.append({"image": n, "G": info["G"], "chips_per_bit": info["chips_per_bit"],
                      "psnr": psnr(im, sr), "ssim": ssim(im, sr)})
        res = {}
        for name, f in ATTACKS:
            res[name] = {"robust": int(sum(ok_robust(f(st_r[n]), msg) for n in st_r)),
                         "lsb": int(sum(ok_lsb(f(st_l[n]), msg) for n in st_l)), "n": len(st_r)}
        out["runs"][tag] = {"message": msg, "chars": len(msg), "bytes": len(msg.encode()), "strength": strength,
                            "mean_psnr": float(np.mean([r["psnr"] for r in q])),
                            "mean_ssim": float(np.mean([r["ssim"] for r in q])), "quality": q, "attacks": res}
        print(f"{tag}: {len(msg)} chars ({len(msg.encode())} bytes), PSNR {out['runs'][tag]['mean_psnr']:.2f} dB, "
              f"SSIM {out['runs'][tag]['mean_ssim']:.4f}", flush=True)
    with open(os.path.join(E.RES, "robust_eval.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    tags = list(out["runs"])
    print("\n" + f"{'Attack':48s}" + "".join(f"{t:>18s}" for t in tags) + f"{'LSB':>8s}")
    for name, _ in ATTACKS:
        row = "".join(f"{out['runs'][t]['attacks'][name]['robust']:>15d}/{out['runs'][t]['attacks'][name]['n']}" for t in tags)
        l = out["runs"][tags[0]]["attacks"][name]
        print(f"{name:48s}{row}{l['lsb']:>6d}/{l['n']}")


if __name__ == "__main__":
    main()
