"""
Experiments of paper 6: the RB-LSB system (capacity mode + robust mode + packing).
Uses the package in ../block_stego/RB-LSB_package unchanged.  Writes results/*.json.

    python3 experiments6.py          # about 10 minutes on 4 cores
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "block_stego", "RB-LSB_package")
sys.path.insert(0, PKG)
import msg_codec as C          # noqa: E402
import rb_stego as RB          # noqa: E402
import robust_block as R       # noqa: E402
import robust_eval as RE       # noqa: E402  (the 20 image edits)
import stego_tool as T         # noqa: E402  (the unified receiver)
from run_experiments import ssim  # noqa: E402

KEY = "paper6-key-2027"
SEED = 20270103
IMAGES = ["baboon", "peppers", "splash", "sailboat", "house", "tree", "jellybeans"]
OUT = os.path.join(HERE, "results")
TMP = os.path.join(HERE, "results", "_tmp")
os.makedirs(TMP, exist_ok=True)

SHORT = {
    "Arabic": ["موعدنا غداً", "اجتماع الساعة الخامسة", "سنلتقي غداً عند الساعة الخامسة مساءً في المكتبة"],
    "English": ["meet me tomorrow", "the meeting is at five", "we will meet tomorrow at five pm in the library"],
}


def save(name, obj):
    with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


def load_images():
    d = os.path.join(PKG, "data", "images_sipi")
    return {n: cv2.imread(os.path.join(d, n + ".png")) for n in IMAGES}


def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b) ** 2))
    return math.inf if m == 0 else 10 * math.log10(255 ** 2 / m)


def robust_ok(img, data):
    try:
        return R.extract(img, KEY, as_text=False) == data
    except ValueError:
        return False


# ------------------------------------------------------------------ robust mode, with and without packing
def robust_config(args):
    lang, idx, packed, strength = args
    msg = SHORT[lang][idx]
    data = C.pack(msg, True)[0] if packed else msg.encode("utf-8")
    imgs = load_images()
    rows = []
    for n, im in imgs.items():
        row = {"lang": lang, "msg": idx, "chars": len(msg), "packed": packed, "strength": strength,
               "bytes": len(data), "image": n, "side": im.shape[0]}
        try:
            st, info = R.embed_verified(im, data, KEY, strength=strength)
        except R.MessageTooLarge:
            row["accepted"] = False
            rows.append(row)
            continue
        row.update(accepted=True, G=info["G"], chips=info["chips_per_bit"], psnr=psnr(im, st), ssim=ssim(im, st),
                   attacks={name: bool(robust_ok(f(st), data)) for name, f in RE.ATTACKS})
        rows.append(row)
    return rows


def exp_robust():
    cfgs = [("Arabic", i, p, s) for i in range(3) for p in (False, True) for s in (2, 3)]
    cfgs += [("English", i, False, s) for i in range(3) for s in (2, 3)]
    with Pool(4) as pool:
        rows = [r for part in pool.map(robust_config, cfgs) for r in part]
    save("robust", rows)
    return rows


# ------------------------------------------------------------------ robust capacity in characters against image size
def _fits(args):
    side, n, packed, strength = args
    img = cv2.imread(os.path.join(PKG, "data", "images_sipi", "peppers.png"))
    im = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA if side < 512 else cv2.INTER_CUBIC)
    text = open(os.path.join(PKG, "data", "corpus_ar.txt"), encoding="utf-8").read().replace("\n", " ")
    msg = text[:n]
    data = C.pack(msg, True)[0] if packed else msg.encode("utf-8")
    try:
        R.embed_verified(im, data, KEY, strength=strength)
        return True
    except R.MessageTooLarge:
        return False


def longest(args):
    side, packed, strength = args
    lo, hi = 0, 400                       # lo fits (0 trivially), hi assumed not to fit
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _fits((side, mid, packed, strength)):
            lo = mid
        else:
            hi = mid
    return {"side": side, "packed": packed, "strength": strength, "chars": lo}


def exp_robust_capacity():
    cfgs = [(s, p, st) for s in (256, 384, 512, 768) for p in (False, True) for st in (2, 3)]
    with Pool(4) as pool:
        rows = pool.map(longest, cfgs)
    save("robust_capacity", rows)
    return rows


# ------------------------------------------------------------------ capacity mode, with and without packing
def exp_capacity_mode(imgs):
    ar = open(os.path.join(PKG, "data", "corpus_ar.txt"), encoding="utf-8").read()
    en = open(os.path.join(HERE, "..", "paper4", "texts", "en_paper2.txt"), encoding="utf-8").read()
    rng = np.random.default_rng(SEED)
    rows = []
    for lang, text in (("Arabic", ar), ("English", en)):
        for L in (64, 256, 1024, 2048):
            m = text[:L]
            for packed in (False, True):
                data = C.pack(m, True)[0] if packed else m.encode("utf-8")
                for n, im in imgs.items():
                    st, info = RB.embed(im, data, KEY, salt=rng.bytes(8))
                    ok = RB.extract(st, KEY, as_text=False) == data
                    rows.append({"lang": lang, "chars": len(m), "packed": packed, "bytes": len(data), "image": n,
                                 "side": im.shape[0], "k": info["k"], "psnr": psnr(im, st), "ssim": ssim(im, st),
                                 "ok": ok, "attacks": {name: bool(_lsb_ok(f(st), data)) for name, f in RE.ATTACKS}
                                 if L == 64 else None})
    save("capacity_mode", rows)
    return rows


def _lsb_ok(img, data):
    try:
        return RB.extract(img, KEY, as_text=False) == data
    except ValueError:
        return False


# ------------------------------------------------------------------ unified receiver, key security, time
def exp_receiver(imgs):
    rng = np.random.default_rng(SEED + 1)
    res = {"layer_found": [], "wrong_key_accepts": {"LSB": 0, "robust": 0}, "wrong_keys": 100,
           "clean_cover_accepts": 0, "clean_covers": len(imgs)}
    msg = SHORT["Arabic"][1]
    data = C.pack(msg, True)[0]
    stegos = {}
    for n in ("peppers", "sailboat"):
        im = imgs[n]
        stegos[("LSB", n)] = RB.embed(im, data, KEY, salt=rng.bytes(8))[0]
        stegos[("robust", n)] = R.embed_verified(im, data, KEY, strength=3)[0]
    for (mode, n), st in stegos.items():
        p = os.path.join(TMP, f"{mode}_{n}.png")
        cv2.imwrite(p, st)
        got, layer = T.extract(p, KEY, return_layer=True)
        res["layer_found"].append({"mode": mode, "image": n, "layer": layer, "ok": got == msg})
        if n == "peppers":
            for i in range(res["wrong_keys"]):
                if T.extract(p, f"wrong-{i}") is not None:
                    res["wrong_key_accepts"][mode] += 1
    for n, im in imgs.items():
        p = os.path.join(TMP, f"clean_{n}.png")
        cv2.imwrite(p, im)
        res["clean_cover_accepts"] += T.extract(p, KEY) is not None
    save("receiver", res)
    return res


def exp_time(imgs):
    rng = np.random.default_rng(SEED + 2)
    rows = []
    msg = SHORT["Arabic"][1]
    for n in ("peppers", "house"):
        im = imgs[n]
        t0 = time.perf_counter()
        data = C.pack(msg, True)[0]
        t_pack = time.perf_counter() - t0
        for mode in ("LSB", "robust"):
            te, tx = [], []
            for _ in range(3):
                t0 = time.perf_counter()
                if mode == "LSB":
                    st = RB.embed(im, data, KEY, salt=rng.bytes(8))[0]
                else:
                    try:
                        st = R.embed_verified(im, data, KEY, strength=3)[0]
                    except R.MessageTooLarge:
                        st = None
                        break
                t1 = time.perf_counter()
                (RB.extract if mode == "LSB" else R.extract)(st, KEY, as_text=False)
                t2 = time.perf_counter()
                te.append(t1 - t0)
                tx.append(t2 - t1)
            rows.append({"image": n, "side": im.shape[0], "mode": mode, "pack_ms": 1000 * t_pack,
                         "embed_ms": 1000 * float(np.median(te)) if te else None,
                         "extract_ms": 1000 * float(np.median(tx)) if tx else None})
    save("time", rows)
    return rows


if __name__ == "__main__":
    t0 = time.time()
    imgs = load_images()
    exp_capacity_mode(imgs)
    print("capacity mode done", round(time.time() - t0), flush=True)
    exp_robust()
    print("robust done", round(time.time() - t0), flush=True)
    exp_robust_capacity()
    print("robust capacity done", round(time.time() - t0), flush=True)
    print(exp_receiver(imgs))
    print(exp_time(imgs))
    print(f"done in {time.time() - t0:.0f} s")
