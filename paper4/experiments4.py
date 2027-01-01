"""
Experiments for "Compressing Text Messages Before Hiding Them in Images" (paper 4).
Every number in the paper comes from this script.

Method: msg_codec.py (Arabic one-byte coding + best of DEFLATE / LZMA2 / BZIP2)
followed by RB-LSB (ranked 8 x 8 blocks, message-driven depth, encrypted payload),
both from ../block_stego/RB-LSB_package.
Texts: texts/*.txt.  Images: the seven USC-SIPI images of the package.
    python3 experiments4.py            -> results/*.json
"""
import bz2
import glob
import json
import lzma
import math
import os
import sys
import time
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "block_stego", "RB-LSB_package")
sys.path.insert(0, PKG)
import msg_codec as C          # noqa: E402
import rb_stego as RB          # noqa: E402

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
KEY = "paper4-key-2027"
SEED = 20270101
IMAGES = ("baboon", "peppers", "splash", "sailboat", "house", "tree", "jellybeans")
LENGTHS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def save(name, obj):
    with open(os.path.join(RES, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


def load_texts():
    t = {}
    for p in sorted(glob.glob(os.path.join(HERE, "texts", "*.txt"))):
        with open(p, encoding="utf-8") as f:
            t[os.path.basename(p)[:-4]] = f.read().strip()
    t["ar_all"] = "\n".join(v for k, v in sorted(t.items()) if k.startswith("ar_"))
    return t


def load_images():
    d = os.path.join(PKG, "data", "images_sipi")
    return {n: cv2.imread(os.path.join(d, n + ".png")) for n in IMAGES}


# ------------------------------------------------------------------ sizes
def variants(text):
    """Size in bytes of every coding x compressor combination (without the 3-byte header)."""
    out = {}
    for ci, (cname, enc, _) in C.CODINGS.items():
        coded = enc(text)
        for zi, (zname, comp, _) in C.COMPRESSORS.items():
            out[f"{cname}+{zname}"] = len(comp(coded))
    return out


def rle(data: bytes) -> int:
    """Size of (count, value) run-length coding, the scheme used for the text image in [Mustafa 2022]."""
    n, i = 0, 0
    while i < len(data):
        j = i
        while j < len(data) and data[j] == data[i] and j - i < 255:
            j += 1
        n += 2
        i = j
    return n


# ------------------------------------------------------------------ experiments
def exp_corpus(texts):
    rows = []
    for k, v in texts.items():
        if k == "ar_all":
            continue
        rows.append({"text": k, "lang": k[:2], "chars": len(v), "utf8_bytes": len(v.encode("utf-8")),
                     "arabic_letters": sum("\u0621" <= c <= "\u064a" for c in v),
                     "ascii": sum(ord(c) < 128 for c in v)})
    save("corpus", rows)


def exp_compression(texts):
    """Bytes per character of every variant, by language and message length (prefixes of each text)."""
    raw = []
    for name, t in texts.items():
        if name == "ar_all":
            continue
        for L in LENGTHS + (len(t),):
            if L > len(t):
                continue
            s = t[:L]
            data, info = C.pack(s)
            row = {"text": name, "lang": name[:2], "chars": L, "utf8": len(s.encode("utf-8")),
                   "packed": len(data), "method": info["method"], "rle_utf8": rle(s.encode("utf-8"))}
            row.update(variants(s))
            raw.append(row)
    save("compression_raw", raw)
    summ = {}
    for lang in ("ar", "en"):
        summ[lang] = {}
        for L in LENGTHS:
            rs = [r for r in raw if r["lang"] == lang and r["chars"] == L]
            if not rs:
                continue
            keys = [k for k in rs[0] if "+" in k] + ["utf8", "packed", "rle_utf8"]
            e = {k: float(np.mean([r[k] / L for r in rs])) for k in keys}
            e["n_texts"] = len(rs)
            e["methods"] = sorted({r["method"] for r in rs})
            e["saved_percent"] = float(np.mean([100 * (1 - r["packed"] / r["utf8"]) for r in rs]))
            summ[lang][str(L)] = e
        full = [r for r in raw if r["lang"] == lang and r["chars"] == len(texts[r["text"]])]
        summ[lang]["full"] = {"texts": [(r["text"], r["chars"], r["utf8"], r["packed"], r["method"]) for r in full]}
    t = texts["ar_all"]
    d, info = C.pack(t)
    summ["ar_all"] = {"chars": len(t), "utf8": len(t.encode("utf-8")), "packed": len(d), "method": info["method"],
                      "bytes_per_char": len(d) / len(t)}
    save("compression", summ)


def chi2_hist(cover, stego):
    """Chi-square between the stego and cover histograms, as defined in [Masud et al. 2024]."""
    E = np.bincount(cover.reshape(-1), minlength=256).astype(np.float64)
    O = np.bincount(stego.reshape(-1), minlength=256).astype(np.float64)
    k = E > 0
    return float(((O[k] - E[k]) ** 2 / E[k]).sum())


def nc(cover, stego):
    a, b = cover.astype(np.float64), stego.astype(np.float64)
    return float((a * b).sum() / (a * a).sum())


def psnr(cover, stego):
    m = float(np.mean((cover.astype(np.float64) - stego) ** 2))
    return (float("inf") if m == 0 else 10 * math.log10(255 ** 2 / m)), m


def embed_once(img, text, compress, rng):
    data, info = C.pack(text, compress)
    salt = rng.integers(0, 256, RB.SALT_LEN, dtype=np.uint8).tobytes()
    try:
        st, ei = RB.embed(img, data, KEY, salt=salt)
    except RB.MessageTooLarge:
        return {"fits": False, "bytes": len(data)}
    p, m = psnr(img, st)
    back = C.unpack(RB.extract(st, KEY, as_text=False))
    return {"fits": True, "bytes": len(data), "k": ei["k"], "blocks": ei["blocks"], "psnr": p, "mse": m,
            "nc": nc(img, st), "changed": int(np.count_nonzero(st != img)), "chi2": chi2_hist(img, st),
            "exact": back == text, "method": info["method"]}


def exp_embedding(texts, imgs):
    rng = np.random.default_rng(SEED)
    cases = [("ar", L) for L in (64, 256, 1024, 4096, len(texts["ar_all"]))] + \
            [("en", L) for L in (256, 1024, 4096, 16384)]
    out = []
    for lang, L in cases:
        src = texts["ar_all"] if lang == "ar" else texts["en_paper3"]
        msg = src[:L]
        for name, img in imgs.items():
            for comp in (False, True):
                r = embed_once(img, msg, comp, rng)
                r.update({"lang": lang, "chars": L, "image": name, "size": img.shape[0], "compress": comp})
                out.append(r)
        print("embedding", lang, L, flush=True)
    save("embedding_raw", out)
    summ = []
    for lang, L in cases:
        for size in (512, 256):
            for comp in (False, True):
                rs = [r for r in out if r["lang"] == lang and r["chars"] == L and r["size"] == size and r["compress"] == comp]
                fit = [r for r in rs if r["fits"]]
                e = {"lang": lang, "chars": L, "size": size, "compress": comp, "n": len(rs), "fits": len(fit),
                     "bytes": rs[0]["bytes"]}
                if fit:
                    for f in ("psnr", "mse", "nc", "changed", "chi2", "blocks"):
                        e[f] = float(np.mean([r[f] for r in fit]))
                    e["k"] = sorted({r["k"] for r in fit})
                    e["exact"] = all(r["exact"] for r in fit)
                summ.append(e)
    save("embedding", summ)


def min_side(n_bytes, k=4, b=8):
    side = b
    while RB.capacity_bytes(np.zeros((side, side, 3), np.uint8), k, b) < n_bytes:
        side += b
    return side


def exp_capacity(texts):
    t = texts["ar_all"]
    d, _ = C.pack(t)
    ar_bpc_plain = len(t.encode("utf-8")) / len(t)
    ar_bpc_comp = len(d) / len(t)
    e = texts["en_paper3"]
    de, _ = C.pack(e)
    rows = []
    for size in (512, 256):
        z = np.zeros((size, size, 3), np.uint8)
        for k in (1, 4):
            cap = RB.capacity_bytes(z, k)
            rows.append({"size": size, "k": k, "bytes": cap,
                         "ar_chars_plain": int(cap / ar_bpc_plain), "ar_chars_compressed": int(cap / ar_bpc_comp),
                         "en_chars_plain": cap, "en_chars_compressed": int(cap / (len(de) / len(e)))})
    sides = []
    for L in (64, 256, 1024, 4096, len(t)):
        s = t[:L]
        plain, packed = len(s.encode("utf-8")), len(C.pack(s)[0])
        sides.append({"chars": L, "plain_bytes": plain, "packed_bytes": packed,
                      "side_plain_k4": min_side(plain), "side_packed_k4": min_side(packed),
                      "side_plain_k1": min_side(plain, 1), "side_packed_k1": min_side(packed, 1)})
    save("capacity", {"ar_bytes_per_char_plain": ar_bpc_plain, "ar_bytes_per_char_compressed": ar_bpc_comp,
                      "en_bytes_per_char_compressed": len(de) / len(e), "capacity": rows, "min_side": sides})


def exp_precompressed(imgs):
    """Data that is already compressed or random does not shrink (the secrets of [Al-Bayati], [Qasem])."""
    rng = np.random.default_rng(SEED + 1)
    items = {"JPEG image (Peppers, quality 75)": cv2.imencode(".jpg", imgs["peppers"], [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes(),
             "PNG image (House)": cv2.imencode(".png", imgs["house"])[1].tobytes(),
             "Random bytes (as after encryption)": rng.integers(0, 256, 50000, dtype=np.uint8).tobytes()}
    out = []
    for name, b in items.items():
        c = {"DEFLATE": len(C.COMPRESSORS[1][1](b)), "LZMA2": len(C.COMPRESSORS[2][1](b)), "BZIP2": len(C.COMPRESSORS[3][1](b))}
        out.append({"data": name, "bytes": len(b), **c, "best_ratio": min(c.values()) / len(b)})
    save("precompressed", out)


def exp_time(texts, imgs):
    t = texts["ar_all"]
    rows = []
    for L in (256, 1024, 4096, len(t)):
        s = t[:L]
        tp, tu = [], []
        for _ in range(20):
            t0 = time.perf_counter(); d, _ = C.pack(s); tp.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); C.unpack(d); tu.append(time.perf_counter() - t0)
        img = imgs["peppers"]
        te, tx = [], []
        for _ in range(5):
            t0 = time.perf_counter(); st, _ = RB.embed(img, d, KEY); te.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); RB.extract(st, KEY, as_text=False); tx.append(time.perf_counter() - t0)
        rows.append({"chars": L, "pack_ms": 1000 * float(np.median(tp)), "unpack_ms": 1000 * float(np.median(tu)),
                     "embed_ms": 1000 * float(np.median(te)), "extract_ms": 1000 * float(np.median(tx))})
    save("time", rows)


def exp_reliability(texts, imgs):
    rng = np.random.default_rng(SEED + 2)
    img = imgs["peppers"]
    msg = texts["ar_all"][:2000]
    d, _ = C.pack(msg)
    st, _ = RB.embed(img, d, KEY)
    wrong = 0
    for i in range(200):
        try:
            C.unpack(RB.extract(st, f"wrong-{i}", as_text=False))
            wrong += 1
        except Exception:
            pass
    legacy_ok = 0
    for name, im in imgs.items():
        st2, _ = RB.embed(im, "رسالة بالصيغة القديمة دون ضغط".encode("utf-8"), KEY,
                          salt=rng.integers(0, 256, RB.SALT_LEN, dtype=np.uint8).tobytes())
        legacy_ok += C.unpack(RB.extract(st2, KEY, as_text=False)) == "رسالة بالصيغة القديمة دون ضغط"
    special = ["١٢٣٤٥", "emoji 😀 و نص", "x\x00y", "مَرْحَبًا بِكُمْ", ""]
    special_ok = sum(C.unpack(C.pack(s)[0]) == s for s in special)
    save("reliability", {"wrong_keys": 200, "wrong_accepted": wrong, "legacy_images": len(imgs), "legacy_ok": legacy_ok,
                         "special_texts": len(special), "special_ok": special_ok})


def exp_previous(texts, imgs):
    """RB-LSB without and with compression at the text payloads of previous studies (512 x 512 images)."""
    rng = np.random.default_rng(SEED + 3)
    big = {n: im for n, im in imgs.items() if im.shape[0] == 512}
    e = texts["en_paper3"] + "\n" + texts["en_paper2"]
    cases = [("Mohammed et al. [7]", 1024), ("Mohammed et al. [7]", 2048), ("Mohammed et al. [7]", 3072),
             ("Yakoob [10]", 2500), ("Masud et al. [2]", 10000), ("Rahman et al. [4]", 16000)]
    out = []
    for src, n in cases:
        msg = e[:n]                                      # English text, n bytes in UTF-8
        row = {"source": src, "bytes": n}
        for comp in (False, True):
            rs = [embed_once(im, msg, comp, rng) for im in big.values()]
            row["compressed" if comp else "plain"] = {"bytes": rs[0]["bytes"], "psnr": float(np.mean([r["psnr"] for r in rs])),
                                                       "k": sorted({r["k"] for r in rs}), "exact": all(r["exact"] for r in rs)}
        out.append(row)
    save("previous", out)


def main():
    t0 = time.time()
    texts = load_texts()
    imgs = load_images()
    exp_corpus(texts)
    exp_compression(texts); print("compression", round(time.time() - t0, 1), flush=True)
    exp_capacity(texts); print("capacity", round(time.time() - t0, 1), flush=True)
    exp_precompressed(imgs); print("precompressed", round(time.time() - t0, 1), flush=True)
    exp_reliability(texts, imgs); print("reliability", round(time.time() - t0, 1), flush=True)
    exp_previous(texts, imgs); print("previous", round(time.time() - t0, 1), flush=True)
    exp_time(texts, imgs); print("time", round(time.time() - t0, 1), flush=True)
    exp_embedding(texts, imgs); print("embedding", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
