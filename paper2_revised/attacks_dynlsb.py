"""
Revised RB-LSB paper: (1) RB-LSB against the dynamic LSB of Sabbah (row spreading with a step of
ceil(1/R), R = message bits / cover samples), and (2) all methods under the 20 image edits of the
package's robust_eval.py, including the package's robust block layer.

    python3 attacks_dynlsb.py   ->  results/dynlsb.json, results/attacks.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "block_stego", "RB-LSB_package")
sys.path.insert(0, PKG)
import rb_stego as RB                   # noqa: E402
import robust_block as R                # noqa: E402
import robust_eval as RE                # noqa: E402  (ATTACKS: the 20 image edits)
import run_experiments as E             # noqa: E402

KEY = "revised-key-2027"


def _crop(a, top, bottom, left, right):
    H, W = a.shape[:2]
    return np.ascontiguousarray(a[int(round(top * H)):H - int(round(bottom * H)), int(round(left * W)):W - int(round(right * W))])


CROPS = [
    ("Crop 8 pixels right and bottom", lambda a: np.ascontiguousarray(a[:-8, :-8])),
    ("Crop 10 % right and bottom", lambda a: _crop(a, 0, 0.10, 0, 0.10)),
    ("Crop 5 % of each side", lambda a: _crop(a, 0.05, 0.05, 0.05, 0.05)),
]
ATTACKS = RE.ATTACKS + CROPS
NOTE = "اجتماع الساعة الخامسة"          # the 21-character note of robust_eval.py (40 bytes)


# ------------------------------------------------------------------ dynamic LSB (Sabbah, Chapter 4)
def dyn_positions(shape, nbits):
    """Rows of the sample matrix (H rows x W*C columns) used in order 1, 1+s, 1+2s, ... with s = ceil(1/R)."""
    H = shape[0]
    cols = int(np.prod(shape[1:]))
    M = H * cols
    Rr = nbits / M
    if Rr > 1:
        raise ValueError("dynamic LSB holds at most one bit per sample (R <= 1)")
    step = math.ceil(1 / Rr)
    rows = list(range(0, H, step))
    need = math.ceil(nbits / cols)
    if need > len(rows):                 # the thesis algorithm wraps: fall back to the remaining rows
        rows = rows + [r for r in range(H) if r not in set(rows)]
    rows = rows[:need]
    return (np.array(rows)[:, None] * cols + np.arange(cols)[None, :]).ravel()[:nbits]


def dyn_embed(img, data):
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    out = img.copy()
    flat = out.reshape(-1)
    pos = dyn_positions(img.shape, bits.size)
    flat[pos] = (flat[pos] & 0xFE) | bits
    return out


def dyn_extract(img, nbytes):
    """Needs the message length: the step depends on it (no header in the thesis algorithm)."""
    pos = dyn_positions(img.shape, 8 * nbytes)
    return np.packbits(img.reshape(-1)[pos] & 1).tobytes()


def chi2_hist(cover, stego):
    tot = 0.0
    for c in range(cover.shape[2]):
        Ev = np.bincount(cover[..., c].ravel(), minlength=256).astype(float)
        Ov = np.bincount(stego[..., c].ravel(), minlength=256).astype(float)
        k = Ev > 0
        tot += float(((Ov[k] - Ev[k]) ** 2 / Ev[k]).sum())
    return tot


def quality():
    imgs = E.load_images()
    rng = np.random.default_rng(E.SEED + 11)
    rows = []
    for size in (1024, 3072, 8192):
        data = E.message_bytes(size)
        for n, im in imgs.items():
            m = E.smooth_mask(im)
            for meth in ("SEQ", "DYN", "RB"):
                if meth == "DYN":
                    st = dyn_embed(im, data)
                    ok = dyn_extract(st, len(data)) == data
                else:
                    st, _ = RB.embed(im, data, KEY, mode="seq" if meth == "SEQ" else "rank", salt=E.salt(rng))
                    ok = RB.extract(st, KEY, mode="seq" if meth == "SEQ" else "rank", as_text=False) == data
                ch = (st != im).any(2)
                rows.append({"bytes": size, "image": n, "method": meth, "psnr": E.psnr(im, st), "ssim": E.ssim(im, st),
                             "smooth_mse": E.smooth_mse(im, st, m), "chi2": chi2_hist(im, st),
                             "rows_touched": int(ch.any(1).sum()), "rows": im.shape[0], "ok": ok})
    summ = {}
    for size in (1024, 3072, 8192):
        for meth in ("SEQ", "DYN", "RB"):
            rs = [r for r in rows if r["bytes"] == size and r["method"] == meth]
            summ[f"{meth}|{size}"] = {f: float(np.mean([r[f] for r in rs])) for f in ("psnr", "ssim", "smooth_mse", "chi2")}
            summ[f"{meth}|{size}"]["rows_touched_share"] = float(np.mean([r["rows_touched"] / r["rows"] for r in rs]))
            summ[f"{meth}|{size}"]["all_ok"] = all(r["ok"] for r in rs)
    return {"rows": rows, "summary": summ}


def informed_ber(cover_pos, st_attacked, bits):
    """Bits read back at the true positions (only for edits that keep the image size)."""
    got = st_attacked.reshape(-1)[cover_pos] & 1
    return float(np.mean(got != bits))


def attacks():
    imgs = E.load_images()
    rng = np.random.default_rng(E.SEED + 12)
    note = NOTE.encode("utf-8")
    kb = E.message_bytes(1024)
    res = {"methods": {}, "attacks": [a for a, _ in ATTACKS]}
    # LSB methods: 1 KB message and the 21-character note
    for label, data in (("1 KB", kb), ("note", note)):
        for meth in ("DYN", "RB"):
            per = {a: 0 for a, _ in ATTACKS}
            ber = {a: [] for a, _ in ATTACKS}
            n_ok = 0
            for n, im in imgs.items():
                if meth == "DYN":
                    st = dyn_embed(im, data)
                    pos = dyn_positions(im.shape, 8 * len(data))
                    bits = np.unpackbits(np.frombuffer(data, np.uint8))
                else:
                    st, info = RB.embed(im, data, KEY, salt=E.salt(rng))
                    payload_bits = 8 * info["payload_bytes"]
                    pos = RB.sample_positions(st, 8, info["k"], KEY)[:payload_bits]
                    bits = st.reshape(-1)[pos] & 1
                n_ok += 1
                for a, f in ATTACKS:
                    att = f(st)
                    if meth == "DYN":
                        try:
                            ok = att.shape == st.shape and dyn_extract(att, len(data)) == data
                        except Exception:
                            ok = False
                    else:
                        try:
                            ok = RB.extract(att, KEY, as_text=False) == data
                        except ValueError:
                            ok = False
                    per[a] += int(ok)
                    if att.shape == st.shape:
                        ber[a].append(informed_ber(pos, att, bits))
            res["methods"][f"{meth}|{label}"] = {"n": n_ok, "survived": per,
                                                "ber": {a: (float(np.mean(v)) if v else None) for a, v in ber.items()}}
            print(meth, label, "done", flush=True)
    # the package's robust block layer, strengths 2 and 3, the 21-character note
    import msg_codec as C
    packed_note = C.pack(NOTE, True)[0]
    for strength, data_r, tag in ((2, note, "note"), (3, note, "note"), (2, packed_note, "packed note"), (3, packed_note, "packed note")):
        per = {a: 0 for a, _ in ATTACKS}
        acc, q = 0, []
        for n, im in imgs.items():
            try:
                st, info = R.embed_verified(im, data_r, KEY, strength=strength)
            except R.MessageTooLarge:
                continue
            acc += 1
            q.append({"image": n, "psnr": E.psnr(im, st), "ssim": E.ssim(im, st), "G": info["G"]})
            for a, f in ATTACKS:
                try:
                    ok = R.extract(f(st), KEY, as_text=False) == data_r
                except ValueError:
                    ok = False
                per[a] += int(ok)
        res["methods"][f"ROBUST{strength}|{tag}"] = {"n": acc, "bytes": len(data_r), "survived": per, "quality": q,
                                                    "mean_psnr": float(np.mean([x["psnr"] for x in q])),
                                                    "mean_ssim": float(np.mean([x["ssim"] for x in q]))}
        print("robust", strength, tag, "done", flush=True)
    return res


if __name__ == "__main__":
    E.configure("sipi")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    q = quality()
    with open(os.path.join(HERE, "results", "dynlsb.json"), "w") as f:
        json.dump(q, f, indent=1)
    for k, v in q["summary"].items():
        print(k, {a: round(b, 5) if isinstance(b, float) else b for a, b in v.items()})
    a = attacks()
    with open(os.path.join(HERE, "results", "attacks.json"), "w", encoding="utf-8") as f:
        json.dump(a, f, indent=1, ensure_ascii=False)
    for m, v in a["methods"].items():
        print(m, v["n"], [v["survived"][x] for x in a["attacks"]])
