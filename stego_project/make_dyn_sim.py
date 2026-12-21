#!/usr/bin/env python3
"""
make_dyn_sim.py - يولّد بيانات محاكاة dyn_lsb الحقيقية ويحقنها في dyn_sim_template.html
الناتج: dyn_sim.html (صفحة تفاعلية مستقلة)

كل النتائج (الاستخراج، الإزاحات، التباين، BAND) تُحسب بالكود الفعلي في dyn_lsb.py،
والصفحة تحسب الحاملات على الصورة المعروضة بالقاعدة نفسها للتوضيح.
"""
import base64
import json
import os

import cv2
import numpy as np
import skimage.data as sd

import dyn_lsb as D

HERE = os.path.dirname(os.path.abspath(__file__))
PW = "Sana@2026"
MSG = "رسالة سرية للمحاكاة"
SIZE = 256


def shift(a, k):
    return np.clip(a.astype(np.int16) + k, 0, 255).astype(np.uint8)

def contrast(a, g):
    f = a.astype(np.float32)
    mu = f.mean()
    return np.clip(np.round((f - mu) * g + mu), 0, 255).astype(np.uint8)

def gamma(a, g):
    f = a.astype(np.float32) / 255.0
    return np.clip(np.round(255 * f ** (1 / g)), 0, 255).astype(np.uint8)

def jpeg(a, q):
    return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)

def noise(a, s):
    f = a.astype(np.float32)
    return np.clip(f + np.random.default_rng(0).normal(0, s, f.shape), 0, 255).astype(np.uint8)

def resize_round(a, s):
    h, w = a.shape[:2]
    small = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def decodes_direct(img):
    try:
        return D.extract_image(img, PW) == MSG
    except ValueError:
        return False

def decodes_robust(img):
    try:
        return D.extract_image_robust(img, PW)[0] == MSG
    except ValueError:
        return False


def build():
    cover512 = cv2.cvtColor(sd.astronaut(), cv2.COLOR_RGB2BGR)
    cover = cv2.resize(cover512, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    stego = D.embed_image(cover, MSG, PW)

    bright = [{"k": k, "direct": decodes_direct(shift(stego, k)), "robust": decodes_robust(shift(stego, k))}
              for k in range(-32, 33)]
    contrast_rows = [{"g": round(g, 2), "direct": decodes_direct(contrast(stego, g))}
                     for g in np.arange(0.80, 1.2001, 0.05)]
    others = [
        {"name": "gamma 1.2", "direct": decodes_direct(gamma(stego, 1.2))},
        {"name": "gamma 0.8", "direct": decodes_direct(gamma(stego, 0.8))},
        {"name": "JPEG جودة 90", "direct": decodes_direct(jpeg(stego, 90))},
        {"name": "JPEG جودة 50", "direct": decodes_direct(jpeg(stego, 50))},
        {"name": "ضوضاء غاوسية σ=1", "direct": decodes_direct(noise(stego, 1))},
        {"name": "ضوضاء غاوسية σ=3", "direct": decodes_direct(noise(stego, 3))},
        {"name": "تصغير 0.9 ثم إعادة", "direct": decodes_direct(resize_round(stego, 0.9))},
        {"name": "تصغير 0.5 ثم إعادة", "direct": decodes_direct(resize_round(stego, 0.5))},
        {"name": "إزاحة بكسل واحد", "direct": decodes_direct(
            cv2.copyMakeBorder(stego[1:, 1:], 0, 1, 0, 1, cv2.BORDER_REPLICATE))},
    ]

    band_rows = []
    original_band = D.BAND
    for b in range(1, 7):
        D.BAND = b
        row = {"band": b}
        try:
            s_b = D.embed_image(cover, MSG, PW)
            groups = D._groups(cover, D._center(cover), PW)
            row["carriers_pct"] = round(groups.size / cover.size * 100, 2)
            row["capacity"] = D.capacity_bytes(cover, PW)
            row["c110"] = decodes_direct(contrast(s_b, 1.1))
            row["c090"] = decodes_direct(contrast(s_b, 0.9))
            row["b_plus1"] = decodes_robust(shift(s_b, 1))
        except ValueError:
            row.update({"carriers_pct": None, "capacity": 0, "c110": None, "c090": None, "b_plus1": None})
        band_rows.append(row)
    D.BAND = original_band

    rgb = np.ascontiguousarray(stego[..., ::-1])
    return {
        "W": SIZE, "H": SIZE,
        "pix": base64.b64encode(rgb.tobytes()).decode("ascii"),
        "msg": MSG,
        "band_in_use": original_band,
        "bright": bright,
        "contrast": contrast_rows,
        "others": others,
        "band": band_rows,
    }


def main():
    data = build()
    with open(os.path.join(HERE, "dyn_sim_data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    template = os.path.join(HERE, "dyn_sim_template.html")
    if os.path.exists(template):
        with open(template, encoding="utf-8") as f:
            html = f.read()
        html = html.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
        with open(os.path.join(HERE, "dyn_sim.html"), "w", encoding="utf-8") as f:
            f.write(html)
        print("كُتب dyn_sim.html")
    ok_b = [r["k"] for r in data["bright"] if r["direct"] or r["robust"]]
    print(f"إزاحات السطوع المُستخرجة: {min(ok_b)}..{max(ok_b)} ({len(ok_b)} من {len(data['bright'])})")
    for r in data["band"]:
        print(r)


if __name__ == "__main__":
    main()
