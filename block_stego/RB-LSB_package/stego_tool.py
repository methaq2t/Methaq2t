"""
Hide a text message in an image, or recover it, with RB-LSB.

Hide (message from a UTF-8 text file, or directly with --text):
    py -3.14 stego_tool.py hide  cover.png  message.txt  stego.png  --key MYKEY
    py -3.14 stego_tool.py hide  cover.png  --text "secret"  stego.png  --key MYKEY

Robust mode (short messages that survive resizing and brightness/colour changes):
    py -3.14 stego_tool.py hide  cover.png  --text "short" stego.png --key MYKEY --robust
    (--strength 1, 2 or 3; 3 = default, survives halving the size; 2 = better quality)

The message is compressed automatically (msg_codec.py) whenever that makes it
shorter; add --no-compress to hide it as plain UTF-8.

Recover:
    py -3.14 stego_tool.py extract  stego.png  --key MYKEY
    -> writes the message to stego_message.txt (open it with Notepad)

Capacity of an image:
    py -3.14 stego_tool.py capacity cover.png

The stego image is always saved as PNG: JPEG, resizing or editing destroys the message.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import msg_codec as C  # noqa: E402
import rb_stego as RB  # noqa: E402
import robust_block as RBK  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def imread(path):
    """Read an image (works with Arabic or other non-ASCII Windows paths)."""
    if not os.path.exists(path):
        sys.exit(f"Image not found: {path}")
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Not a readable image: {path}")
    return img


def imwrite_png(path, img):
    if not path.lower().endswith(".png"):
        path = os.path.splitext(path)[0] + ".png"
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        sys.exit("Could not encode the image as PNG")
    buf.tofile(path)
    return path


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def min_image_side(n_bytes, block=8):
    """Side of the smallest square image (a multiple of the block size) that holds n_bytes at k = 4."""
    side = block
    while RB.capacity_bytes(np.zeros((side, side, 3), np.uint8), RB.MAX_K, block) < n_bytes:
        side += block
    return side


def hide(cover_path, message, out_path, key, block=8, compress=True):
    """Hide a text message.  Returns (path, info, psnr, check, bytes hidden, compression info)."""
    cover = imread(cover_path)
    data, cinfo = C.pack(message, compress)
    try:
        stego, info = RB.embed(cover, data, key, b=block)
    except RB.MessageTooLarge:
        cap = RB.capacity_bytes(cover, RB.MAX_K, block)
        side = min_image_side(len(data), block)
        how = f" after compression ({cinfo['method']})" if data != message.encode("utf-8") else ""
        sys.exit(f"Message too large: {len(data):,} bytes{how}, but this image holds at most {cap:,} bytes. "
                 f"Use an image of at least {side} x {side} pixels, or a shorter message.")
    out_path = imwrite_png(out_path, stego)
    # check: read the saved file back and recover the message
    back = RB.extract(imread(out_path), key, as_text=False)
    check = back == data and C.unpack(back) == message
    return out_path, info, psnr(cover, stego), check, len(data), cinfo


def hide_robust(cover_path, message, out_path, key, strength=3, compress=True):
    cover = imread(cover_path)
    data, cinfo = C.pack(message, compress)
    try:
        stego, info = RBK.embed_verified(cover, data, key, strength=strength)
    except RBK.MessageTooLarge as e:
        sys.exit(f"Robust mode: {e}")
    out_path = imwrite_png(out_path, stego)
    check = extract(out_path, key) == message
    return out_path, info, psnr(cover, stego), check, len(data), cinfo


def extract(stego_path, key, return_layer=False):
    """Try the LSB layer (exact, untouched images) first, then the robust layer.
    Compressed messages are decompressed; messages of earlier versions (plain UTF-8) too."""
    stego = imread(stego_path)
    for layer, fn in (("LSB", RB.extract), ("robust", RBK.extract)):
        try:
            data = fn(stego, key, as_text=False)
        except ValueError:
            continue
        try:
            msg = C.unpack(data)
        except Exception:          # not a valid (packed) message
            continue
        return (msg, layer) if return_layer else msg
    return (None, None) if return_layer else None


def describe(cinfo):
    if cinfo["packed"] == cinfo["original"] and cinfo["method"] == "plain UTF-8":
        return f"{cinfo['original']:,} bytes (not compressed)"
    return (f"{cinfo['original']:,} -> {cinfo['packed']:,} bytes, {cinfo['method']}, "
            f"{cinfo['saved_percent']:.0f}% smaller")


def main():
    ap = argparse.ArgumentParser(description="RB-LSB: hide or recover a text message in an image")
    sub = ap.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("hide", help="hide a message")
    h.add_argument("cover")
    h.add_argument("message_file", nargs="?", help="UTF-8 text file with the message")
    h.add_argument("output", help="stego image (saved as PNG)")
    h.add_argument("--text", help="the message itself, instead of a file")
    h.add_argument("--key", required=True)
    h.add_argument("--block", type=int, default=8)
    h.add_argument("--robust", action="store_true",
                   help="short message that survives resizing and brightness/colour changes")
    h.add_argument("--strength", type=int, choices=(1, 2, 3), default=3,
                   help="robust mode: 3 survives halving the size (default), 2 better quality, 1 best quality")
    h.add_argument("--no-compress", action="store_true", help="hide the message as plain UTF-8, without compression")

    e = sub.add_parser("extract", help="recover a message")
    e.add_argument("stego")
    e.add_argument("--key", required=True)
    e.add_argument("--out", help="text file for the message (default: <image>_message.txt)")

    c = sub.add_parser("capacity", help="show how much text an image can hold")
    c.add_argument("image")

    a = ap.parse_args()

    if a.cmd == "hide":
        if a.text is not None:
            msg = a.text
        elif a.message_file:
            with open(a.message_file, encoding="utf-8-sig") as f:
                msg = f.read()
        else:
            sys.exit("Give the message with --text or as a UTF-8 text file")
        if a.robust:
            out, info, p, ok, n, ci = hide_robust(a.cover, msg, a.output, a.key, a.strength, not a.no_compress)
            print(f"Saved: {out}")
            print(f"Message: {describe(ci)}")
            print(f"Robust mode, strength {a.strength}: {n} bytes, grid {info['G']}x{info['G']}, "
                  f"{info['chips_per_bit']} blocks per bit, PSNR = {p:.2f} dB")
        else:
            out, info, p, ok, n, ci = hide(a.cover, msg, a.output, a.key, a.block, not a.no_compress)
            print(f"Saved: {out}")
            print(f"Message: {describe(ci)}")
            print(f"Hidden: {n} bytes, depth k = {info['k']}, blocks used = {info['blocks']}, PSNR = {p:.2f} dB")
        print("Check (read back and extracted): " + ("OK" if ok else "FAILED"))

    elif a.cmd == "extract":
        msg, layer = extract(a.stego, a.key, return_layer=True)
        if msg is None:
            sys.exit("No message found: wrong key, an image without a message, "
                     "or the image was changed (JPEG, resizing, editing).")
        out = a.out or os.path.splitext(a.stego)[0] + "_message.txt"
        with open(out, "w", encoding="utf-8-sig") as f:
            f.write(msg)
        print(f"Message recovered from the {layer} layer ({len(msg)} characters) and saved to: {out}")
        print("Open that file with Notepad to read it.")

    elif a.cmd == "capacity":
        img = imread(a.image)
        print(f"Image: {img.shape[1]} x {img.shape[0]} pixels")
        for k in range(1, RB.MAX_K + 1):
            b = RB.capacity_bytes(img, k)
            print(f"  k = {k}: up to {b:,} bytes (about {b // 2:,} Arabic or {b:,} English characters)")
        print("  With compression (default), Arabic text needs about 1 byte per character for short messages and")
        print("  0.5 to 0.6 for long texts, instead of 2: about 2 to 3.5 times as many characters (depends on the text).")
        grids = RBK._grids_for(img.shape)
        if grids:
            hi = RBK.capacity_bytes(img.shape, max(grids)) // 3
            lo = hi // 3
            print(f"  robust mode: about {lo:,} to {hi:,} bytes ({lo // 2:,} to {hi // 2:,} Arabic characters), "
                  f"depending on the image; the embedder checks the result and refuses a message that is too long")


if __name__ == "__main__":
    main()
