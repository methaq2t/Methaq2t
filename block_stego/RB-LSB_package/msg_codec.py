"""
Lossless compression of the message before it is hidden (RB-LSB tool and robust layer).

Why it helps: a text message is redundant.  Arabic letters take 2 bytes each in
UTF-8, and words, endings and spaces repeat.  Removing that redundancy before
hiding means fewer bytes to hide, so a long message fits in a smaller image, or
the same image is changed less (smaller depth k, higher PSNR).

How it works, in two steps that are both exactly reversible:
  1. Character coding.  "ar1" writes each character in one byte using the
     Windows Arabic code page (cp1256), which holds the Arabic letters,
     diacritics, Arabic punctuation and all of ASCII.  A character outside it
     (an Arabic-Indic digit, an emoji ...) is written as the byte 0x00 followed
     by its UTF-8 bytes.  Plain UTF-8 ("utf8") is the other option.
  2. Compression.  DEFLATE (LZ77 + Huffman, as in ZIP), LZMA2 (as in 7-Zip/xz)
     or BZIP2 (Burrows-Wheeler).  Each finds repeated strings and gives frequent
     symbols short codes.

pack() tries every combination and keeps the shortest result.  If nothing beats
plain UTF-8 (very short messages), the message is stored as plain UTF-8, the
format of the earlier versions, so old stego images still open.

Packed format:  MAGIC (2 bytes) | mode (1 byte: coding * 16 + compressor) | body
The mode byte tells the receiver how to undo both steps; no setting is needed.
Compression is applied BEFORE encryption: encrypted bytes look random and
cannot be compressed afterwards.
"""
import bz2
import lzma
import zlib

MAGIC = b"\x00\xc7"          # starts with NUL, which never begins a typed text message
ESC = 0x00                   # escape byte of the ar1 coding

_LZMA_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


# ------------------------------------------------------------------ step 1: character coding
def _ar1_encode(text: str) -> bytes:
    out = bytearray()
    for ch in text:
        if ch != "\x00":
            try:
                out += ch.encode("cp1256")
                continue
            except UnicodeEncodeError:
                pass
        out.append(ESC)
        out += ch.encode("utf-8")
    return bytes(out)


def _ar1_decode(data: bytes) -> str:
    out, i = [], 0
    while i < len(data):
        b = data[i]
        if b != ESC:
            out.append(bytes([b]).decode("cp1256"))
            i += 1
            continue
        lead = data[i + 1]
        n = 1 if lead < 0x80 else 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4
        out.append(data[i + 1:i + 1 + n].decode("utf-8"))
        i += 1 + n
    return "".join(out)


CODINGS = {0: ("utf8", lambda t: t.encode("utf-8"), lambda b: b.decode("utf-8")),
           1: ("ar1", _ar1_encode, _ar1_decode)}


# ------------------------------------------------------------------ step 2: compression
def _deflate(b):
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    return c.compress(b) + c.flush()


COMPRESSORS = {
    0: ("none", lambda b: b, lambda b: b),
    1: ("DEFLATE", _deflate, lambda b: zlib.decompress(b, -15)),
    2: ("LZMA2", lambda b: lzma.compress(b, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS),
        lambda b: lzma.decompress(b, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS)),
    3: ("BZIP2", lambda b: bz2.compress(b, 9), bz2.decompress),
}


# ------------------------------------------------------------------ public API
def pack(text: str, compress: bool = True):
    """Return (bytes to hide, info).  info: original, packed, method, saved_percent."""
    plain = text.encode("utf-8")
    best, method = plain, "plain UTF-8"
    if compress:
        for ci, (cname, enc, _) in CODINGS.items():
            coded = enc(text)
            for zi, (zname, comp, _) in COMPRESSORS.items():
                if ci == 0 and zi == 0:
                    continue                          # = plain UTF-8 plus a header: never shorter
                cand = MAGIC + bytes([ci * 16 + zi]) + comp(coded)
                if len(cand) < len(best):
                    best = cand
                    method = (cname if zi == 0 else f"{cname} + {zname}").replace("ar1", "Arabic 1-byte").replace("utf8", "UTF-8")
    info = {"original": len(plain), "packed": len(best), "method": method,
            "saved_percent": 100.0 * (1 - len(best) / len(plain)) if plain else 0.0}
    return best, info


def unpack(data: bytes) -> str:
    """Inverse of pack().  Plain UTF-8 (earlier versions) is returned as it is."""
    if not data.startswith(MAGIC):
        return data.decode("utf-8")
    if len(data) < 3:
        raise ValueError("damaged packed message")
    mode = data[2]
    ci, zi = mode >> 4, mode & 15
    if ci not in CODINGS or zi not in COMPRESSORS:
        raise ValueError("unknown packing mode")
    return CODINGS[ci][2](COMPRESSORS[zi][2](data[3:]))
