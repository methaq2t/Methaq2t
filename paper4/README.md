# Paper 4 — Compressing text messages before hiding them in images (block-based LSB)

Paper: `Compressing_Text_Before_Hiding_Block_LSB.docx` (Word). References: only the 14 supplied sources.

| File | Purpose |
|---|---|
| `experiments4.py` | Every number of the paper: compression by length, embedding with and without packing, capacity, smallest image, already-compressed data, time, reliability, comparison with the sources (`results/*.json`) |
| `texts/` | The nine test texts (six Arabic, three English) |

The method itself is in `../block_stego/RB-LSB_package`: `msg_codec.py` (one-byte Arabic coding + best of DEFLATE / LZMA2 / BZIP2) and `rb_stego.py` (ranked blocks, message-driven depth, encrypted payload).

```
python3 experiments4.py        # about 30 seconds
```
