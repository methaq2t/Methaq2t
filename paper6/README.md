# Paper 6 — RB-LSB: a ranked-block LSB system with a capacity mode, a robust mode and message compression

Paper: `RB-LSB_System_Capacity_Robust_Modes.docx` (Word). References: only the 16 supplied sources.

The paper describes and evaluates the package in `../block_stego/RB-LSB_package`, used unchanged:
`rb_stego.py` (capacity mode), `robust_block.py` (robust mode), `msg_codec.py` (packing), `stego_tool.py` (one receiver for both modes) and `robust_eval.py` (the 20 image edits).

| File | Purpose |
|---|---|
| `experiments6.py` | Every number of the paper: capacity mode with and without packing, robust mode for six short notes (strength 2 and 3, with and without packing) under 20 edits, robust capacity in characters against image size, unified receiver and wrong keys, timing (`results/*.json`) |
| `results/sources.json` | The payloads of the reviewed studies in the capacity mode |
| `figures/fig_robust_visual.png` | Figure 4: cover, robust stego images at strengths 2 and 3, magnified difference |

```
python3 experiments6.py        # about 3 minutes on 4 cores; needs numpy, opencv-python
```
