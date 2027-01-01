# Paper 2, revised — 20 supplied sources, per-method review tables, dynamic LSB and image edits

`Hiding_Message_Block_Based_Revised_20_Sources.docx`: the RB-LSB paper (sources edition) with these changes:
- References: only the 20 supplied sources (four new: Alqadi 2020, Rasras et al. 2024, Patel & Vekariya 2026,
  Liu et al. 2017; Zou et al. removed).
- Section 2: one table per family of methods (LSB, block-based LSB, PVD and other embeddings, reversible hiding
  in encrypted images) with the research gap of every study, a subsection on the problems of dynamic LSB,
  and a summary table of research gaps and how the paper addresses them.
- Section 5.8: RB-LSB against the dynamic LSB of Sabbah (re-implemented).
- Section 5.9: the 20 image edits of the package's robust_eval.py plus three crops (23 edits) applied to
  dynamic LSB, RB-LSB and the package's robust block layer (exact recovery and bit error rate).
- Sections 3.8 and 5.10: packing a message that does not fit (msg_codec: one byte per Arabic letter and the best
  of DEFLATE / LZMA2 / BZIP2 before encryption), on the seven covers and on 128 x 128 versions of them.

```
python3 attacks_dynlsb.py      # about 2 minutes  -> results/dynlsb.json, results/attacks.json
python3 compress_exp.py        # about 20 seconds -> results/packing.json
```
The chi-square results of Section 5.5 come from `../paper2_sources/chi2_experiment.py`; the other results from
`../block_stego/RB-LSB_package/run_experiments.py`.
