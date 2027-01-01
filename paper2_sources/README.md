# Paper 2, sources edition — Hiding a message in an image using a block-based method (RB-LSB)

`Hiding_Message_Block_Based_Sources_Edition.docx`: the RB-LSB paper with its literature review and references
rewritten to use only the 17 supplied sources (16 PDFs + Zou et al., arXiv:2502.11121).

What changed from the original paper:
- Related work (Section 2) rebuilt from the supplied sources; Table 1 extended to eight block-based methods.
- External references removed (surveys, detector papers, NIST, USC-SIPI, SSIM, image databases).
- Section 5.5: the RS / SPA / WS detectors (external references) replaced by the histogram chi-square
  used by Masud et al. — measured here with `chi2_experiment.py` on the same 76 crops and payloads
  (`results/chi2.json`). Ranking roughly doubles this statistic; the paper reports it as a trade-off.
- Method, other experiments, tables and figures unchanged (they come from `../block_stego/RB-LSB_package/run_experiments.py`).

```
python3 chi2_experiment.py      # about 30 seconds
```
