# Paper tables and figures

The scripts and recorded results behind
**[TorchTomo: Differentiable Scan Geometry for CT Self-Calibration and Motion Recovery](https://arxiv.org/abs/2612.22915)**
(arXiv:2612.22915). If you use these scripts or results, please
[cite the paper](../README.md#citation).

## Where each result comes from

| In the paper | Script | Recorded result |
| --- | --- | --- |
| Table Ia: operator times, PSNR, and adjoint defect | [`../libraries/compare_libraries.py`](../libraries/compare_libraries.py), [`dot_test.py`](dot_test.py) | [`../libraries/results/0.4.0/`](../libraries/results/0.4.0/README.md), [`results/dot_test.json`](results/dot_test.json), [`results/tables/table1a.tex`](results/tables/table1a.tex) |
| Table Ib: geometry-gradient cost against Thies et al. | [`../libraries/compare_geometry_gradients.py`](../libraries/compare_geometry_gradients.py), three sessions | [`results/geometry_gradients_s1.json`](results/geometry_gradients_s1.json) to `_s3`, [`results/tables/table1b.tex`](results/tables/table1b.tex) |
| Table II: centre of rotation on measured scans | [`../geometry/calibrate_real.py`](../geometry/calibrate_real.py), [`cor_stats.py`](cor_stats.py) | [`results/cor.json`](results/cor.json), [`results/cor_table.json`](results/cor_table.json), [`results/tables/table2.tex`](results/tables/table2.tex) |
| Fig. 2: nominal against calibrated FBP | [`make_fig2_calibration.py`](make_fig2_calibration.py) | [`results/figures/fig2_calibration.pdf`](results/figures/fig2_calibration.pdf) |
| Fig. 3: per-view shift and angle recovery | [`../geometry/correct_motion.py`](../geometry/correct_motion.py), [`motion_stats.py`](motion_stats.py), [`make_fig3_motion.py`](make_fig3_motion.py) | [`results/motion.json`](results/motion.json), [`results/motion_table.json`](results/motion_table.json), [`results/figures/fig3_motion.pdf`](results/figures/fig3_motion.pdf) |
| Gradient accuracy, CUDA float32 against PyTorch float64 | [`gradient_accuracy.py`](gradient_accuracy.py) | [`results/gradient_accuracy.json`](results/gradient_accuracy.json), [`results/tables/supplement_gradient_accuracy.tex`](results/tables/supplement_gradient_accuracy.tex) |

[`export_tables.py`](export_tables.py) writes every table as LaTeX and as
Markdown, in [`results/tables/final_tables.md`](results/tables/final_tables.md).
[`paired_stats.py`](paired_stats.py) holds the paired Wilcoxon tests with Holm
correction that the statistics scripts share.

## Rerun

From the repository root, with the environment from the [setup](../README.md#setup)
and a CUDA GPU:

```bash
THIES=/path/to/geometry_gradients_CT bash isbi/run_reruns.sh
```

`THIES` points at a checkout of Thies et al.'s source for Table Ib. The script
reruns every experiment, logs to `results/logs/`, and wraps each raw result with
[`provenance.py`](provenance.py), which records the torchtomo and benchmark
commits, versions, device, command, and time. The measured scans download from
Zenodo into `geometry/data/` on first use. The cross-library dot test needs ASTRA
and torch-radon; set `DOT_PYTHON` to an interpreter that has them.
