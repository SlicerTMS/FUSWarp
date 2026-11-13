# k-Wave (MATLAB) versus LIFUWarp

**Authors:** Lipeng Ning, Michael Young, Steve Pieper

This repository compares two acoustic solvers on a transcranial focused-ultrasound problem in a real head.

- **k-Wave (MATLAB)**: k-Wave 1.4 run by a MATLAB script, with its set-up corrected.
- **LIFUWarp**: a differentiable finite-difference solver on [NVIDIA Warp](https://github.com/NVIDIA/warp)
  (`src/lifuwarp`).

Both solve the same problem: the same grid, medium and transducer, on 0.35, 0.25 and 0.2 mm grids.
The repository also shows LIFUWarp optimising the transducer pose, with each optimised pose checked by k-Wave.

The full write-up is [`results/kwave_vs_lifuwarp_report.pdf`](results/kwave_vs_lifuwarp_report.pdf) (8 pages).

## Problem

- **Head:** the SimNIBS example subject *ernie*. The tissue labels are turned into the 1 mm porosity volume
  the MATLAB script reads. Sound speed, density and absorption are linear between brain and bone values.
- **Target:** the left VIM, MNI (−14, −18, 0).
- **Transducer:** the script's single-element focused bowl.
  - 80 mm radius of curvature and 61 mm aperture (F-number 1.31).
  - 650 kHz, continuous wave.
  - Placed over the left temporal bone with its geometric focus on the VIM.

![set-up](results/figures/fig1_setup.png)

## Results

All times are on one NVIDIA RTX 4090 (24 GB), one run at a time. Fields are calibrated by each run's own
free-field (water) run with the same grid and bowl.

| Run | Cells | Time (head + water) | Focal ÷ free field | Focal-region field difference* | Focus position* |
|---|---:|---:|---:|---:|---:|
| k-Wave MATLAB 0.35 mm | 30 M | 1,044 s | 0.787 | 1.4 % | 0.14 mm |
| k-Wave MATLAB 0.25 mm | 83 M | 2,951 s | 0.784 | reference | reference |
| k-Wave MATLAB 0.2 mm | 162 M | not run: needs ≈ 30 GB of GPU memory | | | |
| LIFUWarp 0.35 mm | 30 M | 25 s | 0.791 | 3.5 % | 0.66 mm |
| LIFUWarp 0.25 mm | 83 M | 86 s | 0.785 | 1.4 % | 0.20 mm |
| LIFUWarp 0.2 mm | 162 M | 199 s | 0.790 | 1.1 % | 0.14 mm |

\* Against k-Wave MATLAB at 0.25 mm.

- **Accuracy:** k-Wave is converged to about 1 % at 0.35 mm. LIFUWarp needs 0.25 mm for the same accuracy,
  and from 0.25 mm on the two solvers agree.
- **Speed:** at equal accuracy (LIFUWarp 0.25 mm vs k-Wave 0.35 mm) LIFUWarp is about 12× faster.
  On the same grid it is 34–42× faster.
- **Pose optimisation:** at the initial placement the VIM receives 0.065 of the free-field focal pressure,
  because the head shifts the focus 9.5 mm.
  - **Search:** one LIFUWarp reciprocal run (60 s) and an L-BFGS search over two tilts, two shifts and the gel
    standoff (173 s).
  - **Result:** the search finds a pose that centres the focus 0.8 mm from the VIM and raises its pressure to
    0.562 (8.6×) in k-Wave run at that pose. LIFUWarp gives 0.559 there.
  - **Local search alone:** gradient ascent from the initial placement stops at a local optimum (4.6×).

![head fields](results/figures/fig3_head_fields.png)

## Repository layout

| Path | Contents |
|---|---|
| `src/lifuwarp/` | the LIFUWarp solver package (`fdtd_warp.py` solver, `geometry.py`, `head.py`, `ct_head.py`, `reciprocity.py`, ...) |
| `tests/` | solver tests: analytic Green's function, absorption, Rayleigh integral, adjoint gradients |
| `comparison/` | the comparison: `ernie_setup.py`, `exact_ernie.py`, `warp_ernie.py`, `pose_ernie.py`, `analyze_ernie.py`, `fig_ernie.py`, `fig_pose.py`; paths in `config.py` |
| `matlab/` | how to obtain and correct the k-Wave MATLAB script (not included); its outputs go here |
| `scripts/` | `download_ernie.sh`, `run_lifuwarp.sh`, `run_kwave.sh`, `run_pose_checks.sh`, `make_results.sh` |
| `report/` | builds the PDF report from `results/` |
| `results/` | summaries (`ernie_summary.json`, `pose/`), figures and the report |

Large intermediate outputs go to `work/` (several GB, not in git).

## Reproducing

Requirements: Linux, an NVIDIA GPU with ≥ 24 GB of memory, and Python ≥ 3.10.
The k-Wave side also needs MATLAB with the k-Wave 1.4 toolbox and its CUDA binary.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[comparison,test]"
pytest                                   # solver tests
scripts/download_ernie.sh                # SimNIBS 4 example dataset -> data/m2m_ernie
scripts/run_lifuwarp.sh                  # ernie input, exact free field, LIFUWarp runs, pose optimisation
KWAVE_TOOLBOX=/path/to/k-Wave scripts/run_kwave.sh          # needs matlab/kwave_example_Connectome1007_fixed.m
KWAVE_TOOLBOX=/path/to/k-Wave scripts/run_pose_checks.sh
scripts/make_results.sh                  # results/*.json, results/figures, results/kwave_vs_lifuwarp_report.pdf
```

The report can be rebuilt from the committed results alone: `python report/build_report.py`.
Paths can be changed with the environment variables `ERNIE_M2M`, `KWL_WORK` and `KWAVE_OUT`
(see `comparison/config.py`).

## Acknowledgements

- **k-Wave script.** The k-Wave simulation is based on the MATLAB script `kwave_example_Connectome1007.m`
  from **Bastien Guerin's lab**. The script itself is not distributed here.
  We changed its absorption power law, source ramp, steady-state recording, free-field calibration and
  grid checks. [`matlab/README.md`](matlab/README.md) lists every change.
- **Software.** [k-Wave](http://www.k-wave.org) (B. Treeby and B. Cox) and [NVIDIA Warp](https://github.com/NVIDIA/warp).
- **Head model.** The *ernie* example head model is from [SimNIBS](https://simnibs.github.io/simnibs/build/html/dataset.html).

## License

Apache License 2.0 (see [LICENSE](LICENSE)). The ernie head model is downloaded from SimNIBS and is not
part of this repository.
