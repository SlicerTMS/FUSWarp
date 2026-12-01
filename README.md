# FUSWarp

Transcranial focused-ultrasound (FUS) simulation using [Nvidia Warp](https://github.com/NVIDIA/warp).

**Authors:** Lipeng Ning, Michael Young, Steve Pieper

FUSWarp is developed based on [TMSWarp](https://github.com/pieper/TMSWarp) by Steve Pieper, a Warp-based
simulator for transcranial magnetic stimulation (see [Acknowledgements](#acknowledgements)).

FUSWarp is a differentiable finite-difference time-domain (FDTD) acoustic solver that runs on the GPU
(`src/fuswarp`):

- **Solver** (`fdtd_warp.py`): linear-acoustics FDTD on a staggered grid (4th order in space, leap-frog in
  time) with a split-field PML, heterogeneous sound speed, density and absorption, and transducer surfaces
  sampled as additive sources.
- **Gradients:** adjoint gradients (checkpointed `wp.Tape`) of any objective with respect to element delays,
  amplitudes, transducer pose and sound speed (`value_and_grad`).
- **Reciprocity** (`reciprocity.py`): one point-source run per control point gives the transfer coefficient from
  every element to that point, for time-reversal focusing and constrained beamforming.
- **Heads** (`head.py`, `ct_head.py`): scenes from SimNIBS head models and CT volumes (porosity model of bone),
  with focused-bowl placement over the skull.
- **OpenLIFU** (`openlifu_compat.py`, optional): run OpenLIFU's simulation pipeline on the Warp solver.

It is validated against MATLAB [k-Wave](https://github.com/ucl-bug/k-wave),
[mSOUND](https://github.com/m-SOUND/mSOUND) and [BabelViscoFDTD](https://github.com/ProteusMRIgHIFU/BabelViscoFDTD),
the solver of [BabelBrain](https://proteusmrighifu.github.io/BabelBrain/), on the SimNIBS *ernie* head (see
[Benchmarks](#benchmarks)).

![head fields](benchmarks/results/figures/fig3_head_fields.png)

Calibrated head fields of k-Wave, FUSWarp, mSOUND and BabelViscoFDTD (rows) at 0.35, 0.25 and 0.2 mm, with the
profile along the beam.

## Installation

```bash
pip install "fuswarp @ git+https://github.com/SlicerTMS/FUSWarp"
```

With the extras for the benchmarks or the OpenLIFU integration:

```bash
pip install "fuswarp[benchmarks] @ git+https://github.com/SlicerTMS/FUSWarp"
pip install "fuswarp[openlifu] @ git+https://github.com/SlicerTMS/FUSWarp"
```

Warp runs on an NVIDIA GPU (CUDA) and, more slowly, on the CPU.

## Development

This project can use [pixi](https://pixi.sh) for environment management:

```bash
cd FUSWarp
pixi install
pixi run pytest -v
```

Or with pip directly:

```bash
pip install -e ".[test]"
pytest -v
```

The tests check the solver against analytic solutions (free-space Green's function, plane-wave absorption,
Rayleigh integral) and the adjoint gradients against finite differences. They run on the GPU in seconds and on
the CPU in about two minutes.

## Benchmarks

`benchmarks/` compares FUSWarp with MATLAB k-Wave, mSOUND and BabelViscoFDTD on the same transcranial problem: the
same grid, medium and transducer, on 0.35, 0.25 and 0.2 mm grids. It also shows FUSWarp optimising the transducer
pose, with each optimised pose checked by the other three solvers.

- **k-Wave (MATLAB):** k-Wave 1.4 run by a MATLAB script, with its set-up corrected.
- **FUSWarp:** this package.
- **mSOUND:** a one-way frequency-domain (mixed-domain) MATLAB toolbox (Gu and Jing).
- **BabelViscoFDTD:** the GPU viscoelastic FDTD solver of the BabelBrain planning software (Pichardo), run from
  Python with BabelBrain's settings, as a fluid (shear speed 0) from the same exact source plane as mSOUND.

None of k-Wave, mSOUND and BabelViscoFDTD is part of this repository; see [Related repositories](#related-repositories).
The full write-up is [`benchmarks/results/kwave_vs_fuswarp_report.pdf`](benchmarks/results/kwave_vs_fuswarp_report.pdf)
(14 pages).

### Problem

- **Head:** the SimNIBS example subject *ernie*. The tissue labels are turned into the 1 mm porosity volume
  the MATLAB script reads. Sound speed, density and absorption are linear between brain and bone values.
- **Target:** the left VIM, MNI (−14, −18, 0).
- **Transducer:** the script's single-element focused bowl.
  - 80 mm radius of curvature and 61 mm aperture (F-number 1.31).
  - 650 kHz, continuous wave.
  - Placed over the left temporal bone with its geometric focus on the VIM.

![set-up](benchmarks/results/figures/fig1_setup.png)

### Results

k-Wave, FUSWarp and BabelViscoFDTD times are on one NVIDIA RTX 4090 (24 GB); mSOUND has no GPU version and ran
in MATLAB on the CPU (Xeon W-3335, 16 cores). One run at a time. Fields are calibrated by each run's own free-field (water) run
with the same grid and bowl.

| Run | Cells | Time (head + water) | Focal ÷ free field | Focal-region field difference* | Focus position* |
|---|---:|---:|---:|---:|---:|
| k-Wave MATLAB 0.35 mm | 30 M | 1,044 s | 0.787 | 1.4 % | 0.14 mm |
| k-Wave MATLAB 0.25 mm | 83 M | 2,951 s | 0.784 | reference | reference |
| k-Wave MATLAB 0.2 mm | 162 M | not run: needs ≈ 30 GB of GPU memory | | | |
| FUSWarp 0.35 mm | 30 M | 25 s | 0.791 | 3.5 % | 0.66 mm |
| FUSWarp 0.25 mm | 83 M | 86 s | 0.785 | 1.4 % | 0.20 mm |
| FUSWarp 0.2 mm | 162 M | 199 s | 0.790 | 1.1 % | 0.14 mm |
| mSOUND 0.35 mm (CPU) | 27 M | 20 s | 0.847 | 13.8 % | 0.57 mm |
| mSOUND 0.25 mm (CPU) | 74 M | 36 s | 0.881 | 17.1 % | 0.72 mm |
| mSOUND 0.2 mm (CPU) | 144 M | 69 s | 0.893 | 19.1 % | 0.90 mm |
| BabelViscoFDTD 0.35 mm | 34 M | 268 s | 0.790 | 2.7 % | 0.49 mm |
| BabelViscoFDTD 0.25 mm | 88 M | 848 s | 0.786 | 0.9 % | 0.16 mm |
| BabelViscoFDTD 0.2 mm | 165 M | 1,932 s | 0.791 | 1.1 % | 0.12 mm |

\* Against k-Wave MATLAB at 0.25 mm.

- **Accuracy:** k-Wave is converged to about 1 % at 0.35 mm. FUSWarp needs 0.25 mm for the same accuracy,
  and from 0.25 mm on the two solvers agree.
- **Speed:** at equal accuracy (FUSWarp 0.25 mm vs k-Wave 0.35 mm) FUSWarp is about 12× faster.
  On the same grid it is 34–42× faster.
- **mSOUND** is fast on a CPU and exact in water, but through the skull it overestimates the focal pressure:
  +12 % at 0.25 mm, rising to +16 % (0.907) as its grid is refined to 0.125 mm.
  - It puts 3.7× k-Wave's pressure on the VIM at the initial placement, which lies on the deep tail of the focus.
- **BabelViscoFDTD** (BabelBrain's solver), given the same fluid medium, agrees with k-Wave as closely as FUSWarp
  (0.9 % at 0.25 mm). It is 3.5× faster than k-Wave and 10× slower than FUSWarp on the same grid: it updates 15
  viscoelastic fields per cell and takes twice the time steps.
  - Its cells include its PML and start at the source plane, 2 mm in front of the bowl rim, as for mSOUND.
- **Pose optimisation:** at the initial placement the VIM receives 0.065 of the free-field focal pressure,
  because the head shifts the focus 9.5 mm.
  - **Search:** one FUSWarp reciprocal run (60 s) and an L-BFGS search over two tilts, two shifts and the gel
    standoff (173 s).
  - **Result:** the search finds a pose that centres the focus 0.8 mm from the VIM and raises its pressure to
    0.562 (8.6×) in k-Wave run at that pose. FUSWarp gives 0.559 there, BabelViscoFDTD 0.561 and mSOUND 0.609.
  - **Local search alone:** gradient ascent from the initial placement stops at a local optimum (4.6×).

### Running the benchmarks

Requirements: Linux, an NVIDIA GPU with ≥ 24 GB of memory, and Python ≥ 3.10.
The k-Wave runs also need MATLAB with the k-Wave 1.4 toolbox and its CUDA binary; the mSOUND runs need MATLAB
(any CPU; the 0.125 mm run uses about 100 GB of RAM); the BabelViscoFDTD runs need a separate Python environment with
BabelViscoFDTD and CuPy (see `scripts/run_babel.sh`).

```bash
pip install -e ".[benchmarks,test]"
scripts/download_ernie.sh                # SimNIBS 4 example dataset -> data/m2m_ernie
scripts/run_fuswarp.sh                   # ernie input, exact free field, FUSWarp runs, pose optimisation
KWAVE_TOOLBOX=/path/to/k-Wave scripts/run_kwave.sh   # needs benchmarks/matlab/kwave_example_Connectome1007_fixed.m
KWAVE_TOOLBOX=/path/to/k-Wave scripts/run_pose_checks.sh
scripts/download_msound.sh               # mSOUND toolbox (GPL-3) -> ext/mSOUND
scripts/run_msound.sh                    # mSOUND runs, pose checks and the plane-wave test
BABEL_PYTHON=/path/to/python scripts/run_babel.sh   # BabelViscoFDTD runs, pose checks and the homogeneous check
scripts/make_results.sh                  # summaries, figures and the PDF report in benchmarks/results/
```

The report can be rebuilt from the committed results alone: `python benchmarks/report/build_report.py`.
Paths can be changed with the environment variables `ERNIE_M2M`, `FUSWARP_WORK`, `KWAVE_OUT`, `MSOUND_PATH`,
`FUSWARP_TMP`, `BABEL_PYTHON` and `BABEL_GPU` (see `benchmarks/config.py`). Large intermediate outputs go to `work/` (several GB, not in git).

| Path | Contents |
|---|---|
| `benchmarks/*.py` | `ernie_setup.py` (head and placement), `exact_ernie.py` (exact free field), `warp_ernie.py` (FUSWarp runs), `msound_ernie.py` (mSOUND runs), `msound_layer_test.py`, `babel_ernie.py` with `babel_run.py` (BabelViscoFDTD runs), `babel_check.py`, `pose_ernie.py` (pose optimisation), `analyze_ernie.py`, `fig_ernie.py`, `fig_pose.py`; paths in `config.py` |
| `benchmarks/matlab/` | how to obtain and correct the k-Wave MATLAB script (not included; its outputs go here); `msound_ernie.m`, `msound_layer.m`: our mSOUND drivers |
| `benchmarks/report/` | builds the PDF report from `benchmarks/results/` |
| `benchmarks/results/` | summaries (`ernie_summary.json`, `pose/`, `msound_layer_test.json`, `babel_check.json`), figures and the report |
| `scripts/` | `download_ernie.sh`, `download_msound.sh`, `run_fuswarp.sh`, `run_kwave.sh`, `run_pose_checks.sh`, `run_msound.sh`, `run_babel.sh`, `make_results.sh` |

## Related repositories

The benchmarks call these packages; none of them is included here.

- **k-Wave** (B. Treeby and B. Cox): MATLAB toolbox, [github.com/ucl-bug/k-wave](https://github.com/ucl-bug/k-wave)
  ([k-wave.org](http://www.k-wave.org)). The benchmarks use k-Wave 1.4 with its CUDA binary
  `kspaceFirstOrder-CUDA`; Python interface and binaries:
  [github.com/waltsims/k-wave-python](https://github.com/waltsims/k-wave-python).
- **mSOUND** (J. Gu and Y. Jing): MATLAB toolbox, [github.com/m-SOUND/mSOUND](https://github.com/m-SOUND/mSOUND)
  (GPL-3). `scripts/download_msound.sh` fetches it into `ext/mSOUND`; it is used unchanged.
- **BabelBrain** (S. Pichardo): transcranial ultrasound planning software,
  [github.com/ProteusMRIgHIFU/BabelBrain](https://github.com/ProteusMRIgHIFU/BabelBrain)
  ([documentation](https://proteusmrighifu.github.io/BabelBrain/)); cite Pichardo, IEEE TUFFC 70(7):587–599 (2023),
  [doi:10.1109/TUFFC.2023.3274046](https://doi.org/10.1109/TUFFC.2023.3274046). Its solver **BabelViscoFDTD**
  (BSD-3): [github.com/ProteusMRIgHIFU/BabelViscoFDTD](https://github.com/ProteusMRIgHIFU/BabelViscoFDTD), installed
  with pip (`pip install BabelViscoFDTD cupy-cuda12x`) and used unchanged. The comparison reports measurements made
  with it; it does not imply an endorsement by its authors.
- **TMSWarp** (S. Pieper): the Warp-based simulator for transcranial magnetic stimulation on which FUSWarp is
  based, [github.com/pieper/TMSWarp](https://github.com/pieper/TMSWarp) (Apache-2.0).
- **NVIDIA Warp:** [github.com/NVIDIA/warp](https://github.com/NVIDIA/warp).
- **SimNIBS** (head model *ernie*): [github.com/simnibs/simnibs](https://github.com/simnibs/simnibs).
- **OpenLIFU** (optional integration): [github.com/OpenwaterHealth/OpenLIFU-python](https://github.com/OpenwaterHealth/OpenLIFU-python).

## Acknowledgements

- **TMSWarp.** FUSWarp is developed based on [TMSWarp](https://github.com/pieper/TMSWarp), developed by
  **Steve Pieper** (Copyright 2024 SlicerTMS Contributors, Apache-2.0). FUSWarp builds on its approach of GPU
  simulation in NVIDIA Warp and follows its repository layout, packaging, tests and benchmarks structure.
- **k-Wave script.** The k-Wave simulation is based on the MATLAB script `kwave_example_Connectome1007.m`
  from **Bastien Guerin's lab**. The script itself is not distributed here.
  We changed its absorption power law, source ramp, steady-state recording, free-field calibration and
  grid checks. [`benchmarks/matlab/README.md`](benchmarks/matlab/README.md) lists every change.
- **Head model.** The *ernie* example head model is from
  [SimNIBS](https://simnibs.github.io/simnibs/build/html/dataset.html).

## License

Apache License 2.0, as for TMSWarp (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). The ernie head model is downloaded from SimNIBS, the mSOUND toolbox
from its GitHub repository and BabelViscoFDTD (BSD-3) from PyPI; none of them is part of this repository.
`benchmarks/babel_run.py` reproduces BabelBrain's time-step rounding rule; its BSD-3 notice is in [NOTICE](NOTICE). To cite FUSWarp, see
[CITATION.cff](CITATION.cff).
