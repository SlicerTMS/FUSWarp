# FUSWarp

Transcranial focused-ultrasound (FUS) simulation using [Nvidia Warp](https://github.com/NVIDIA/warp).

**Authors:** Lipeng Ning, Michael Young, Steve Pieper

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

It is validated against MATLAB [k-Wave](https://github.com/ucl-bug/k-wave) and
[mSOUND](https://github.com/m-SOUND/mSOUND) on the SimNIBS *ernie* head (see [Benchmarks](#benchmarks)).

![head fields](benchmarks/results/figures/fig3_head_fields.png)

Calibrated head fields of k-Wave (top), FUSWarp (middle) and mSOUND (bottom) at 0.35, 0.25 and 0.2 mm, with the
profile along the beam.

## Installation

```bash
pip install "fuswarp @ git+https://github.com/LipengNing/FUSWarp"
```

With the extras for the benchmarks or the OpenLIFU integration:

```bash
pip install "fuswarp[benchmarks] @ git+https://github.com/LipengNing/FUSWarp"
pip install "fuswarp[openlifu] @ git+https://github.com/LipengNing/FUSWarp"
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

`benchmarks/` compares FUSWarp with MATLAB k-Wave and mSOUND on the same transcranial problem: the same grid,
medium and transducer, on 0.35, 0.25 and 0.2 mm grids. It also shows FUSWarp optimising the transducer pose, with
each optimised pose checked by k-Wave and mSOUND.

- **k-Wave (MATLAB):** k-Wave 1.4 run by a MATLAB script, with its set-up corrected.
- **FUSWarp:** this package.
- **mSOUND:** a one-way frequency-domain (mixed-domain) MATLAB toolbox (Gu and Jing).

Neither k-Wave nor mSOUND is part of this repository; see [Related repositories](#related-repositories).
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

k-Wave and FUSWarp times are on one NVIDIA RTX 4090 (24 GB); mSOUND has no GPU version and ran in MATLAB on
the CPU (Xeon W-3335, 16 cores). One run at a time. Fields are calibrated by each run's own free-field (water) run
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

\* Against k-Wave MATLAB at 0.25 mm.

- **Accuracy:** k-Wave is converged to about 1 % at 0.35 mm. FUSWarp needs 0.25 mm for the same accuracy,
  and from 0.25 mm on the two solvers agree.
- **Speed:** at equal accuracy (FUSWarp 0.25 mm vs k-Wave 0.35 mm) FUSWarp is about 12× faster.
  On the same grid it is 34–42× faster.
- **mSOUND** is fast on a CPU and exact in water, but through the skull it overestimates the focal pressure:
  +12 % at 0.25 mm, rising to +16 % (0.907) as its grid is refined to 0.125 mm.
  - It puts 3.7× k-Wave's pressure on the VIM at the initial placement, which lies on the deep tail of the focus.
- **k-Wave's original absorption law** (α-power 1.1 with `'no_dispersion'`): the CUDA binary ignores
  `'no_dispersion'` and applies the dispersion term, which makes compact bone 4106 instead of 3515 m/s.
  The focal pressure falls 2.6 %, the head field changes by 13 % and the focus moves 0.6 mm towards the bowl.
  MATLAB's own solver honours the option and gives the α-power 2 field of the corrected runs (within 0.3 % at
  0.35 mm), but it is 4× slower, so it was run at 0.35 mm only.
- **Pose optimisation:** at the initial placement the VIM receives 0.065 of the free-field focal pressure,
  because the head shifts the focus 9.5 mm.
  - **Search:** one FUSWarp reciprocal run (60 s) and an L-BFGS search over two tilts, two shifts and the gel
    standoff (173 s).
  - **Result:** the search finds a pose that centres the focus 0.8 mm from the VIM and raises its pressure to
    0.562 (8.6×) in k-Wave run at that pose. FUSWarp gives 0.559 there and mSOUND 0.609.
  - **Local search alone:** gradient ascent from the initial placement stops at a local optimum (4.6×).

### Running the benchmarks

Requirements: Linux, an NVIDIA GPU with ≥ 24 GB of memory, and Python ≥ 3.10.
The k-Wave runs also need MATLAB with the k-Wave 1.4 toolbox and its CUDA binary; the mSOUND runs need MATLAB
(any CPU; the 0.125 mm run uses about 100 GB of RAM).

```bash
pip install -e ".[benchmarks,test]"
scripts/download_ernie.sh                # SimNIBS 4 example dataset -> data/m2m_ernie
scripts/run_fuswarp.sh                   # ernie input, exact free field, FUSWarp runs, pose optimisation
KWAVE_TOOLBOX=/path/to/k-Wave scripts/run_kwave.sh   # needs benchmarks/matlab/kwave_example_Connectome1007_fixed.m
KWAVE_TOOLBOX=/path/to/k-Wave scripts/run_pose_checks.sh
scripts/download_msound.sh               # mSOUND toolbox (GPL-3) -> ext/mSOUND
scripts/run_msound.sh                    # mSOUND runs, pose checks and the plane-wave test
scripts/make_results.sh                  # summaries, figures and the PDF report in benchmarks/results/
```

The report can be rebuilt from the committed results alone: `python benchmarks/report/build_report.py`.
Paths can be changed with the environment variables `ERNIE_M2M`, `FUSWARP_WORK`, `KWAVE_OUT`, `MSOUND_PATH` and
`FUSWARP_TMP` (see `benchmarks/config.py`). Large intermediate outputs go to `work/` (several GB, not in git).

| Path | Contents |
|---|---|
| `benchmarks/*.py` | `ernie_setup.py` (head and placement), `exact_ernie.py` (exact free field), `warp_ernie.py` (FUSWarp runs), `msound_ernie.py` (mSOUND runs), `msound_layer_test.py`, `pose_ernie.py` (pose optimisation), `analyze_ernie.py`, `fig_ernie.py`, `fig_pose.py`; paths in `config.py` |
| `benchmarks/matlab/` | how to obtain and correct the k-Wave MATLAB script (not included; its outputs go here); `msound_ernie.m`, `msound_layer.m`: our mSOUND drivers |
| `benchmarks/report/` | builds the PDF report from `benchmarks/results/` |
| `benchmarks/results/` | summaries (`ernie_summary.json`, `pose/`, `msound_layer_test.json`), figures and the report |
| `scripts/` | `download_ernie.sh`, `download_msound.sh`, `run_fuswarp.sh`, `run_kwave.sh`, `run_pose_checks.sh`, `run_msound.sh`, `make_results.sh` |

## Related repositories

The benchmarks call these packages; none of them is included here.

- **k-Wave** (B. Treeby and B. Cox): MATLAB toolbox, [github.com/ucl-bug/k-wave](https://github.com/ucl-bug/k-wave)
  ([k-wave.org](http://www.k-wave.org)). The benchmarks use k-Wave 1.4 with its CUDA binary
  `kspaceFirstOrder-CUDA`; Python interface and binaries:
  [github.com/waltsims/k-wave-python](https://github.com/waltsims/k-wave-python).
- **mSOUND** (J. Gu and Y. Jing): MATLAB toolbox, [github.com/m-SOUND/mSOUND](https://github.com/m-SOUND/mSOUND)
  (GPL-3). `scripts/download_msound.sh` fetches it into `ext/mSOUND`; it is used unchanged.
- **TMSWarp** (S. Pieper): the companion Warp-based solver for transcranial magnetic stimulation,
  [github.com/pieper/TMSWarp](https://github.com/pieper/TMSWarp).
- **NVIDIA Warp:** [github.com/NVIDIA/warp](https://github.com/NVIDIA/warp).
- **SimNIBS** (head model *ernie*): [github.com/simnibs/simnibs](https://github.com/simnibs/simnibs).
- **OpenLIFU** (optional integration): [github.com/OpenwaterHealth/OpenLIFU-python](https://github.com/OpenwaterHealth/OpenLIFU-python).

## Acknowledgements

- **k-Wave script.** The k-Wave simulation is based on the MATLAB script `kwave_example_Connectome1007.m`
  from **Bastien Guerin's lab**. The script itself is not distributed here.
  We changed its absorption power law, source ramp, steady-state recording, free-field calibration and
  grid checks. [`benchmarks/matlab/README.md`](benchmarks/matlab/README.md) lists every change.
- **Head model.** The *ernie* example head model is from
  [SimNIBS](https://simnibs.github.io/simnibs/build/html/dataset.html).

## License

Apache License 2.0 (see [LICENSE](LICENSE)). The ernie head model is downloaded from SimNIBS and the mSOUND
toolbox from its GitHub repository; neither is part of this repository. To cite FUSWarp, see
[CITATION.cff](CITATION.cff).
