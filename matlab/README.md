# k-Wave MATLAB script (not included)

The k-Wave side of the comparison runs a MATLAB script, `kwave_example_Connectome1007.m`, from
**Bastien Guerin's lab**. It runs k-Wave 1.4 (`kspaceFirstOrder3D`, which launches the compiled
`kspaceFirstOrder-CUDA` v1.3 binary). The script simulates a 650 kHz single-element focused bowl
(80 mm radius of curvature, 61 mm aperture) through a 1 mm porosity map of the head.
Sound speed, density and absorption are linear in porosity between brain and bone values.

Neither the original script nor our corrected version is in this repository. To rerun the k-Wave side,
get the original script from its authors, make the changes below, and save the result here as
`matlab/kwave_example_Connectome1007_fixed.m`. `scripts/run_kwave.sh` and
`scripts/run_pose_checks.sh` call it from this folder.

## Changes from the original script

1. **Absorption power law.** The original sets `alpha_power = 1.1` with `alpha_mode = 'no_dispersion'`.
   The C++/CUDA binaries ignore `alpha_mode`, because only `alpha_coeff` and `alpha_power` reach the
   HDF5 input file. With y = 1.1 they therefore apply the dispersion term, and tan(πy/2) = −6.3 makes it large.
   - **Change:** use `alpha_power = 2` and rescale `alpha_coeff` by 0.65^1.1 / 0.65^2 = 1.473. Absorption at
     650 kHz is unchanged, and the dispersion term is zero in every solver.
   - **Time step:** y = 2 needs a small time step to be accurate, about 200 steps per period (CFL 0.08 at 0.35 mm and 0.11 at 0.25 mm).
     The step is chosen to be a whole number of steps per period.
2. **Source ramp.** The source starts with a smooth 3-cycle ramp, `0.5 (1 − cos(π min(t f / 3, 1)))`,
   instead of an abrupt sine start.
3. **Steady-state recording.** `p_rms` is recorded only over the last 10 whole periods (binary option `-s`).
   Recording starts after the wave has crossed the grid and 30 more periods have let the reverberations settle.
   The original averaged over the whole run, including the time before the wave arrived.
4. **Water calibration.** The script also runs the same bowl, grid and time step in a homogeneous medium with
   the brain values. The head result can then be read as a fraction of the free-field focal pressure.
   This matters because `p0` is the strength of an additive source, not a delivered pressure.
5. **Grid and placement checks.**
   - Grid vectors `x = (1:Nx)' − floor(Nx/2)` give exactly N points for odd and even N.
   - The bowl apex is given in mm, as the position of z index `td_z_index` on the 0.5 mm grid, so it stays
     in place at other grid spacings.
   - The script checks that the bowl fits in the grid and sits in the coupling medium (porosity 1).
6. **Settings and launch.**
   - All settings are fields of a `cfg` struct with defaults. The run scripts set them before calling the script.
   - The binary is launched with `system()`, and the large HDF5 files are deleted after each run.

## Settings used (`cfg`)

| field | value | meaning |
|---|---|---|
| `tag` | `ernie_dx0.35`, `ernie_dx0.25`, `ernie_local_dx0.25`, `ernie_glob_dx0.25` | output folder `out_Connectome1007_<tag>` |
| `dx` | 0.35, 0.25 | grid spacing [mm] |
| `data_file` | `work/standin_ernie/poro.mat` (or `standin_ernie_<pose>/`) | porosity volume from `comparison/ernie_setup.py` / `pose_ernie.py` |
| `td_z_index` | 243 | bowl apex at z = 58 mm |
| `alpha_power` | 2 | change 1 |
| `steps_per_period` | 200 | change 1 |
| `n_settle`, `n_win`, `n_ramp` | 30, 10, 3 | changes 2–3 [periods] |
| `run_water` | true (false for the pose checks) | change 4 |
| `solver` | `cuda` | `kspaceFirstOrder-CUDA` |
| `code_PATH`, `work` | k-Wave toolbox, temporary folder | set by the run scripts |

## Output read by the Python analysis

`out_Connectome1007_<tag>/p_rms.mat` (MATLAB `-v7.3`, i.e. HDF5) holds these variables:

- `p_rms`, `p_rms_water` [Pa], on the cropped grid with axes `xs`, `ys`, `zs` [mm].
- `poro_int`, the porosity interpolated onto that grid.
- `Nt`, `dt`, `t_head`, `t_water` (solver times [s]), `record_start_index` and `cfg`.

`comparison/warp_ernie.py` checks that LIFUWarp's grid and interpolated porosity match `xs`, `ys`, `zs` and `poro_int`.
