# Paper 1 analysis scripts

Three scripts reproduce the numbers and figures of the paper ("Extending Three-Dimensional X-ray Particle Tracking
Velocimetry to Faster Flows in Porous Media") and its SI from the Zenodo records. They run on the CPU and do not repeat
any reconstruction.

| Script | Steps (`RUN_STEPS`) | Run time |
|---|---|---|
| `analyse_capillary.py` | - | 10 s |
| `analyse_simulation.py` | `main_run`, `extra_runs` | 5 min |
| `analyse_porous.py` | `numbers`, `masks`, `filters`, `tail`, `fields` | 50 min |

`analysis_functions.py` holds the shared code and the data paths.

## Set-up

1. Download the capillary, porous-glass and simulation records from Zenodo into one folder. Unpack
   `Capillary_processed_results.zip` and `Porous_glass_processed_results.zip` into `Processed results/Experimental`,
   `Simulation_processed_results.zip` into `Processed results` and `Simulation_raw_data.zip` into `Raw data`.
2. Set `DATA_ROOT` in `analysis_functions.py`, or change `ZENODO_DIR` (the folder of step 1) and `PAPER_RESULTS_DIR`
   (the output folder) there.
3. Use the Python environment of the repository. The `fields` step also needs the `ptv_interpolation` package; set its
   folder in `analyse_porous.py`.

## Running

Open a script and run it. There are no command-line arguments; the settings are at the top of each script. The output
goes to `PAPER_RESULTS_DIR/<script>/`, and the numbers are also printed. `analyse_capillary.py` and the `numbers` step of
`analyse_porous.py` rewrite the published `linked_trajectories.csv` files with the same content.

## Where to find each result

| Paper item | Script | Output |
|---|---|---|
| Velocities in the Fig. 1 caption, Table I | capillary | `numbers.txt` |
| Fig. 4 | capillary | `fig4_capillary` |
| Table II, Table S4, settling, Weissenberg and Stokes numbers (SI S1) | porous | `numbers.txt` |
| Fig. 6 | porous | `fig6_velocity_distributions` |
| Fig. 7, correlation of the interpolated fields (SI S8) | porous | `fig7_fields`, `fields.txt` |
| Pore-mask sensitivity (SI S1), mean pore size | porous | `masks.txt` |
| Table S3 | porous | `filters.txt` |
| 1 uL/min tail (Sec. IV A 2, SI S6), Fig. S2 | porous | `tail.txt`, `si_tail` |
| Recall, precision, v50, errors, persistence, linearity (Sec. IV B), SI S7, S9 and S11 | simulation | `numbers.txt` |
| Figs 9, 10 and 11 | simulation | `fig9_recall`, `fig10_abs_velocity_error`, `fig11_linearity` |
| Figs S3 and S4 | simulation | `si_angular_error`, `si_position_error` |
| Figs S5 and S6 | simulation | `si_tolerance_curve`, `si_precision_velocity` |
| Table S1, confidence interval of the v50 ratio, repeated and merged runs (SI S11) | simulation | `extra_runs.txt` |

Not produced here: the 3D renders (Figs 5 and 8), the run times and GPU memory (SI S3), and the reconstruction settings,
which are in the `recon_*.py` scripts.
