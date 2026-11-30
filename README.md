# Approximate mixed logit demand estimation in small markets

Replication code for [the paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7711600).

## Requirements

- **Julia 1.11.** From the repository root: `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
- **R** with `fixest`, `MASS`, and `broom` (called from Julia through RCall).
- **Python 3** with `pandas`.
- **Optional, not redistributed here**, each needed only for the corresponding comparison:
  - Grumps.jl, for CLEER. Without it, CLEER is skipped. To add it, with the macro-only patch:
    ```
    git clone https://github.com/NittanyLion/Grumps.jl grumps
    git -C grumps checkout 066850a && git -C grumps apply ../patches/grumps_macro_only.patch
    julia --project=. -e 'using Pkg; Pkg.develop(path = "grumps")'
    ```
  - The [Hortaçsu et al. (2023) replication package](https://onlinelibrary.wiley.com/doi/full/10.3982/QE2147),
    at `./hortacsu/`.
  - MATLAB and the [Gandhi, Lu, and Shi (2023) replication package](https://onlinelibrary.wiley.com/doi/full/10.3982/QE1593),
    at `./gandhi_matlab/`, for the convergence check in `scripts/gandhi_matlab_diagnostic/`.
- **Data.** The Dominick's Finer Foods (DFF) data are not redistributed. Place in `data/`:
  - `data_allstores.csv`, the canned tuna extract in the
    [Gandhi, Lu, and Shi (2023) replication files](https://onlinelibrary.wiley.com/doi/full/10.3982/QE1593)
    (`data_allstores.mat`, exported to CSV with the same column names);
  - `weeks.csv`, the DFF week table (week number, start date, end date).

## Running

Everything, in order (roughly two and a half days; resumes where it stopped if rerun):

```
bash scripts/run_all.sh            # --dry-run lists the stages, --from NAME starts at one
```

The estimation results are committed in `work/`, so the tables and figures can be
rebuilt from them in a few minutes (the DFF tables also need `work/dff/dff_processed.csv`, which
`julia --project=. scripts/1_prep_dff/process_dff.jl` writes in about 10 minutes):

```
julia --project=. scripts/report/gen_all_outputs.jl
julia --project=. scripts/report/gen_dff_tables.jl
julia --project=. scripts/report/gen_diagnostic_figure.jl
julia --project=. scripts/report/gen_gandhi_joint_figure.jl
julia --project=. scripts/report/gen_hortacsu_table.jl
julia --project=. scripts/diagnostics/dff_circulars.jl
python3 scripts/diagnostics/ez_mpec/make_lw_set_table.py
```

## Paper artifacts

Each file the paper includes and the script that writes it to `output/`
(`python3 scripts/check_manifest.py` checks this table against the code).

| Paper artifact | Produced by | Reads |
|---|---|---|
| `boxplots_results.png` | `report/gen_all_outputs.jl` | `work/sim_res_file_*.csv` |
| `computation_table.tex` | `report/gen_all_outputs.jl` | `work/sim_res_file_*.csv`, `work/hortacsu_stage_*.csv` |
| `dgp_table.tex` | `report/gen_all_outputs.jl` | `work/sim_res_file_*.csv` |
| `summary_table_F.tex` | `report/gen_all_outputs.jl` | `work/sim_res_file_*.csv` |
| `family_table_F.tex` | `report/gen_all_outputs.jl` | `work/sim_res_file_*.csv` |
| `correction_table_F.tex` | `report/gen_all_outputs.jl` | `work/sim_res_file_*.csv` |
| `dff_table.tex` | `report/gen_dff_tables.jl` | `work/dff_application_*.csv`, `work/dff_gandhi_multistart_*.csv`, `work/dff_sample_counts_*.csv`, `work/dff/dff_processed.csv`, `data/data_allstores.csv` |
| `dff_preferred_table.tex` | `report/gen_dff_tables.jl` | as `dff_table.tex` |
| `dff_circulars_table.tex` | `diagnostics/dff_circulars.jl` | `work/dff/dff_processed.csv`, `data/circulars/circulars.csv` |
| `gandhi_identification.png` | `report/gen_gandhi_joint_figure.jl` | `work/gandhi_joint_sets_*.csv` |
| `correction_diagnostic.png` | `report/gen_diagnostic_figure.jl` | `work/correction_diagnostic_trials_400*.csv` |
| `hortacsu_table.tex` | `report/gen_hortacsu_table.jl` | `work/hortacsu_stage_*.csv`, `work/glm_hortacsu_datasets_*.csv`, `work/hortacsu_elast_mae_*.csv` |
| `ez_mpec_lw_sets.tex` | `diagnostics/ez_mpec/make_lw_set_table.py` | `work/ez_mpec_lw_point_id_*.csv` |

## Layout

```
src/                       the GLM estimator (module GLMDemand)
scripts/main.jl            the Monte Carlo simulation
scripts/1_prep_dff/        DFF cleaning
scripts/2_prep_generated/  simulated data generating process
scripts/3_est/             competing estimators
scripts/estimate/          drivers that write work/*.csv
scripts/diagnostics/       checks reported in the text
scripts/report/            table and figure generators
```
