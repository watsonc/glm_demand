# Re-running Gandhi, Lu and Shi's MATLAB estimator past its iteration limit

Provenance for the paper's statement that the published DFF estimate of Gandhi, Lu and Shi
stops at an iteration limit rather than at a minimum of their criterion, and that letting
their code run on reaches a far lower objective.

`main_fullsample_converge.m` follows their `main_fullsample.m` (in their replication package,
`empirical application/`) with the 10,000-iteration cap on the optimizer removed and a tighter
tolerance (`test_stat2.m`), run on their data extract under three zero-sales treatments.
`converge_summary.txt` is the results table at the end of its MATLAB output. On their native
"keep all zeros" sample:

    beta at 10,000 iterations  -1.0256   objective 1222.2   (their published estimate)
    beta at convergence        -0.7024   objective    3.67

Requires MATLAB, their replication package (https://onlinelibrary.wiley.com/doi/full/10.3982/QE1593) unpacked so that
`./gandhi_matlab/replication files to QE 2022/` exists (it is not redistributed here), and
`work/dff/dff_offer_tags.csv` from `scripts/1_prep_dff/process_dff.jl`.

Our Julia port of the estimator, which is what the paper's tables use, is
`scripts/3_est/est_gandhi_dff.jl`; it converges to objective 3.65 from sixteen starts.
