# Appendix A table (Table A2): minimizing sets for beta_p of the Lieber and Wiemann (2025) estimator in their
# logit simulation design (Section 5, Table 1), from work/ez_mpec_lw_point_id_YYYYMMDD.csv
# (scripts/diagnostics/ez_mpec/lw_point_id.jl). A dataset is point-identified when no delta inside the bands
# sets every moment to zero (minimum objective >= 1e-6); its set is then the single minimizing beta_p
# (checked by profiling and a second start). Reported columns are from their Table 1 (zero-share fraction and
# median absolute error of their estimator), which stops at n = 5,000.
# Usage (repo root): python3 scripts/diagnostics/ez_mpec/make_lw_set_table.py [date]
import sys, glob
import pandas as pd
# default: the newest work/ez_mpec_lw_point_id_*.csv, as the other report generators do
date = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("work/ez_mpec_lw_point_id_*.csv"))[-1][-12:-4]
NMAX = 50000
LW = {500: (.133, .231), 750: (.110, .186), 1000: (.095, .185), 2000: (.068, .166),
      3000: (.054, .154), 4000: (.046, .150), 5000: (.040, .158)}
d = pd.read_csv(f"work/ez_mpec_lw_point_id_{date}.csv")
d = d[d.n <= NMAX]
d["pid"] = d.qmin >= 1e-6
assert d[~d.pid][["lo", "hi"]].notna().all().all()            # every zero-objective set has both endpoints
z = d[~d.pid & (d.n <= 5000)]
assert ((z.lo <= -3) & (z.hi >= -3)).all()                     # truth in every set at n <= 5,000
d["L"] = d.lo.where(~d.pid, d.bhat); d["U"] = d.hi.where(~d.pid, d.bhat)
f = lambda v: f"{v:.1f}".replace("-", "$-$")
rows = [r"\begin{tabular}{r cccc}", r"\toprule",
        r"$n$ & zero share & point-identified & median set & reported median abs.\ error \\", r"\midrule"]
for n, x in d.groupby("n"):
    lw = LW.get(n)
    zs = f"{x.zero.mean():.3f} / {lw[0]:.3f}" if lw else f"{x.zero.mean():.3f}"
    rows.append(f"{n:,}".replace(",", "{,}") + f" & {zs} & {100 * x.pid.mean():.0f}\\% & [{f(x.L.median())}, {f(x.U.median())}]"
                + f" & {lw[1]:.3f} \\\\" if lw else
                f"{n:,}".replace(",", "{,}") + f" & {zs} & {100 * x.pid.mean():.0f}\\% & [{f(x.L.median())}, {f(x.U.median())}] & -- \\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
open("output/ez_mpec_lw_sets.tex", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
