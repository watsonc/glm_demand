#!/usr/bin/env bash
# run_all.sh — regenerate every number in the paper, surviving crashes.
#
# Usage (run detached, from outside the editor):
#   cd <repository root>
#   mkdir -p work/run_logs
#   setsid nohup bash scripts/run_all.sh > work/run_logs/console.log 2>&1 &
#
#   bash scripts/run_all.sh --dry-run    # print the plan and exit
#   bash scripts/run_all.sh --fresh      # forget completed stages and start over
#   bash scripts/run_all.sh --from NAME  # skip everything before stage NAME
#
#   GLMD_SKIP_STAGES=a,b  skip those stages entirely, for a partial regeneration
#   GLMD_BLAS_THREADS=n   fix the BLAS thread count (see below)
#
# Each stage writes a marker under work/run_state/ when it succeeds, so re-running the
# script resumes at the first unfinished stage instead of redoing work. Stages that crash
# are retried; main.jl is retried many times because it resumes from its own CSV and a long run
# can be killed for memory partway through.
#
# Stages run STRICTLY SERIALLY. main.jl peaks near 6.2 GB and can be OOM-killed on a smaller machine;
# running anything alongside it risks that.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
JULIA="${JULIA:-julia}"
RETRY_WAIT="${RETRY_WAIT:-20}"
STALL_LIMIT="${STALL_LIMIT:-3}"
# main.jl's resident memory grows by ~0.4 GB per CLEER trial (Julia's heap keeps growing while
# memory is free), reaching 12+ GB over a long run. Once the machine starts swapping it crawls
# rather than dying, so a stage's process is terminated when it passes RSS_LIMIT_GB and the
# retry resumes it from its own CSV, losing at most the trial in progress.
RSS_LIMIT_GB="${RSS_LIMIT_GB:-11}"
STATEDIR="$ROOT/work/run_state"
LOGDIR="$ROOT/work/run_logs"
mkdir -p "$STATEDIR" "$LOGDIR"
MASTER="$LOGDIR/run_all_$(date +%Y%m%d_%H%M%S).log"

DRY=0; FROM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --fresh)   rm -f "$STATEDIR"/*.done; echo "cleared stage markers"
               # stage logs append across runs; park the old ones so a log's tail is this run's
               if ls "$LOGDIR"/*.log >/dev/null 2>&1; then
                 old="$LOGDIR/previous_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$old"; mv "$LOGDIR"/*.log "$old"/
                 echo "moved earlier stage logs to $old"
               fi ;;
    --from)    shift; FROM="${1:-}" ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac; shift
done

log() { printf '%s | %s\n' "$(date '+%F %T')" "$*" | tee -a "$MASTER"; }
fmt() { local s=$1; printf '%dh%02dm%02ds' $((s/3600)) $(((s%3600)/60)) $((s%60)); }

STARTED=0
run_stage() {
  local name=$1 attempts=$2; shift 2
  if [ -n "$FROM" ] && [ "$STARTED" -eq 0 ]; then
    if [ "$name" = "$FROM" ]; then STARTED=1; else log "SKIP  $name (before --from $FROM)"; return 0; fi
  fi
  case ",${GLMD_SKIP_STAGES:-}," in
    *",$name,"*) log "SKIP  $name (named in GLMD_SKIP_STAGES)"; return 0 ;;
  esac
  local marker="$STATEDIR/$name.done"
  if [ -f "$marker" ]; then log "SKIP  $name (completed $(cat "$marker"))"; return 0; fi
  if [ "$DRY" -eq 1 ]; then log "PLAN  $name  [$attempts attempt(s)]  $*"; return 0; fi

  # Retrying only helps when a crash lost progress that a resume can recover (the OOM case).
  # A deterministic bug fails identically every time, so we also stop after STALL_LIMIT
  # consecutive failures during which the stage's progress file did not grow.
  local attempt=1 rc=0 t0 dt stalls=0 before after
  while [ "$attempt" -le "$attempts" ]; do
    before=$(progress_size "$name")
    log "START $name (attempt $attempt/$attempts)"
    t0=$SECONDS
    "$@" >> "$LOGDIR/$name.log" 2>&1 &
    local child=$!
    rss_watchdog "$child" "$name" &
    local dog=$!
    wait "$child"; rc=$?
    kill "$dog" 2>/dev/null; wait "$dog" 2>/dev/null
    dt=$(( SECONDS - t0 ))
    if [ "$rc" -eq 0 ]; then
      date '+%F %T' > "$marker"
      log "DONE  $name in $(fmt "$dt")"
      return 0
    fi
    after=$(progress_size "$name")
    log "FAIL  $name exit $rc after $(fmt "$dt") — see $LOGDIR/$name.log"
    if [ "$after" -gt "$before" ]; then
      stalls=0; log "      progress was made before the crash (resume point advanced); retrying"
    else
      stalls=$(( stalls + 1 ))
      if [ "$stalls" -ge "$STALL_LIMIT" ]; then
        log "GIVE UP $name: $stalls consecutive failures with no progress — this is a deterministic error, not a crash. Last lines of the stage log:"
        tail -n 25 "$LOGDIR/$name.log" | grep -v "^\s*$" | tail -n 12 | sed 's/^/      | /' | tee -a "$MASTER"
        exit 1
      fi
      log "      no progress since last attempt ($stalls/$STALL_LIMIT before giving up)"
    fi
    attempt=$(( attempt + 1 ))
    [ "$attempt" -le "$attempts" ] && sleep "$RETRY_WAIT"
  done
  log "GIVE UP $name after $attempts attempts — stopping so the failure is visible"
  exit 1
}

# Terminate a stage's process (and its julia child, if the command is a wrapper) once its
# resident memory exceeds RSS_LIMIT_GB; run_stage then retries and the stage resumes.
rss_watchdog() {
  local pid=$1 name=$2 limit_kb=$(( RSS_LIMIT_GB * 1024 * 1024 )) rss
  while kill -0 "$pid" 2>/dev/null; do
    rss=$( { ps -o rss= -p "$pid"; ps -o rss= --ppid "$pid"; } 2>/dev/null | sort -n | tail -1 | tr -d ' ')
    if [ -n "$rss" ] && [ "$rss" -gt "$limit_kb" ]; then
      log "MEMORY $name at $(( rss / 1024 )) MB > ${RSS_LIMIT_GB} GB — terminating for a resume"
      pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null
      return 0
    fi
    sleep 30
  done
}

# Size of the file a stage appends to as it progresses; 0 where a stage writes only at the
# end (those stages restart from scratch, so any failure counts as a stall).
progress_size() {
  case "$1" in
    main_simulation)
      local f; f=$(ls -t "$ROOT"/work/sim_res_file_*.csv 2>/dev/null | grep -v archived | head -1)
      [ -n "$f" ] && wc -c < "$f" || echo 0 ;;
    *) echo 0 ;;
  esac
}

# ── preflight ───────────────────────────────────────────────────────────────────────────
preflight() {
  set -e
  command -v "$JULIA" >/dev/null || { echo "julia not on PATH"; exit 1; }
  command -v python3  >/dev/null || { echo "python3 not on PATH (needed only for check_manifest.py)"; exit 1; }
  [ -f "$ROOT/data/data_allstores.csv" ]      || { echo "missing data/data_allstores.csv"; exit 1; }
  [ -f "$ROOT/work/dff/dff_processed.csv" ]   || { echo "missing work/dff/dff_processed.csv — run scripts/1_prep_dff/process_dff.jl"; exit 1; }
  "$JULIA" --project=. -e 'using CSV, DataFrames, RCall, Distributions; ENV["R_HOME"]="/usr/lib/R";
                           R"library(fixest); library(MASS); library(broom)";
                           println("julia + R ok")'
  # Archive any existing simulation results so main.jl starts a FRESH file and then resumes
  # that same file after a crash. Archived names contain "archived", which both main.jl and
  # the report generator skip when they look for the current results.
  shopt -s nullglob
  for f in "$ROOT"/work/sim_res_file_*.csv; do
    case "$f" in *archived*) continue ;; esac
    mv "$f" "${f%.csv}_archived_prerun.csv"
    echo "archived $(basename "$f")"
  done
  shopt -u nullglob
  set +e
}

log "run_all.sh — root $ROOT"
log "master log $MASTER ; stage logs in $LOGDIR ; markers in $STATEDIR"

run_stage preflight 1 preflight

# ── cheap stages first: they exercise the pipeline end to end within the hour, so a broken
#    stage surfaces now rather than after a day of simulation ────────────────────────────
run_stage dff_ii_correction     2 "$JULIA" --project=. scripts/estimate/dff_ii_correction.jl
run_stage dff_application       3 "$JULIA" --project=. scripts/estimate/dff_application.jl
# Specification A under alternative clusterings (the reported standard error and p-value).
run_stage dff_twoway_cluster    2 "$JULIA" --project=. scripts/diagnostics/dff_twoway_cluster.jl
run_stage dff_gandhi_multistart 3 "$JULIA" --project=. scripts/estimate/dff_gandhi_multistart.jl
# Functional form of price (held-out NB2 fit on the shared seeded holdout), then the count-family
# evidence on the chosen form: the model-free variance test and the parametric bootstrap.
run_stage dff_price_form        2 "$JULIA" --project=. scripts/estimate/dff_price_form.jl
run_stage dff_price_form_splits 2 env GLMD_PF_SPLITS=5 "$JULIA" --project=. scripts/estimate/dff_price_form.jl
run_stage dff_variance_replicates 2 "$JULIA" --project=. scripts/diagnostics/dff_variance_replicates.jl
# Sales spikes and the variance-mean slope; the NB2/NB1 benchmarks on two-week runs; the
# newspaper-ad table (output/dff_circulars_table.tex).
run_stage dff_variance_spikes   2 "$JULIA" --project=. scripts/diagnostics/dff_variance_spikes.jl
run_stage dff_nb1_benchmark     2 env LMIN=2 LMAX=2 NOHOL=1 KEYX=1 "$JULIA" --project=. scripts/diagnostics/dff_nb1_scale_check.jl
run_stage dff_circulars         2 "$JULIA" --project=. scripts/diagnostics/dff_circulars.jl
run_stage dff_family          2 env GLMD_DIAG_PARTS=BC GLMD_BOOT_REPS=0 "$JULIA" --project=. scripts/estimate/dff_family_diagnostics.jl
run_stage dff_family_nb2boot  2 env GLMD_DIAG_PARTS=B GLMD_BOOT_REPS=20 GLMD_BOOT_DGPS=NB2 GLMD_BOOT_SKIP_DM=1 "$JULIA" --project=. scripts/estimate/dff_family_diagnostics.jl
run_stage dff_family_elast    2 env GLMD_DIAG_PARTS=D GLMD_BOOT_REPS=0 "$JULIA" --project=. scripts/estimate/dff_family_diagnostics.jl

# ── the long pole: resumes from its own CSV, so retry generously ────────────────────────
run_stage main_simulation      40 "$JULIA" --project=. --heap-size-hint=6G scripts/main.jl

# ── remaining long auxiliaries ──────────────────────────────────────────────────────────
run_stage correction_diagnostic 3 "$JULIA" --project=. scripts/estimate/gen_correction_diagnostic_data.jl
# Delta-method SEs of the indirect-inference estimate against the spread across trials.
run_stage ii_se_check           2 env GLMD_SE_TRIALS=50 "$JULIA" --project=. scripts/diagnostics/ii_se_check.jl
run_stage gandhi_joint_sets     3 "$JULIA" -t auto --project=. scripts/estimate/gandhi_joint_sets.jl
run_stage dff_bootstrap_se      3 "$JULIA" --project=. scripts/estimate/dff_bootstrap_se.jl
run_stage varxi_appendix        3 "$JULIA" --project=. scripts/estimate/varxi_appendix.jl
# The true elasticity of the simulation DGP.
run_stage dgp_elasticity        2 "$JULIA" --project=. scripts/diagnostics/dgp_elasticity.jl
# Appendix A: Lieber and Wiemann (2025) minimizing sets in their logit design
run_stage lw_point_id           2 "$JULIA" --project=. scripts/diagnostics/ez_mpec/lw_point_id.jl 50 500,750,1000,2000,3000,4000,5000,7500,10000,15000,20000,50000
# Section 5: the weighted MDLE test, and whether CLEER has a minimizer with zeros kept (needs Grumps)
run_stage mdle_reweighting      2 "$JULIA" --project=. scripts/diagnostics/cleer/mdle_reweighting.jl
if [ -f "$ROOT/grumps/Project.toml" ]; then
  run_stage cleer_identification_lp 2 "$JULIA" --project=. scripts/diagnostics/cleer/cleer_identification_lp.jl
else
  log "SKIP  cleer_identification_lp (./grumps not present; main_simulation also omits CLEER)"
fi

# The Hortaçsu et al. comparison needs the authors' replication code at ./hortacsu, which is
# not redistributed (see README). Skipped with a note when it is absent, so the rest of the
# pipeline still runs; run_hortacsu_stage.sh restarts the sampler when its memory grows.
if [ -f "$ROOT/hortacsu/programs/bayes_BLP_DP.jl" ]; then
  run_stage hortacsu_chains     2 bash scripts/estimate/run_hortacsu_stage.sh
  run_stage hortacsu_glm        2 "$JULIA" --project=. scripts/estimate/glm_on_hortacsu_datasets.jl
  run_stage hortacsu_elast_mae  2 "$JULIA" --project=. scripts/estimate/hortacsu_elast_mae.jl
  run_stage report_hortacsu     2 "$JULIA" --project=. scripts/report/gen_hortacsu_table.jl
else
  log "SKIP  hortacsu_chains, hortacsu_glm, hortacsu_elast_mae, report_hortacsu (./hortacsu not present)"
fi

# ── reports ───────────────────────────────────────────────────────────────────────────
run_stage report_sim            2 "$JULIA" --project=. scripts/report/gen_all_outputs.jl
run_stage report_diagnostic     2 "$JULIA" --project=. scripts/report/gen_diagnostic_figure.jl
run_stage report_dff            2 "$JULIA" --project=. scripts/report/gen_dff_tables.jl
run_stage report_gandhi_fig     2 "$JULIA" --project=. scripts/report/gen_gandhi_joint_figure.jl
run_stage report_lw             1 python3 scripts/diagnostics/ez_mpec/make_lw_set_table.py
run_stage manifest_check        1 python3 scripts/check_manifest.py

log "ALL STAGES COMPLETE"
