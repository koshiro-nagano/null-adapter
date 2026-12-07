#!/usr/bin/env bash
# Follow-up of the null_orth2_g checks; every run also evaluates an EMA (0.999) of the trainable parameters.
#  (1) RGBP-Glass 10: seeds 3, 4 of rgb and null_orth2_g (is the +2.0 over RGB real?)
#  (2) control fuse_p2_g (= null_orth2_g's projector on raw p): RGBP-Glass 10, ZJU 20, RGBP-Glass 100, seeds 0-2
#  (3) re-runs of RGBP-Glass 10 seeds 0-2 (rgb, null_orth2_g) into polar/results_rerun: same seed twice gives the
#      run-to-run (non-determinism) noise, and gives the EMA score for seeds 0-2
# Finished runs (result.json) are skipped, so the script can be restarted.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}
run() {  # methods ds n_label seed iters out
  mkdir -p "$6"
  for m in $1; do
    d="$6/${m}_n$3_s$4"
    [ -f "$d/result.json" ] && continue
    echo "[$(date '+%F %T')] $2 $m n=$3 seed=$4 -> $6"
    $PY -m polar.src.train --ds "$2" --method "$m" --n_label "$3" --seed "$4" ${5:+--iters $5} --out "$6" \
      > /dev/null 2>"$6/${m}_n$3_s$4.err" || echo "  FAILED (see $6/${m}_n$3_s$4.err)"
  done
}
for s in 3 4; do run "rgb null_orth2_g" pgsnet 10 $s 8020 polar/results/pgsnet; done            # (1)
for s in 0 1 2; do run "fuse_p2_g" pgsnet 10 $s 8020 polar/results/pgsnet; done                 # (2)
for s in 0 1 2; do run "fuse_p2_g" zju 20 $s "" polar/results/zju; done
for s in 0 1 2; do run "fuse_p2_g" pgsnet 100 $s 8020 polar/results/pgsnet; done
for s in 0 1 2; do run "rgb null_orth2_g" pgsnet 10 $s 8020 polar/results_rerun/pgsnet; done    # (3)
echo "[$(date '+%F %T')] ema queue done"
