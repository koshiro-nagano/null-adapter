#!/usr/bin/env bash
# Few-label candidates to 10 seeds (paired with rgb):
#  ZJU 20 labels: null_orth_g (+1.03, 3 seeds)   RGBP-Glass 100 labels: null_orth2_g (+1.31, 5 seeds)
# Seeds interleaved so partial results are usable. Finished runs (result.json) are skipped.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}
run() {  # methods ds n_label seed iters out
  mkdir -p "$6"
  for m in $1; do
    d="$6/${m}_n$3_s$4"
    [ -f "$d/result.json" ] && continue
    echo "[$(date '+%F %T')] $2 $m n=$3 seed=$4"
    $PY -m polar.src.train --ds "$2" --method "$m" --n_label "$3" --seed "$4" ${5:+--iters $5} --out "$6" \
      > /dev/null 2>"$6/${m}_n$3_s$4.err" || echo "  FAILED (see $6/${m}_n$3_s$4.err)"
  done
}
for s in 3 4; do run "null_orth_g" zju 20 $s "" polar/results/zju; done
for s in 5 6 7 8 9; do
  run "rgb null_orth_g" zju 20 $s "" polar/results/zju
  run "rgb null_orth2_g" pgsnet 100 $s 8020 polar/results/pgsnet
done
echo "[$(date '+%F %T')] fewshot10 queue done"
