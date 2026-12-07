#!/usr/bin/env bash
# Replication of null_orthf: ZJU all to 7 seeds, RGBP-Glass all to 10 seeds (rgb and null_orthf; seeds >= 5 / 3 also give EMA).
# Finished runs (result.json) are skipped.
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
M="rgb null_orthf"
for s in 3 4 5 6; do run "$M" zju all $s "" polar/results/zju; done
for s in 5 6 7 8 9; do run "$M" pgsnet all $s 8020 polar/results/pgsnet; done
echo "[$(date '+%F %T')] orthf queue done"
