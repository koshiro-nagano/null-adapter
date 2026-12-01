#!/usr/bin/env bash
# 5 seeds for the main comparison (rgb / fuse_p2_g / null_orthf / null_orth2_g) at RGBP-Glass 100 and all labels.
# Only the missing seeds are run (finished runs with result.json are skipped).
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
M="rgb fuse_p2_g null_orthf null_orth2_g"
for s in 0 1 2 3 4; do run "$M" pgsnet 100 $s 8020 polar/results/pgsnet; done
for s in 0 1 2 3 4; do run "$M" pgsnet all $s 8020 polar/results/pgsnet; done
echo "[$(date '+%F %T')] 5seed queue done"
