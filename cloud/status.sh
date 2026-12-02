#!/usr/bin/env bash
# One-screen status of the job pool (run on the cloud machine from the project root, ~/gapcal).
#
# Usage: bash cloud/status.sh            (env POOL_STATUS_DIR, POOL_OUT_DIR as cloud/run_pool.sh)
# From the local machine: ssh -i "$K" "$T" 'cd gapcal && bash cloud/status.sh'
set -euo pipefail

STATUS_DIR="${POOL_STATUS_DIR:-cloud_status}"
OUT_DIR="${POOL_OUT_DIR:-logs/pool}"
if [ $# -ne 0 ]; then
  echo "usage: bash cloud/status.sh   (no arguments; run from the project root)" >&2
  exit 2
fi
if [ ! -f "$STATUS_DIR/jobs.tsv" ] || [ ! -f "$STATUS_DIR/current_jobs.txt" ]; then
  echo "no pool has run here yet ($STATUS_DIR/jobs.tsv or current_jobs.txt missing; cwd $(pwd))"
  exit 0
fi

ALIVE=0
if [ -f "$STATUS_DIR/pool.pid" ] && kill -0 "$(cat "$STATUS_DIR/pool.pid")" 2>/dev/null; then ALIVE=1; fi
NOW=$(date +%s)
START=$(cat "$STATUS_DIR/pool_start" 2>/dev/null || echo "$NOW")
CAP=$(cat "$STATUS_DIR/pool_cap_sec" 2>/dev/null || echo 0)

echo "=== pool $( [ "$ALIVE" -eq 1 ] && echo "running (pid $(cat "$STATUS_DIR/pool.pid"))" || echo "not running")" \
  "| $(date '+%Y-%m-%d %H:%M:%S %z') | elapsed $(( (NOW - START) / 60 )) min of cap $(( CAP / 60 )) min" \
  "| parallel $(cat "$STATUS_DIR/pool_parallel" 2>/dev/null || echo '?')"
awk -F'\t' -v alive="$ALIVE" '
  FILENAME == ARGV[1] { if (FNR > 1) { if ($3 == "end") { last[$1] = $6; t[$1] = $5; if ($6 == "0") ok[$1] = 1 }
                             else if ($3 == "start") last[$1] = "start" } next }
  { n++; id = $1
    if (id in ok) s++
    else if (!(id in last)) u++
    else if (last[id] == "start") { if (alive == 1) r++; else i++ }
    else f++ }
  END { printf "jobs %d | done %d | failed %d | running %d | interrupted %d | not started %d\n", n, s, f, r, i, u }
' "$STATUS_DIR/jobs.tsv" "$STATUS_DIR/current_jobs.txt"
for m in CAP_REACHED ALL_DONE HAS_FAILURES; do
  if [ -e "$STATUS_DIR/$m" ]; then echo "[$m] $(head -1 "$STATUS_DIR/$m")"; fi
done

# last 3 failed jobs of the current list (by end time) and the tail of their logs
FAILED=$(awk -F'\t' '
  FILENAME == ARGV[1] { if (FNR > 1 && $3 == "end") { last[$1] = $6; t[$1] = $5; if ($6 == "0") ok[$1] = 1 }
              else if (FNR > 1 && $3 == "start") last[$1] = "start"
              next }
  ($1 in last) && !($1 in ok) && last[$1] != "start" { print t[$1] "\t" $1 "\t" last[$1] }
' "$STATUS_DIR/jobs.tsv" "$STATUS_DIR/current_jobs.txt" | sort -n -r | head -3 || true)
if [ -n "$FAILED" ]; then
  printf '%s\n' "$FAILED" | while IFS="$(printf '\t')" read -r _ id rc; do
    echo "--- failed $id (exit $rc), tail of $OUT_DIR/$id.out"
    tail -n 4 "$OUT_DIR/$id.out" 2>/dev/null | cut -c1-200 || true
  done
fi

echo "--- uptime: $(uptime)"
if command -v free > /dev/null 2>&1; then
  free -g
else
  echo "--- free: not available (not Linux)"
fi
df -h . | tail -1 | awk '{print "--- disk: used " $3 " of " $2 " (" $5 ")"}'

# One more line when cloud/run_pool_mem.py has written mem.tsv: how many classes of the current list (id<TAB>class
# <TAB>command; a two-column list is class "default") have a measured peak, and the five largest peaks per class
# (GB, number of measurements in brackets).
if [ -f "$STATUS_DIR/mem.tsv" ]; then
  awk -F'\t' '
    FILENAME == ARGV[1] { if (FNR > 1 && $3 != "") { n[$2]++; if (!($2 in pk) || $3 + 0 > pk[$2]) pk[$2] = $3 + 0 } next }
    { c = (NF >= 3) ? $2 : "default"; if (!(c in cur)) { cur[c] = 1; ncur++; if (c in pk) meas++ } }
    END {
      k = 0; for (c in pk) { k++; cls[k] = c }
      for (i = 2; i <= k; i++) { x = cls[i]; j = i - 1; while (j >= 1 && pk[cls[j]] < pk[x]) { cls[j + 1] = cls[j]; j-- } cls[j + 1] = x }
      top = ""; for (i = 1; i <= k && i <= 5; i++) top = top sprintf("%s%s %.2f GB (%d)", (i > 1 ? ", " : ""), cls[i], pk[cls[i]] / 1024, n[cls[i]])
      printf "--- mem: classes measured %d of %d in the current list (%d in mem.tsv); largest peaks: %s\n", meas + 0, ncur + 0, k, (top == "" ? "none yet" : top)
    }
  ' "$STATUS_DIR/mem.tsv" <(grep -v '^#' "$STATUS_DIR/current_jobs.txt" | grep -v '^[[:space:]]*$' || true)
fi
