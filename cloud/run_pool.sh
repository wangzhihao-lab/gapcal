#!/usr/bin/env bash
# Run a job list in parallel with a wall-clock cap; record every job in cloud_status/jobs.tsv.
#
# Usage (from the project root, ~/gapcal on the cloud machine):
#   nohup bash cloud/run_pool.sh <job list> <parallel> <cap minutes> > logs/pool_<name>.out 2>&1 &
#
# Job list: one job per line, "<job id><TAB><shell command>" (cloud/make_jobs.py writes it); blank lines and
# lines starting with # are ignored; ids are unique and match [A-Za-z0-9._-]+.
# Every job runs as `bash -c <command>` from the current directory with OMP/OPENBLAS/MKL/VECLIB threads = 1 and
# PYTHONHASHSEED=0; stdout and stderr go to $POOL_OUT_DIR/<id>.out (default logs/pool).
# Status directory $POOL_STATUS_DIR (default cloud_status):
#   jobs.tsv       one row per job start and per job end: job_id attempt event time epoch exit secs run_id
#   running/<id>   present while the job runs
#   pool.pid, pool_start (epoch), pool_cap_sec, pool_parallel, current_jobs.txt (copy of the list), pool_end
#   CAP_REACHED    written when the cap passes: no job is started after that (running jobs finish)
#   not_started.txt  ids not started because of the cap
#   ALL_DONE       written at the end when every job of the list has finished (success or failure)
#   HAS_FAILURES   written at the end when some job's last attempt failed (lists id, exit code, log)
# Rerunning the same list: jobs with a successful attempt in jobs.tsv are skipped; a job started before (failed or
# interrupted) gets POOL_RESUME=--resume, which the command line of make_jobs.py passes to code/e11_dev.py.
# Markers of the previous run move to $POOL_STATUS_DIR/history/<stamp>/. The cap counts from this launch.
# The script never stops or releases the machine.
set -euo pipefail

STATUS_DIR="${POOL_STATUS_DIR:-cloud_status}"
OUT_DIR="${POOL_OUT_DIR:-logs/pool}"
TAB=$'\t'

record() {  # id attempt event exit secs
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$(date +%s)" \
    "$4" "$5" "$POOL_RUN_ID" >> "$STATUS_DIR/jobs.tsv"
}

worker() {  # one line of the job list
  local line="$1" id cmd now attempt resume="" t0 t1 rc=0
  id="${line%%"$TAB"*}"
  cmd="${line#*"$TAB"}"
  now=$(date +%s)
  if [ $((now - POOL_START)) -ge "$POOL_CAP_SEC" ]; then
    if [ ! -e "$STATUS_DIR/CAP_REACHED" ]; then
      printf 'cap of %s s reached at %s; no new job is started\n' "$POOL_CAP_SEC" "$(date '+%Y-%m-%dT%H:%M:%S%z')" \
        > "$STATUS_DIR/CAP_REACHED"
    fi
    printf '%s\n' "$id" >> "$STATUS_DIR/not_started.txt"
    return 0
  fi
  attempt=$(awk -F'\t' -v id="$id" '$1 == id && $3 == "start" {n++} END {print n + 0}' "$STATUS_DIR/jobs.tsv")
  if [ "$attempt" -gt 0 ]; then resume="--resume"; fi
  attempt=$((attempt + 1))
  : > "$STATUS_DIR/running/$id"
  record "$id" "$attempt" start - -
  t0=$(date +%s)
  POOL_RESUME="$resume" bash -c "$cmd" >> "$OUT_DIR/$id.out" 2>&1 < /dev/null || rc=$?
  t1=$(date +%s)
  record "$id" "$attempt" end "$rc" "$((t1 - t0))"
  rm -f "$STATUS_DIR/running/$id"
  echo "$(date '+%H:%M:%S') $id attempt $attempt exit $rc ($((t1 - t0)) s)"
}

if [ "${1:-}" = "__worker" ]; then
  worker "$2"
  exit 0
fi

usage() {
  echo "usage: bash cloud/run_pool.sh <job list> <parallel> <cap minutes>" >&2
  echo "  run from the project root; start with nohup; env POOL_STATUS_DIR (cloud_status), POOL_OUT_DIR (logs/pool)" >&2
  exit 2
}
[ $# -eq 3 ] || usage
JOBS="$1"
PARALLEL="$2"
CAP_MIN="$3"
[ -f "$JOBS" ] || { echo "job list $JOBS not found" >&2; exit 2; }
case "$PARALLEL" in ''|*[!0-9]*) echo "parallel must be a positive integer" >&2; exit 2 ;; esac
[ "$PARALLEL" -ge 1 ] || { echo "parallel must be >= 1" >&2; exit 2; }
CAP_SEC=$(awk -v m="$CAP_MIN" 'BEGIN { if (m + 0 > 0 && m ~ /^[0-9]*\.?[0-9]+$/) printf "%d", m * 60; else print "bad" }')
[ "$CAP_SEC" != "bad" ] && [ "$CAP_SEC" -ge 1 ] || { echo "cap minutes must be a positive number" >&2; exit 2; }

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
mkdir -p "$STATUS_DIR/running" "$OUT_DIR"

# the list: ids unique and well formed
LIST_TMP="$STATUS_DIR/.list.$$"
grep -v -e '^[[:space:]]*$' -e '^#' "$JOBS" > "$LIST_TMP" || true
bad=$(awk -F'\t' 'NF < 2 || $1 !~ /^[A-Za-z0-9._-]+$/ || $2 == "" {print NR}' "$LIST_TMP" | head -5 || true)
if [ -n "$bad" ]; then rm -f "$LIST_TMP"; echo "malformed job lines (no id<TAB>command): $bad" >&2; exit 2; fi
dup=$(cut -f1 "$LIST_TMP" | sort | uniq -d | head -5 || true)
if [ -n "$dup" ]; then rm -f "$LIST_TMP"; echo "duplicate job ids: $dup" >&2; exit 2; fi
N_JOBS=$(wc -l < "$LIST_TMP" | tr -d ' ')

# one pool at a time
if [ -f "$STATUS_DIR/pool.pid" ] && kill -0 "$(cat "$STATUS_DIR/pool.pid")" 2>/dev/null; then
  rm -f "$LIST_TMP"
  echo "a pool is already running (pid $(cat "$STATUS_DIR/pool.pid")); not starting another" >&2
  exit 3
fi
echo $$ > "$STATUS_DIR/pool.pid"

# markers of the previous run -> history
STAMP=$(date +%Y%m%d_%H%M%S)
for f in CAP_REACHED ALL_DONE HAS_FAILURES not_started.txt pool_end; do
  if [ -e "$STATUS_DIR/$f" ]; then
    mkdir -p "$STATUS_DIR/history/$STAMP"
    mv "$STATUS_DIR/$f" "$STATUS_DIR/history/$STAMP/"
  fi
done
rm -f "$STATUS_DIR/running/"*
if [ ! -f "$STATUS_DIR/jobs.tsv" ]; then
  printf 'job_id\tattempt\tevent\ttime\tepoch\texit\tsecs\trun_id\n' > "$STATUS_DIR/jobs.tsv"
fi
cp "$LIST_TMP" "$STATUS_DIR/current_jobs.txt"

# skip jobs that already succeeded
awk -F'\t' '$3 == "end" && $6 == "0" {print $1}' "$STATUS_DIR/jobs.tsv" | sort -u > "$STATUS_DIR/.ok.$$"
PENDING="$STATUS_DIR/.pending.$$"
awk -F'\t' 'FILENAME == ARGV[1] {ok[$1] = 1; next} !($1 in ok)' "$STATUS_DIR/.ok.$$" "$LIST_TMP" > "$PENDING"
N_PENDING=$(wc -l < "$PENDING" | tr -d ' ')
rm -f "$STATUS_DIR/.ok.$$" "$LIST_TMP"

export POOL_START POOL_CAP_SEC POOL_RUN_ID STATUS_DIR OUT_DIR
POOL_START=$(date +%s)
POOL_CAP_SEC="$CAP_SEC"
POOL_RUN_ID="$STAMP"
echo "$POOL_START" > "$STATUS_DIR/pool_start"
echo "$POOL_CAP_SEC" > "$STATUS_DIR/pool_cap_sec"
echo "$PARALLEL" > "$STATUS_DIR/pool_parallel"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0

echo "$(date '+%Y-%m-%dT%H:%M:%S%z') pool $STAMP: $N_JOBS jobs in $JOBS, $((N_JOBS - N_PENDING)) already succeeded" \
  "(skipped), $N_PENDING to run; parallel $PARALLEL; cap $CAP_MIN min ($CAP_SEC s); pid $$"
if [ "$N_PENDING" -gt 0 ]; then
  tr '\n' '\0' < "$PENDING" | xargs -0 -n 1 -P "$PARALLEL" bash "$SELF" __worker || true
fi
rm -f "$PENDING"

# summary of the whole list (this run and earlier runs)
SUMMARY=$(awk -F'\t' -v out="$OUT_DIR" '
  FILENAME == ARGV[1] { if (FNR > 1) { if ($3 == "end") { last[$1] = $6; if ($6 == "0") ok[$1] = 1 } else if ($3 == "start") last[$1] = "start" } next }
  { id = $1; n++
    if (id in ok) s++
    else if (id in last && last[id] != "start") { f++; fail = fail id "\texit " last[id] "\t" out "/" id ".out\n" }
    else u++ }
  END { printf "%d %d %d %d\n%s", n, s, f, u, fail }' "$STATUS_DIR/jobs.tsv" "$STATUS_DIR/current_jobs.txt")
read -r TOTAL OK FAILED UNFINISHED <<EOF
$(printf '%s\n' "$SUMMARY" | head -1)
EOF
FAIL_LINES=$(printf '%s\n' "$SUMMARY" | tail -n +2)
NOW_ISO=$(date '+%Y-%m-%dT%H:%M:%S%z')
if [ "$FAILED" -gt 0 ]; then
  { echo "$NOW_ISO: $FAILED of $TOTAL jobs failed on their last attempt (id, exit code, log):"
    printf '%s\n' "$FAIL_LINES"; } > "$STATUS_DIR/HAS_FAILURES"
fi
if [ "$UNFINISHED" -eq 0 ]; then
  echo "$NOW_ISO: all $TOTAL jobs finished: $OK succeeded, $FAILED failed" > "$STATUS_DIR/ALL_DONE"
fi
echo "$NOW_ISO total $TOTAL succeeded $OK failed $FAILED not finished $UNFINISHED" > "$STATUS_DIR/pool_end"
cat "$STATUS_DIR/pool_end"
[ -e "$STATUS_DIR/CAP_REACHED" ] && cat "$STATUS_DIR/CAP_REACHED"
rm -f "$STATUS_DIR/pool.pid"
exit 0
