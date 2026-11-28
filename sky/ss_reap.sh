#!/bin/bash
# Reaper of one single-stream CPU pod (sky/ss_launch.sh starts it). Every PERIOD seconds (default 600) it mirrors the
# pod's results into this repo (rsync of each out dir's parent; adds and updates, never deletes) and the pod's
# pod_logs/ into runs_ss/pods/<pod>/pod_logs/. When the pod has written ALL_DONE: a final pull, then every run of
# runs.txt must have its summary.json here or a FAILED line in the pod's queue.log; if so the pod is torn down
# (REAPED), else it is left up with its autostop widened to 24 h (HELD) for a manual look. Lines in reap.log to watch:
# REAPED, HELD, ALERT, reaper exiting.
set -u
cd "$(dirname "$0")/.."
export PATH="$HOME/bin:$PATH"
POD=${1:?pod name}; PERIOD=${PERIOD:-600}
REC=runs_ss/pods/$POD
say() { echo "[$(date '+%F %T')] $*" >> "$REC/reap.log"; }
exec 9> "$REC/reaper.lock"; flock -n 9 || { echo "a reaper already runs on $POD"; exit 1; }
dirs=$(awk 'NF{print $1}' "$REC/runs.txt" | xargs -n1 dirname | sort -u)
pull() { local ok=0
  for d in $dirs; do mkdir -p "$d"
    rsync -az --timeout=120 "$POD:sky_workdir/$d/" "$d/" 2>> "$REC/rsync.err" || ok=1; done
  mkdir -p "$REC/pod_logs"
  rsync -az --timeout=120 "$POD:sky_workdir/pod_logs/" "$REC/pod_logs/" 2>> "$REC/rsync.err" || ok=1
  return $ok; }
say "reaper start, period $PERIOD s, dirs: $(echo $dirs)"
fails=0
while :; do
  if pull; then fails=0; else fails=$((fails + 1)); say "pull failed ($fails in a row)"; fi
  if [ $fails -ge 3 ]; then
    if ! sky status "$POD" 2>/dev/null | grep -q "UP"; then say "ALERT: pod not UP and unreachable; reaper exiting"; exit 1; fi
  fi
  if [ -e "$REC/pod_logs/NO_START" ]; then
    say "ALERT: pod job did not start: $(cat "$REC/pod_logs/NO_START")"
    sky down -y "$POD" >> "$REC/reap.log" 2>&1 && say "REAPED $POD (nothing ran)"; say "reaper exiting"; exit 1
  fi
  if [ -e "$REC/pod_logs/ALL_DONE" ]; then
    sleep 30; pull || { say "final pull failed; retrying"; sleep "$PERIOD"; continue; }
    missing=0
    while read -r out rest; do [ -z "$out" ] && continue
      [ -e "$out/summary.json" ] || grep -q "FAILED $out " "$REC/pod_logs/queue.log" || { say "missing: $out"; missing=$((missing + 1)); }
    done < "$REC/runs.txt"
    nf=$(grep -c FAILED "$REC/pod_logs/queue.log")
    if [ $missing = 0 ]; then
      say "verified: $(cat "$REC/pod_logs/ALL_DONE"); $nf FAILED (their stdout pulled)"
      if sky down -y "$POD" >> "$REC/reap.log" 2>&1; then say "REAPED $POD"; else say "ALERT: sky down failed"; fi
    else
      sky autostop "$POD" -i 1440 --down -y >> "$REC/reap.log" 2>&1
      say "HELD $POD: $missing runs neither pulled nor FAILED; autostop widened to 24 h"
    fi
    say "reaper exiting"; exit 0
  fi
  sleep "$PERIOD"
done
