#!/bin/bash
# Launch one CPU pod of single-stream CIFAR runs from Rodney (sky/ss_pod.yaml -> sky/ss_pod_job.sh) and start its
# reaper (sky/ss_reap.sh). The pod's workdir is a git archive of HEAD (clean tree required) plus the preprocessor
# checkpoint and the run list; results land on the pod at the same relative paths and are mirrored back into this
# repo while it runs.
#
# Usage: UNIT_TIMEOUT=<timeout(1) duration> bash sky/ss_launch.sh <pod name> <runs file>
#   runs file  one run per line: "<out dir> <run_cifar args>", out dir relative to the repo (runs_ss/...). Refused if
#              any out dir already exists here (results are never merged or overwritten).
# Environment: PREP (optional script run once on the pod before the runs), UNIT_TIMEOUT (required: per-run cap on the pod), NPROC (runs at once, default 30), INSTANCE (RunPod
# instance types to try in order, space-separated, until one has capacity; default "cpu5c-32-64 cpu3c-32-64"), IDLE (autostop
# minutes, a money backstop with --down; default 240: the reaper pulls and downs a finished pod within ~10 min).
# Records: runs_ss/pods/<pod>/ (runs.txt, COMMIT, launch.log; the reaper adds reap.log and the pulled pod_logs/).
set -u
cd "$(dirname "$0")/.."
export PATH="$HOME/bin:$PATH"
POD=${1:?pod name}; RUNS=${2:?runs file}
NPROC=${NPROC:-30}; INSTANCE=${INSTANCE:-cpu5c-32-64 cpu3c-32-64}; IDLE=${IDLE:-240}; UNIT_TIMEOUT=${UNIT_TIMEOUT:-}
REC=runs_ss/pods/$POD; STAGE=$HOME/dev/claude/staging/ss_pods/$POD
[[ "$POD" =~ ^[a-z][a-z0-9-]*$ ]] || { echo "pod name: lowercase letters, digits, '-'"; exit 2; }
[[ "$UNIT_TIMEOUT" =~ ^[1-9][0-9]*[smhd]?$ ]] || { echo "set UNIT_TIMEOUT, e.g. 20h"; exit 2; }
[ -e "$REC" ] && { echo "$REC exists: pod names are not reused"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=normal)" ] || { echo "uncommitted changes: commit first"; exit 2; }
bad=0
while read -r out rest; do [ -z "$out" ] && continue
  case "$out" in runs_ss/*) ;; *) echo "out dir not under runs_ss/: $out"; bad=1 ;; esac
  [ -e "$out" ] && { echo "exists here: $out"; bad=1; }
done < "$RUNS"
[ $bad = 0 ] || exit 2
dups=$(awk 'NF{print $1}' "$RUNS" | sort | uniq -d); [ -z "$dups" ] || { echo "duplicate out dirs: $dups"; exit 2; }
COMMIT=$(git rev-parse --short HEAD)
mkdir -p "$REC" "$(dirname "$STAGE")"
[ -e "$STAGE" ] && { echo "$STAGE exists"; exit 2; }
mkdir "$STAGE"
git archive HEAD | tar -x -C "$STAGE"
touch "$STAGE/.skyignore"   # SkyPilot syncs by .skyignore if present, else .gitignore (which ignores runs_*/)
# input files the runs name (--preproc, --snapshot-path), at the same relative paths (default: the CIFAR preprocessor)
for f in runs_ss/preproc/tinyimagenet_conv_c32_s0/preproc.pt $(grep -oE -- '--(preproc|snapshot-path) [^ ]*' "$RUNS" | cut -d' ' -f2 | sort -u); do
  [ -e "$f" ] || { echo "input missing here: $f"; exit 2; }
  mkdir -p "$STAGE/$(dirname "$f")"; cp "$f" "$STAGE/$f"
done
# optional preparation script run once on the pod before the runs (PREP=<script>; becomes pod_prep.sh)
[ -n "${PREP:-}" ] && cp "$PREP" "$STAGE/pod_prep.sh"
cp "$RUNS" "$STAGE/pod_runs.txt"; cp "$RUNS" "$REC/runs.txt"
echo "$COMMIT" > "$STAGE/COMMIT"; echo "$COMMIT" > "$REC/COMMIT"
SHA=$(cd ~/dev/claude/cifar-100-python && sha256sum train test meta | sha256sum | cut -c1-64)
say() { echo "[$(date '+%F %T')] $*" | tee -a "$REC/launch.log"; }
say "launch $POD: $(grep -c . "$RUNS") runs, $INSTANCE, NPROC $NPROC, UNIT_TIMEOUT $UNIT_TIMEOUT, commit $COMMIT"
rc=1
for inst in $INSTANCE; do
  say "trying $inst"
  sky launch -y -d -c "$POD" sky/ss_pod.yaml --instance-type "$inst" --workdir "$STAGE" --env NPROC="$NPROC" \
    --env UNIT_TIMEOUT="$UNIT_TIMEOUT" --env CIFAR_SHA256="$SHA" >> "$REC/launch.log" 2>&1
  rc=$?; [ $rc = 0 ] && { say "launched on $inst"; break; }
  grep -q "balance is too low" "$REC/launch.log" && { say "ALERT: RunPod balance too low to rent a pod"; break; }
  grep -q ResourcesUnavailableError "$REC/launch.log" || break   # retry only for lack of capacity
done
say "sky launch exit $rc"
sky autostop "$POD" -i "$IDLE" --down -y >> "$REC/launch.log" 2>&1 && say "autostop $IDLE min --down set" \
  || say "ALERT: autostop not set"
[ $rc = 0 ] || { say "LAUNCH_FAILED: no reaper started; check sky status for a half-made pod"; exit 1; }
setsid nohup bash sky/ss_reap.sh "$POD" > /dev/null 2>&1 < /dev/null &
say "reaper started (pid $!)"
