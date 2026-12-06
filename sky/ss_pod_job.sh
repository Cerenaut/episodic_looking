#!/bin/bash
# Pod side of sky/ss_pod.yaml: run every line of pod_runs.txt ("<out dir> [<module>] <args>"; the module, e.g.
# single_stream.run_tasks or single_stream.stm_frozen, defaults to single_stream.run_cifar), NPROC at a time, each
# under timeout UNIT_TIMEOUT. One line per run in pod_logs/queue.log (done / FAILED rc); pod_logs/ALL_DONE at the end
# (the reaper's signal). A run whose <out>/summary.json exists is skipped, so the job can be resubmitted.
set -u
cd "$(dirname "$0")/.."
export PY=.venv/bin/python LOG=pod_logs
mkdir -p $LOG
[ -n "${UNIT_TIMEOUT:-}" ] || { echo "UNIT_TIMEOUT unset" | tee $LOG/ALL_DONE; exit 2; }
one() { out=$1; shift; [ -e $out/summary.json ] && return; mkdir -p "$(dirname $out)"
  mod=single_stream.run_cifar; case "$1" in single_stream.*) mod=$1; shift; [ "$mod" = single_stream.stm_frozen ] && mkdir -p $out;; esac
  timeout "$UNIT_TIMEOUT" nice $PY -m $mod "$@" --out $out > $out.stdout 2>&1; rc=$?
  if [ $rc = 0 ]; then echo "$(date -u '+%F %T') done $out $(grep -o 'Overall": [0-9.]*' $out/summary.json | head -1)" >> $LOG/queue.log
  else echo "$(date -u '+%F %T') FAILED $out rc $rc" >> $LOG/queue.log; fi; }
export -f one
for f in $(grep -oE -- '--(preproc|snapshot-path) [^ ]*' pod_runs.txt | cut -d' ' -f2 | sort -u); do   # pre-flight: inputs present
  [ -e "$f" ] || { echo "$(date -u '+%F %T') missing input $f: nothing run" | tee -a $LOG/queue.log > $LOG/NO_START; exit 2; }; done
$PY -c "import single_stream.run_cifar, single_stream.run_tasks, single_stream.stm_frozen, single_stream.stm, single_stream.heads" 2> $LOG/import.err || {
  echo "$(date -u '+%F %T') imports fail: $(tail -1 $LOG/import.err)" | tee -a $LOG/queue.log > $LOG/NO_START; exit 2; }
if [ -e pod_prep.sh ]; then   # optional preparation (e.g. MNIST feature cache), once before the runs
  echo "$(date -u '+%F %T') prep start" >> $LOG/queue.log
  bash pod_prep.sh > $LOG/prep.log 2>&1 || { echo "$(date -u '+%F %T') prep failed: $(tail -1 $LOG/prep.log)" | tee -a $LOG/queue.log > $LOG/NO_START; exit 2; }
  echo "$(date -u '+%F %T') prep done" >> $LOG/queue.log
fi
echo "$(date -u '+%F %T') start $(wc -l < pod_runs.txt) runs, NPROC $NPROC, commit $(cat COMMIT)" >> $LOG/queue.log
sed "s/ *$//" pod_runs.txt | grep -v '^$' | xargs -P "$NPROC" -L 1 bash -c 'one "$@"' _
echo "$(date -u '+%F %T') done $(grep -c ' done ' $LOG/queue.log) failed $(grep -c FAILED $LOG/queue.log)" | tee $LOG/ALL_DONE
