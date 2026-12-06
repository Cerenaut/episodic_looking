#!/bin/bash
# Pod preparation for MNIST runs (PREP=sky/prep_mnist_features.sh): build the frozen-token feature cache once
# (full training set and test set; the four-task image transforms), so parallel run_tasks processes don't all
# featurize at start. Cache dir and preprocessor as the runs' --feature-cache / --preproc.
set -e
CACHE=${CACHE:-runs_ss/mnist_final/feature_cache}
.venv/bin/python - "$CACHE" <<'PY'
import os, sys
from single_stream import datasets, tasks
from single_stream.preprocessor import load_checkpoint
cache = sys.argv[1]
pre = load_checkpoint("runs_ss/preproc/omniglot_conv_c32_s0/preproc.pt")
pre.tag = "omniglot_conv_c32_s0"
train, test = datasets.load("mnist", os.path.expanduser("~/dev/claude/mnist"), 0, 0)
for name in ("id", "rot90", "hflip", "rot180"):
    for d in (train, test):
        tasks.featurized(name, d, pre, cache)
    print("cached", name, flush=True)
PY
