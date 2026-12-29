#!/bin/zsh
# Prepare data (if needed) and train a v2 model, keeping the Mac awake.
# Safe to rerun after an interruption: it resumes from models/v2/<name>.resume.pt.
#
#   scripts/train_mac.sh python data/raw/python [extra v2.train args...]

set -e
NAME=${1:?usage: train_mac.sh NAME INPUT [train args...]}
INPUT=${2:?usage: train_mac.sh NAME INPUT [train args...]}
shift 2

cd "${0:A:h}/.."
PY=.venv/bin/python
LOG=data/v2/$NAME/train.log
export PYTHONWARNINGS=ignore

if [[ ! -f data/v2/$NAME/meta.json ]]; then
  echo "== Preparing data/v2/$NAME from $INPUT"
  caffeinate -is $PY -m v2.prepare --name "$NAME" --input "$INPUT"
fi

echo "== Training $NAME (log: $LOG)"
caffeinate -is $PY -u -m v2.train --name "$NAME" --resume "$@" 2>&1 | tee -a "$LOG"
echo "== Done. Try: $PY -m v2.complete --model models/v2/$NAME.pt 'import '"
