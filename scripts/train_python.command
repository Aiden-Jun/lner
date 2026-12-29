#!/bin/zsh
# Double-click (or `open` this) to prepare + train the Python v2 model in Terminal. Rerun to resume.
cd "${0:A:h}/.." && scripts/train_mac.sh python data/raw/python --epochs 1
