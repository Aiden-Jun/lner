#!/bin/zsh
# Serves the training dashboard on the local network (port 8765). Keeps the Mac awake while open.
cd "${0:A:h}/.." && PYTHONWARNINGS=ignore caffeinate -is .venv/bin/python -u scripts/dashboard.py --name python --port 8765
