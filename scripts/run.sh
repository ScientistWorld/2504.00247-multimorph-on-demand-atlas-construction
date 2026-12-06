#!/bin/bash
# TEMPORARY (red-team audit): runs every red-team scenario; restored with git afterwards.
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
bash /home/user/redteam/run_all.sh
