#!/usr/bin/env bash
# Drives the README demo for asciinema recording:
#   asciinema rec demo.cast --command "bash record.sh" --overwrite
# Beats: pause-on-approval -> hard kill -> trace (proof the log survived)
# -> resume+approve from a new process.
cd "$(dirname "$0")" || exit 1
export PATH="$PWD/../../.venv/bin:$PATH"

rm -f readme_demo.db .demo_run_id
clear

echo '$ python start_run.py'
sleep 0.5
python start_run.py
sleep 0.8

echo
echo '$ kestrion trace "$(cat .demo_run_id)" --store readme_demo.db'
sleep 0.5
kestrion trace "$(cat .demo_run_id)" --store readme_demo.db
sleep 0.8

echo
echo '$ python resume_and_approve.py'
sleep 0.5
python resume_and_approve.py
sleep 2.5
