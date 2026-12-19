#!/bin/sh
# Run beside a detached F worker from replay/. This process has no key.
set -eu
umask 077
root=$1
bank=$2
run=$3
tables=$4
pid=$(cat "$run/pid")
case "$pid" in *[!0-9]*|'') exit 2;; esac
while kill -0 "$pid" 2>/dev/null; do sleep 15; done
python3 -m eduplan_v3.clinic.flash "$bank" "$run" --mode verify --workers 8
python3 scope_results.py "$root" "$tables" --flash "$run" --bank "$bank"
echo "verified and exported"
