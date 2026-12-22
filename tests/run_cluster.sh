#!/bin/bash
# The tests of test_cluster.py side by side: each has its own gateway and stand-in for Slurm, and mostly waits.
cd "$(dirname "$0")/.." || exit
out=$(mktemp -d)
python=${PYTHON:-.venv/bin/python}
"$python" -m pytest -q --collect-only tests/test_cluster.py | grep :: > "$out/tests"
xargs -P 7 -I{} sh -c '"$0" -m pytest -q -p no:cacheprovider "$1" > "$2/$(echo "$1" | tr -c "a-z_\n" -)" 2>&1' "$python" {} "$out" < "$out/tests"
for file in "$out"/tests-*; do echo "$(tail -1 "$file")  $(basename "$file")"; done
echo "details: $out"
