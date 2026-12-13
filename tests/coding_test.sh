#!/usr/bin/env bash
# Coding test: a coding agent (Claude Code or pi) driving the local server, graded by hidden pytest tests.
#   coding_test.sh <workdir> [claude|pi]
# CLAUDE_CMD: the command that runs Claude Code against the local server (default: claude, with
# ANTHROPIC_BASE_URL pointing at the server). The grading tests in tests/codetest/hidden/ are copied into <workdir>.
set -u
D=$1; mkdir -p "$D/hidden"; cp "$(dirname "$(readlink -f "$0")")/codetest/hidden/test_hidden.py" "$D/hidden/"; AGENT=${2:-claude}; P=$D/project
rm -rf "$P"; mkdir -p "$P"; cd "$P" || exit 1
TASK='Create inventory.py in the current directory with a class Inventory that tracks item quantities:
- add(name, qty): qty must be a positive int, otherwise raise ValueError; adds to the count.
- remove(name, qty): raise ValueError if qty is not a positive int, the item is unknown, or there is not enough stock; when an item reaches 0 it is removed entirely.
- count(name) -> int: 0 for unknown items.
- total_items() -> int: the sum of all quantities.
- most_stocked(n) -> list of (name, qty) tuples, highest qty first, ties broken alphabetically by name, at most n entries (n=0 gives []).
Then write test_inventory.py with pytest tests covering every method and every error case, run `python3 -m pytest -q`, and fix any failures until all tests pass. Finish by printing the final pytest summary.'
T0=$(date +%s)
if [ "$AGENT" = pi ]; then
  timeout 3600 pi -p --no-session "$TASK" > "$D/pi_out.txt" 2> "$D/pi_err.txt"; RC=$?
  echo "pi exit $RC after $(( $(date +%s) - T0 )) s"; echo "final output:"; tail -c 900 "$D/pi_out.txt"; tail -n 5 "$D/pi_err.txt"
else
timeout 3600 ${CLAUDE_CMD:-claude} -p "$TASK" --dangerously-skip-permissions --output-format json > "$D/claude_out.json" 2> "$D/claude_err.txt"
RC=$?
T1=$(date +%s)
echo "claude exit $RC after $((T1-T0)) s"
python3 - "$D/claude_out.json" <<'EOF'
import json, sys
try:
    j = json.load(open(sys.argv[1]))
except Exception as e:
    print("no JSON result:", e); sys.exit()
print("turns", j.get("num_turns"), "| is_error", j.get("is_error"), "| duration_s", round(j.get("duration_ms", 0) / 1000))
print("final message:", (j.get("result") or "")[-600:])
EOF
fi
echo "--- files written:"; ls -la "$P"
echo "--- model's own tests:"; (cd "$P" && timeout 120 python3 -m pytest -q 2>&1 | tail -3)
echo "--- hidden grading tests:"; cp "$D/hidden/test_hidden.py" "$P/_grade_hidden.py"
(cd "$P" && timeout 120 python3 -m pytest -q _grade_hidden.py 2>&1 | tail -6); rm -f "$P/_grade_hidden.py"
echo CODING_TEST_DONE
