#!/bin/sh
# Wait until shortly before the next FPL deadline, then do the full run, when team news and the crowd's late
# transfers are in. Keeps the Mac awake while waiting and pops up a notification when the plan is ready.
#   scripts/run_before_deadline.sh          # 90 minutes before the deadline
#   scripts/run_before_deadline.sh 60       # 60 minutes before
# Start it any time before (e.g. Friday night) and leave the terminal open; the lid must stay open.
cd "$(dirname "$0")/.." || exit 1
MIN=${1:-90}
WAIT=$(.venv/bin/python -m fpl.deadline "$MIN") || exit 1
echo "Next deadline: $(.venv/bin/python -m fpl.deadline show). Running in $((WAIT / 60)) min ($MIN min before)."
[ "$WAIT" -gt 0 ] && caffeinate -i sleep "$WAIT"
START=$(mktemp)
caffeinate -i ./run.sh > "reports/late-run.log" 2>&1
STATUS=$?
# only a plan written by this run counts, never an older one
PLAN=$(find reports -name 'plan-GW*.md' -newer "$START" | head -1)
rm -f "$START"
[ $STATUS -eq 0 ] && [ -z "$PLAN" ] && STATUS=1
if [ $STATUS -eq 0 ]; then MSG="Plan ready: $PLAN"; else MSG="Run failed, see reports/late-run.log"; fi
echo "$MSG"
osascript -e "display notification \"$MSG\" with title \"FPL\" sound name \"Glass\"" 2>/dev/null
exit $STATUS
