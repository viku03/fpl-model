#!/bin/sh
# Weekly run: fresh data -> model -> your squad -> rivals -> plan (reports/plan-GW<n>-<date>.md).
#   ./run.sh            pulls your squad using entry_id (config.json or FPL_ENTRY_ID)
#   ./run.sh --manual   uses squad.json as it is (e.g. after transfers FPL hasn't revealed yet)
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python

scripts/refresh_data.sh || { echo "Could not download FPL data"; exit 1; }
$PY -m fpl.snapshot --local || echo "Could not save the FPL snapshot"
$PY -m fpl.cups || echo "Could not update European/cup fixtures, using the last saved ones"
$PY -m fpl.odds || echo "Could not update bookmaker odds, using the last saved ones"
$PY -m fpl.model "$($PY -m fpl.settings horizon)" || exit 1

ENTRY=$($PY -m fpl.settings entry_id)
if [ "$1" != "--manual" ] && [ -n "$ENTRY" ]; then $PY -m fpl.state "$ENTRY" || exit 1; fi
$PY -m fpl.rivals || echo "Could not update rival squads, using the last saved ones"
$PY -m fpl.planner || { echo "The planner failed, so there is no new plan"; exit 1; }
$PY -m fpl.benchmark || true  # ours vs FPL's own expected points, once a week has both
