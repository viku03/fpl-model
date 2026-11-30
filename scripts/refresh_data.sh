#!/bin/sh
# Re-download live game data (prices, injuries/news, fixtures, per-match history) into data/
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/es

# retry, and only replace the old file once the new one is complete
fetch() {
  if curl -sS --fail --retry 4 --retry-all-errors --max-time 60 -A "Mozilla/5.0" -o "$2.part" "$1"; then
    mv "$2.part" "$2"
  else
    rm -f "$2.part"
    return 1
  fi
}

# called back by xargs below, once per player
if [ "$1" = "--player" ]; then
  fetch "$API/element-summary/$2/" "data/es/$2.json" || echo "$2"
  exit 0
fi

API=$(.venv/bin/python -m fpl.sources game_api) || exit 1
export API
fetch "$API/bootstrap-static/" data/boot.json || exit 1
fetch "$API/fixtures/" data/fix.json || exit 1
IDS=$(.venv/bin/python -c "import json;print('\n'.join(str(e['id']) for e in json.load(open('data/boot.json'))['elements']))") || exit 1
FAILED=$(echo "$IDS" | xargs -P 8 -I{} sh scripts/refresh_data.sh --player {} | wc -l | tr -d ' ')
if [ "$FAILED" -gt 0 ]; then echo "Warning: $FAILED player histories failed, kept the previous copies" >&2; fi
[ "$FAILED" -le 30 ] || { echo "Too many player histories failed" >&2; exit 1; }
