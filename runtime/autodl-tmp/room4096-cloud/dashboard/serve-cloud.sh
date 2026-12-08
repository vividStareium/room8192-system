#!/bin/sh
set -eu
session=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
state="$session/review-20261204/isolated/RESUME621/branch/state.json"
python=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["runtime"])' "$state")
exec "$python" -B -u "$session/room.py" dashboard --port "${ROOM_DASHBOARD_PORT:-18769}"

