"""Where the data comes from: read from a local sources.json, which isn't part of the repo."""
import json
import os
import sys


def sources():
    if not os.path.exists("sources.json"):
        raise SystemExit("sources.json not found: the data sources aren't included in this repo")
    return json.load(open("sources.json"))


if __name__ == "__main__":  # used by shell scripts: python -m fpl.sources <key>
    print(sources()[sys.argv[1]])
