#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIKI_DIR="$REPO_ROOT/docs/wiki"
WIKI_REMOTE="${AURELIUS_WIKI_REMOTE:-https://github.com/Aurelien033/Aurelius.wiki.git}"

if [ ! -d "$WIKI_DIR" ]; then
  echo "Missing wiki directory: $WIKI_DIR" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if ! git clone "$WIKI_REMOTE" "$TMP_DIR/wiki" >/dev/null 2>&1; then
  echo "Failed to clone $WIKI_REMOTE. Initialize the Wiki once via GitHub Web UI ('Create the first page')." >&2
  exit 1
fi

cp "$WIKI_DIR"/*.md "$TMP_DIR/wiki/"
cd "$TMP_DIR/wiki"
git add -A
if git diff --cached --quiet; then
  echo "GitHub Wiki is already up to date."
  exit 0
fi

git commit -m "docs(wiki): sync Aurelius Wiki from main ($(date -u +%Y-%m-%d))"
git push origin master
git rev-parse --short HEAD
