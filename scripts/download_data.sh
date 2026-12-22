#!/usr/bin/env bash
# The stored records of the paper -> data/runs (about 410 MB unpacked).
# Usage: scripts/download_data.sh            from the archive named below
#        FROM=<directory> scripts/download_data.sh     from files that are already here
set -euo pipefail
ZENODO_RECORD=${ZENODO_RECORD:-TODO}   # the number at the end of https://zenodo.org/records/<number>
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${FROM:-}" ]; then
  [ "$ZENODO_RECORD" != TODO ] || { echo "the data archive is not published yet: set ZENODO_RECORD or FROM"; exit 1; }
  FROM=$ROOT/data/download; mkdir -p "$FROM"
  URL=https://zenodo.org/records/$ZENODO_RECORD/files
  curl -fsSL "$URL/SHA256SUMS?download=1" -o "$FROM/SHA256SUMS"
  while read -r _ name; do curl -fL -C - "$URL/$name?download=1" -o "$FROM/$name"; done < "$FROM/SHA256SUMS"
fi
(cd "$FROM" && sha256sum --quiet -c SHA256SUMS)
mkdir -p "$ROOT/data"
for f in "$FROM"/*.tar.gz; do tar -xzf "$f" -C "$ROOT/data"; done
echo "unpacked to $ROOT/data/runs"
