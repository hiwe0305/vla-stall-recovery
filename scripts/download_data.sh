#!/usr/bin/env bash
# The stored records of the paper -> data/runs (about 470 MB unpacked).
# Usage: scripts/download_data.sh            from the published data set
#        FROM=<directory> scripts/download_data.sh     from files that are already here (its raw/ directory)
set -euo pipefail
DATASET=${DATASET:-hiwe0305/vla-stall-recovery}; REVISION=${REVISION:-v1.1}   # on huggingface.co/datasets
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${FROM:-}" ]; then
  FROM=$ROOT/data/download; mkdir -p "$FROM"
  URL=https://huggingface.co/datasets/$DATASET/resolve/$REVISION/raw
  curl -fsSL "$URL/SHA256SUMS" -o "$FROM/SHA256SUMS"
  while read -r _ name; do
    (cd "$FROM" && grep " $name\$" SHA256SUMS | sha256sum --status -c 2>/dev/null) || curl -fL "$URL/$name" -o "$FROM/$name"
  done < "$FROM/SHA256SUMS"
fi
(cd "$FROM" && sha256sum --quiet -c SHA256SUMS)
mkdir -p "$ROOT/data"
while read -r _ name; do tar -xzf "$FROM/$name" -C "$ROOT/data"; done < "$FROM/SHA256SUMS"
echo "unpacked to $ROOT/data/runs"
