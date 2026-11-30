#!/bin/bash
# Clone the official model code listed in third_party/repos.txt into $VFM_LAB/repos, each at its commit.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dest="${VFM_LAB:-$here/lab}/repos"
mkdir -p "$dest"
grep -v '^#' "$here/third_party/repos.txt" | while read -r name url commit; do
  [ -n "$name" ] || continue
  if [ ! -d "$dest/$name/.git" ]; then git clone -q "$url" "$dest/$name"; fi
  git -C "$dest/$name" fetch -q origin "$commit" 2>/dev/null || true
  git -C "$dest/$name" checkout -q "$commit"
  echo "$name $(git -C "$dest/$name" rev-parse --short HEAD)"
done
