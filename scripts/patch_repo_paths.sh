#!/usr/bin/env bash
# Expand __REPO_ROOT__ placeholders (committed so clones carry no machine-specific prefix).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "Patching __REPO_ROOT__ -> ${ROOT}"
export LANG=C
find "${ROOT}" -type f ! -path "${ROOT}/.git/*" \( \
  -name '*.urdf' -o -name '*.xacro' -o -name '*.bak' -o -name '*.yaml' -o -name '*.md' \
\) -exec grep -l '__REPO_ROOT__' {} \; | while read -r f; do
  sed -i "s|__REPO_ROOT__|${ROOT}|g" "$f"
done
echo "Done. Re-run this script if you move the repository directory."
