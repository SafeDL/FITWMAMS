#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mathlib="${CONDA_PREFIX:?Activate the tread environment}/opt/mathlib4-4.36.0"
revision=fc4f59e577feb1a4956671bc04ac18aaaf8cd842
if [[ ! -d "$mathlib" || "$(git -C "$mathlib" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected Mathlib v4.36.0 under $mathlib. See doc/experiments.md." >&2
    exit 1
fi
result=$(mktemp)
trap 'unlink "$result"' EXIT
lean --version > "$result"
echo "Mathlib $revision" >> "$result"
sha256sum CertifiedTail.lean TailRisk.lean SearchBudget.lean >> "$result"
lean -DwarningAsError=true CertifiedTail.lean >> "$result"
mathpath=$(cd "$mathlib" && lake env printenv LEAN_PATH)
LEAN_PATH="$mathpath" lean -DwarningAsError=true TailRisk.lean >> "$result"
LEAN_PATH="$mathpath" lean -DwarningAsError=true SearchBudget.lean >> "$result"
test "$(grep -c "^'TailAudit\." "$result")" -eq 7
test "$(grep -c "^'TailRisk\." "$result")" -eq 6
test "$(grep -c "^'SearchBudget\." "$result")" -eq 2
if grep -q 'sorryAx' "$result"; then exit 1; fi
tee verification.txt < "$result"
