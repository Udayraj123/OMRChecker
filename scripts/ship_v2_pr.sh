#!/usr/bin/env bash
# Push v2/core-tdd-on-master, open the PR, post issue hygiene. Requires: gh auth login.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="${REPO:-Udayraj123/OMRChecker}"
BRANCH="${BRANCH:-v2/core-tdd-on-master}"
SKIP_PUSH="${SKIP_PUSH:-0}"

verify_release() {
  test "$(git branch --show-current)" = "$BRANCH"
  git diff --quiet
  git diff --cached --quiet
  scripts/verify.sh
  (
    cd src/frontend
    npm test
    npm run typecheck
    npm run build
  )
  uv run mkdocs build --strict
}

comment() {
  local issue="$1"
  local body="$2"
  echo "Commenting on #${issue}..."
  gh issue comment "$issue" --repo "$REPO" --body "$body"
}

post_hygiene() {
  local pr_url="${1:-}"
  local solved="Addressed on branch \`v2/core-tdd-on-master\` (v2 Core rewrite).${pr_url:+ See ${pr_url}.} Please verify on tip and close if confirmed."
  for issue in 36 99 105 128 191 190 234 210 247 207 259 327 325 201 209; do
    comment "$issue" "$solved"
  done
  comment 37 "$(cat <<'EOF'
**Path 1 (editor) status on `v2/core-tdd-on-master`:** the template editor now uses production `/template/*` with **block-parametric** editing — drag a field-block group to patch `origin`; side panel patches `bubblesGap` / `labelsGap` / `bubbleDimensions`; Python re-expands layout and estimates. Freeform per-bubble drag is intentionally out of scope.

**Path 2 (auto-layout from a fully bubbled image)** remains a later classical/ML track and is not done here.
EOF
)"
  comment 41 "$(cat <<'EOF'
Scope note for v2: the in-repo template editor is a **layout editor** over production `template.json` (Excalidraw + `/template/*`). We are **not** building a TypeScript/browser OMR detection twin — reading sheets stays in the Python Core pipeline (CLI / HTTP / Docker). Full in-browser grading remains out of scope for this branch.
EOF
)"
}

verify_release
gh auth status
if [ "$SKIP_PUSH" != "1" ]; then
  git fetch origin "$BRANCH"
  remote_tip="$(git rev-parse "refs/remotes/origin/${BRANCH}")"
  git push --force-with-lease="refs/heads/${BRANCH}:${remote_tip}" \
    -u origin "HEAD:refs/heads/${BRANCH}"
  PR_URL=$(gh pr create --repo "$REPO" --base master --head "$BRANCH" \
    --title "v2 Core TDD: process_sheet, editor, HTTP/Docker, docs" \
    --body-file generated-docs/PR-v2-core-tdd-on-master.md)
  echo "PR: $PR_URL"
else
  PR_URL="${PR_URL:-}"
fi
post_hygiene "$PR_URL"
echo "Done."
