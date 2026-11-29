#!/usr/bin/env bash
# Assemble the GitHub Pages source for the eduevals docs into OUT_DIR:
# this folder's theme config/includes/styles/assets, plus one page per
# document, each with a tab bar (doc_tabs.html) and a generated table of
# contents under its title. The source .md files are not modified.
#
#   eduevals/site/assemble.sh _site_src
set -euo pipefail

SITE="$(cd "$(dirname "$0")" && pwd)"
DOCS="$(dirname "$SITE")"
OUT="${1:?usage: assemble.sh OUT_DIR}"

mkdir -p "$OUT"
(cd "$SITE" && tar --exclude=assemble.sh -cf - .) | (cd "$OUT" && tar -xf -)

# page SRC OUT_NAME TITLE NAV_ORDER PERMALINK
page() {
  local src="$DOCS/$1" out="$OUT/$2"
  {
    printf -- '---\ntitle: %s\nnav_order: %s\npermalink: %s\n---\n\n' "$3" "$4" "$5"
    printf '{%% include doc_tabs.html %%}\n\n'
    awk '
      !done && /^# / {
        print; print "{: .no_toc }"; print ""
        print "## Contents"; print "{: .no_toc .text-delta }"; print ""
        print "1. TOC"; print "{:toc}"; print ""
        done = 1; next
      }
      { print }
    ' "$src"
  } > "$out"
}

# Output names match the source names so jekyll-relative-links can resolve
# links between the documents (e.g. USAGE.md's [README.md](README.md)).
page USAGE.md  index.md  "User guide" 1 /
page README.md README.md "README"     2 /readme/
page DESIGN.md DESIGN.md "Design"     3 /design/
