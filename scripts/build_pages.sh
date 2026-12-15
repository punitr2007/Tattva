#!/usr/bin/env bash
# Collects the browser screen into _site/ for GitHub Pages. It holds no book text:
# the passages come from your own Tattva server, whose address is set on the page.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site
mkdir -p _site/static
cp server/static/index.html _site/
cp -r server/static/fonts _site/static/fonts
touch _site/.nojekyll
echo "Built _site/ ($(du -sh _site | cut -f1))"
