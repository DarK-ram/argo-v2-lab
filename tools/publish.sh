#!/bin/bash
# Porta i risultati di un lavoro nel ramo `results`, sotto NOME/. Solo file fino a 45 MB: il resto resta nell'artefatto.
#
#   tools/publish.sh NOME CARTELLA
set -euo pipefail
name=$1 from=$(cd "$2" && pwd)
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
url=https://x-access-token:${GH_TOKEN:?manca GH_TOKEN}@github.com/${GITHUB_REPOSITORY:?}.git
for attempt in 1 2 3 4 5 6; do
    rm -rf "$tmp/r"
    if git ls-remote --exit-code "$url" results > /dev/null 2>&1; then
        git clone -q --depth 1 --branch results "$url" "$tmp/r"
    else
        git init -q "$tmp/r" && git -C "$tmp/r" checkout -q --orphan results && git -C "$tmp/r" remote add origin "$url"
    fi
    git -C "$tmp/r" config user.name "github-actions[bot]"
    git -C "$tmp/r" config user.email "41898282+github-actions[bot]@users.noreply.github.com"
    mkdir -p "$tmp/r/$name"
    (cd "$from" && find . -type f -size -45M -print0 | xargs -0 -r -I{} cp --parents {} "$tmp/r/$name/")
    git -C "$tmp/r" add -A
    git -C "$tmp/r" commit -q -m "risultati: $name (${GITHUB_RUN_ID:-locale})" || { echo "nulla di nuovo"; exit 0; }
    if git -C "$tmp/r" push -q origin results 2> /dev/null; then echo "pubblicato $name"; exit 0; fi
    sleep $((attempt * 7))
done
echo "non sono riuscito a pubblicare $name"
exit 1
