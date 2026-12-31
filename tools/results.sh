#!/bin/bash
# Prende dal ramo `results` la cartella di un lavoro gia' finito.
#
#   tools/results.sh NOME DESTINAZIONE
set -euo pipefail
name=$1 to=$2
tmp=$(mktemp -d)
url=https://github.com/${GITHUB_REPOSITORY:-DarK-ram/argo-v2-lab}.git
for attempt in 1 2 3 4; do
    rm -rf "$tmp/r"
    if git clone -q --depth 1 --branch results --filter=blob:none --sparse "$url" "$tmp/r" && git -C "$tmp/r" sparse-checkout set "$name" > /dev/null; then
        [ -d "$tmp/r/$name" ] || { echo "nel ramo results non c'e' $name"; exit 1; }
        mkdir -p "$to" && cp -R "$tmp/r/$name/." "$to/"
        echo "presi i risultati di $name: $(find "$to" -type f | wc -l) file"
        exit 0
    fi
    sleep $((attempt * 5))
done
echo "non sono riuscito a leggere il ramo results"
exit 1
