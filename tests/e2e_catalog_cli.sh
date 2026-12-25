#!/usr/bin/env bash
# e2e_catalog_cli.sh — `pz catalog` and `pz pull <catalogue id>` against a fake file:// hub
# (tests/lib_fake_hub.sh): the listing in its three forms, a pull by catalogue id (recommended
# file, and id:QUANT), the installed marker afterwards, and that `pz pull owner/repo:quant`,
# `pz list` and the error for an unknown name behave as before.
#
# Usage: tests/e2e_catalog_cli.sh      (run `make release` first; needs curl, sha256sum, python3)
# No model is needed; not part of `make test`.
set -u

PZ="$(realpath "${PZ:-./pz}")"
FAIL=0
check() { # check <label> <wanted> <got>
    if [ "$2" = "$3" ]; then
        echo "  [PASS] $1"
    else
        echo "  [FAIL] $1: wanted '$2', got '$3'"
        FAIL=$((FAIL + 1))
    fi
}

has() { printf '%s' "$1" | grep -c -- "$2"; } # has <text> <pattern>: matching lines

# shellcheck source=tests/lib_fake_hub.sh
. "$(dirname "$0")/lib_fake_hub.sh"
SCRATCH=$(mktemp -d)
trap 'rm -rf "$SCRATCH"' EXIT
fake_hub_setup "$SCRATCH"
MODELS="$XDG_DATA_HOME/project-zero/models/acme/tiny-GGUF"

# --- the listing -------------------------------------------------------------------------------
plain=$("$PZ" catalog --plain)
check "--plain: one line for the one model" 1 "$(printf '%s\n' "$plain" | wc -l)"
check "--plain: twelve tab-separated fields" 12 \
    "$(printf '%s\n' "$plain" | awk -F'\t' '{print NF}')"
check "--plain: id, family, quant" "tiny-1b	tiny	1000000000	Q4_K_M" \
    "$(printf '%s' "$plain" | cut -f1-4)"
check "--plain: fits (a few GB free is plenty for 60 kB)" fits "$(printf '%s' "$plain" | cut -f6)"
check "--plain: not installed yet" no "$(printf '%s' "$plain" | cut -f9)"
check "--plain: the pull reference" "acme/tiny-GGUF:Q4_K_M" "$(printf '%s' "$plain" | cut -f12)"

tree=$("$PZ" catalog)
check "tree: shows the model" 1 "$(has "$tree" 'tiny-1b Tiny 1B')"
check "tree: says fits with numbers" 1 "$(has "$tree" 'fits: needs about')"
check "tree: ends with the pull hint" 1 "$(has "$tree" 'pz pull <id>')"
check "tree: no colour in a pipe" 0 "$(has "$tree" "$(printf '\033')")"
check "pz models is the same command" "$tree" "$("$PZ" models)"
# free RAM (field 8) moves between runs; everything else must match
same() { cut -f1-7,9-12; }
check "family filter" "$(printf '%s' "$plain" | same)" "$("$PZ" catalog tiny --plain | same)"
"$PZ" catalog nosuch >/dev/null 2>&1
check "unknown family exits 2" 2 $?
"$PZ" catalog --bogus >/dev/null 2>&1
check "unknown flag exits 2" 2 $?
"$PZ" catalog --catalog-url https://example.org/c.json >/dev/null 2>&1
check "refresh settings are configuration, not pz catalog flags (#150)" 2 $?

# --- pz catalog TERM: a model id is its card, words list the matches (#150) ----------------------
card=$("$PZ" catalog tiny-1b)
check "an id prints the card" 1 "$(has "$card" '^Tiny 1B (tiny-1b)$')"
check "the card lists every file" 2 "$(has "$card" '^    Q[48]_')"
check "the card names the pinned source" 1 "$(has "$card" 'acme/tiny-GGUF at 0123456789ab')"
words=$("$PZ" catalog fake family)
check "words: count first" "1 of 1 models match 'fake family'." \
    "$(printf '%s\n' "$words" | head -1)"
check "words: one hit is its card" 1 "$(has "$words" '^Tiny 1B (tiny-1b)$')"
check "words --plain: the matching rows" tiny-1b "$("$PZ" catalog Q8_0 --plain | cut -f1)"
miss=$("$PZ" catalog tiny-1x 2>&1)
check "no match exits 2" 2 $?
check "and suggests a close id" 1 "$(has "$miss" 'Did you mean: tiny-1b')"
check "and names the owner/repo path" 1 "$(has "$miss" 'pz pull <owner>/<repo>')"
check "--offline is accepted" "$(printf '%s' "$plain" | same)" \
    "$("$PZ" catalog --offline --plain | same)"
json_ok=$("$PZ" catalog --json | python3 -c \
    'import json,sys; m=json.load(sys.stdin)["models"][0]; print(m["id"], m["fit"]["state"])')
check "--json parses" "tiny-1b fits" "$json_ok"
bad=$(PZ_CATALOG="$SCRATCH/nonexistent.json" "$PZ" catalog 2>&1)
check "a bad PZ_CATALOG is an error, not a fallback" 1 "$(printf '%s' "$bad" | grep -c PZ_CATALOG)"

# --- pull by catalogue id -----------------------------------------------------------------------
out=$("$PZ" pull tiny-1b:Q8_0 2>&1)
check "pull id:QUANT succeeds" 0 $?
check "it says what it resolved to" 1 "$(has "$out" 'tiny-1b -> acme/tiny-GGUF:Q8_0')"
check "the file is in the models folder" 70000 "$(stat -c %s "$MODELS/tiny-Q8_0.gguf")"
got=$(sha256sum "$MODELS/tiny-Q8_0.gguf" | cut -d' ' -f1)
check "and verified" "$(cat "$SCRATCH/sha.tiny-Q8_0.gguf")" "$got"
# A catalogue pull reads neither the listing nor main: the pinned commit is enough (#150).
rm -f "$MODELS/tiny-Q8_0.gguf"
mv "$HUB_DIR/api" "$SCRATCH/api.off"
mv "$HUB_DIR/acme/tiny-GGUF/resolve/main" "$SCRATCH/main.off"
"$PZ" pull tiny-1b:Q8_0 >/dev/null 2>&1
check "pull id needs only the pinned file" 0 $?
mv "$SCRATCH/api.off" "$HUB_DIR/api"
mv "$SCRATCH/main.off" "$HUB_DIR/acme/tiny-GGUF/resolve/main"
check "catalog now marks it installed" yes "$("$PZ" catalog --plain | cut -f9)"
check "tree shows which file" 1 "$("$PZ" catalog | grep -c 'installed: Q8_0')"

out=$("$PZ" pull tiny-1b 2>&1)
check "pull id picks the recommended file" 1 "$(has "$out" 'acme/tiny-GGUF:Q4_K_M')"
check "and downloads it" 60000 "$(stat -c %s "$MODELS/tiny-Q4_K_M.gguf")"
out=$("$PZ" pull tiny-1b:Q9_9 2>&1)
check "an unknown quant is refused" 1 "$(has "$out" "no file 'Q9_9'")"
check "and lists the choices" 1 "$(has "$out" 'Available: Q4_K_M Q8_0')"
(cd "$SCRATCH" && : >local.gguf && "$PZ" pull local.gguf >/dev/null 2>&1)
check "an existing file is not a catalogue id (today's error)" 2 $?

# --- the expert path is unchanged ---------------------------------------------------------------
rm -rf "$XDG_DATA_HOME/project-zero"
out=$("$PZ" pull acme/tiny-GGUF:Q4_K_M 2>&1)
check "pull owner/repo:quant still works" 0 $?
check "it prints no catalogue line" 0 "$(has "$out" ' -> ')"
check "the file is there" 60000 "$(stat -c %s "$MODELS/tiny-Q4_K_M.gguf")"
check "pz list shows it" 1 "$("$PZ" list | grep -c 'tiny-Q4_K_M.gguf')"
out=$("$PZ" pull notanid 2>&1)
check "an unknown id is still today's error" 2 $?
check "with today's text" 1 "$(has "$out" 'Expected one model name like owner/repo')"
out=$("$PZ" pull --help)
check "pull --help is today's text" 1 "$(has "$out" 'usage: pz pull <owner>/<repo>')"

echo "=== $FAIL failed ==="
[ "$FAIL" -eq 0 ]
