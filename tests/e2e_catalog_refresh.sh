#!/usr/bin/env bash
# e2e_catalog_refresh.sh — the signed model-list refresh of the real ./pz against a loopback HTTP
# server (tests/lib_catalog_server.py): 200, 304 (If-None-Match), 404, oversize, slow, bad JSON,
# older version, expired, unsigned, bad signature, a key that is not trusted, the precedence of
# $PZ_CATALOG over the cache over the built-in list, PZ_OFFLINE, the lazy switches, and that
# `pz --help`, `pz list` and a plain run make no network call (a fake curl records every call).
#
# The manifests come from tools/gen_catalog_sign_fixtures.py --relative (dated from today, signed
# with a TEST key; the key is trusted through PZ_CATALOG_PUBKEY because the embedded production
# slots are still placeholders), so the real clock never turns the suite stale.
#
# Usage: tests/e2e_catalog_refresh.sh   (run `make release CC=gcc` first; needs curl, python3)
# Takes about 15 s (the slow case waits out the 10 s timeout). Not part of `make test`.
set -u

PZ="$(realpath "${PZ:-./pz}")"
HERE="$(cd "$(dirname "$0")" && pwd)"
FAIL=0
check() { # check <label> <wanted> <got>
    if [ "$2" = "$3" ]; then
        echo "  [PASS] $1"
    else
        echo "  [FAIL] $1: wanted '$2', got '$3'"
        FAIL=$((FAIL + 1))
    fi
}

SCRATCH=$(mktemp -d)
SRV=
cleanup() {
    [ -n "$SRV" ] && kill "$SRV" 2>/dev/null
    rm -rf "$SCRATCH"
}
trap cleanup EXIT

# --- the served directories --------------------------------------------------------------------
FIX="$SCRATCH/fixtures"
python3 "$HERE/../tools/gen_catalog_sign_fixtures.py" --relative "$FIX" >/dev/null || exit 2
W="$SCRATCH/www"
mkdir -p "$W/ok" "$W/older" "$W/expired" "$W/unsigned" "$W/badsig" "$W/garbage" "$W/key2"
cp "$FIX/v5.json" "$W/ok/catalog.json" && cp "$FIX/v5.json.sig" "$W/ok/catalog.json.sig"
cp "$FIX/v2.json" "$W/older/catalog.json" && cp "$FIX/v2.json.sig" "$W/older/catalog.json.sig"
cp "$FIX/expired.json" "$W/expired/catalog.json"
cp "$FIX/expired.json.sig" "$W/expired/catalog.json.sig"
cp "$FIX/v5.json" "$W/unsigned/catalog.json"
cp "$FIX/v5.json" "$W/badsig/catalog.json" && cp "$FIX/v2.json.sig" "$W/badsig/catalog.json.sig"
cp "$FIX/garbage.json" "$W/garbage/catalog.json"
cp "$FIX/garbage.json.sig" "$W/garbage/catalog.json.sig"
cp "$FIX/v6_key2.json" "$W/key2/catalog.json"
cp "$FIX/v6_key2.json.sig" "$W/key2/catalog.json.sig"

LOG="$SCRATCH/server.log"
: >"$LOG"
python3 "$HERE/lib_catalog_server.py" "$W" "$SCRATCH/port" "$LOG" &
SRV=$!
for _ in $(seq 50); do [ -s "$SCRATCH/port" ] && break; sleep 0.1; done
PORT=$(cat "$SCRATCH/port")
URL="http://127.0.0.1:$PORT"
KEY1=$(cat "$FIX/key1.pub")
KEY2=$(cat "$FIX/key2.pub")

# A clean environment per case: its own cache dir, no switch set, the TEST key trusted.
new_env() { # new_env <name>
    CACHE="$SCRATCH/cache-$1"
    mkdir -p "$CACHE"
}
pz() { # pz <args...>: runs ./pz catalog-side commands in the case's environment
    env -u CI -u DO_NOT_TRACK -u PZ_OFFLINE -u PZ_CATALOG PZ_CACHE_DIR="$CACHE" \
        PZ_CATALOG_PUBKEY="${PUBKEY:-$KEY1}" PZ_CATALOG_URL="${CAT_URL-}" HOME="$SCRATCH/home" \
        "$PZ" "$@"
}
mkdir -p "$SCRATCH/home"
gets() { grep -c "GET /$1" "$LOG"; } # requests so far for a path prefix
listed() { pz catalog --plain --offline 2>/dev/null | cut -f1 | tr '\n' ' '; }

# --- 200 ---------------------------------------------------------------------------------------
echo "== 200, then 304"
new_env ok
CAT_URL="$URL/ok/catalog.json" pz catalog --refresh >"$SCRATCH/out" 2>&1
check "refresh: exit 0" 0 $?
check "the manifest is cached" 1 "$([ -s "$CACHE/catalog.json" ] && echo 1 || echo 0)"
check "and its signature" 64 "$(stat -c %s "$CACHE/catalog.json.sig")"
check "the list now comes from the cache" 1 "$(listed | grep -c 'test-model')"
check "only User-Agent and the curl basics were sent" 1 \
    "$(grep 'GET /ok/catalog.json ' "$LOG" | head -1 | grep -c 'headers=accept,host,user-agent ')"
check "the User-Agent is pz/<version>" 1 \
    "$(grep 'GET /ok/catalog.json ' "$LOG" | head -1 | grep -c 'ua=pz/')"
CAT_URL="$URL/ok/catalog.json" pz catalog --refresh >"$SCRATCH/out" 2>&1
check "second refresh: exit 0" 0 $?
check "it sent If-None-Match" 1 "$(grep -c 'GET /ok/catalog.json .*inm=inm' "$LOG")"
check "the cache is unchanged" 1 "$(listed | grep -c 'test-model')"

# --- failures leave the cache alone ------------------------------------------------------------
refuse() { # refuse <label> <path> [more flags]: --refresh must fail and cache nothing
    new_env "$1"
    CAT_URL="$URL/$2/catalog.json" pz catalog --refresh >"$SCRATCH/out" 2>&1
    check "$1: exit 1" 1 $?
    check "$1: nothing cached" 0 "$([ -e "$CACHE/catalog.json" ] && echo 1 || echo 0)"
    check "$1: says why" 1 "$([ -s "$SCRATCH/out" ] && echo 1 || echo 0)"
}
echo "== refusals"
refuse "404" missing
refuse "oversize" big
refuse "bad json" garbage
refuse "expired" expired
refuse "unsigned" unsigned
refuse "bad signature" badsig
refuse "slow" slow
echo "== a key that is not trusted, then trusted"
new_env key2
CAT_URL="$URL/key2/catalog.json" pz catalog --refresh >"$SCRATCH/out" 2>&1
check "signed by another key: exit 1" 1 $?
PUBKEY=$KEY2 CAT_URL="$URL/key2/catalog.json" pz catalog --refresh >"$SCRATCH/out" 2>&1
check "with that key trusted: exit 0" 0 $?

echo "== an older catalogue_version is refused"
new_env older
CAT_URL="$URL/ok/catalog.json" pz catalog --refresh >/dev/null 2>&1
CAT_URL="$URL/older/catalog.json" pz catalog --refresh >"$SCRATCH/out" 2>&1
check "version 2 after version 5: exit 1" 1 $?
check "the cache still holds version 5" 1 "$(grep -c '"catalog_version": 5' "$CACHE/catalog.json")"

# --- precedence --------------------------------------------------------------------------------
echo "== precedence"
new_env prec
CAT_URL="$URL/ok/catalog.json" pz catalog --refresh >/dev/null 2>&1
sed 's/test-model/override-model/' "$FIX/v5.json" >"$SCRATCH/override.json"
over=$(PZ_CATALOG="$SCRATCH/override.json" env -u CI PZ_CACHE_DIR="$CACHE" HOME="$SCRATCH/home" \
    "$PZ" catalog --plain --offline 2>/dev/null | cut -f1 | tr '\n' ' ')
check "PZ_CATALOG beats the cache" 1 "$(printf '%s' "$over" | grep -c 'override-model')"
check "the cache beats the built-in list" 1 "$(listed | grep -c 'test-model')"
new_env fresh
check "no cache: the built-in list" 1 "$(listed | grep -c 'smollm2')"

# --- offline and the lazy switches -------------------------------------------------------------
echo "== offline and the switches"
new_env offl
before=$(gets ok)
PZ_OFFLINE=1 env -u CI PZ_CACHE_DIR="$CACHE" HOME="$SCRATCH/home" \
    PZ_CATALOG_URL="$URL/ok/catalog.json" "$PZ" catalog --refresh >/dev/null 2>&1
check "PZ_OFFLINE: --refresh fails" 1 $?
check "PZ_OFFLINE: no request" "$before" "$(gets ok)"
lazy() { # lazy <label> <wanted GETs of catalog.json> <command...>
    local label=$1 want=$2 start
    new_env "lazy-${label// /_}"
    shift 2
    start=$(grep -c 'GET /ok/catalog.json ' "$LOG")
    "$@" >/dev/null 2>&1
    check "lazy: $label" "$want" "$(($(grep -c 'GET /ok/catalog.json ' "$LOG") - start))"
}
# The refresh settings are configuration (pz config, or PZ_<KEY> in the environment), not flags of
# pz catalog (issue #150).
export PZ_CATALOG_URL="$URL/ok/catalog.json"
LAZY_ARGS=(catalog)
lazy "a plain pz catalog refreshes once" 1 \
    env -u CI -u DO_NOT_TRACK PZ_CACHE_DIR="$CACHE" PZ_CATALOG_PUBKEY="$KEY1" HOME="$SCRATCH/home" \
    "$PZ" "${LAZY_ARGS[@]}"
lazy "CI=1 stops it" 0 \
    env CI=1 -u DO_NOT_TRACK PZ_CACHE_DIR="$CACHE" HOME="$SCRATCH/home" "$PZ" "${LAZY_ARGS[@]}"
lazy "DO_NOT_TRACK=1 stops it" 0 \
    env -u CI DO_NOT_TRACK=1 PZ_CACHE_DIR="$CACHE" HOME="$SCRATCH/home" "$PZ" "${LAZY_ARGS[@]}"
lazy "PZ_OFFLINE=1 stops it" 0 \
    env -u CI -u DO_NOT_TRACK PZ_OFFLINE=1 PZ_CACHE_DIR="$CACHE" HOME="$SCRATCH/home" \
    "$PZ" "${LAZY_ARGS[@]}"
lazy "no-catalog-refresh stops it" 0 \
    env -u CI -u DO_NOT_TRACK PZ_CACHE_DIR="$CACHE" HOME="$SCRATCH/home" \
    PZ_NO_CATALOG_REFRESH=true "$PZ" "${LAZY_ARGS[@]}"
lazy "--offline stops it" 0 \
    env -u CI -u DO_NOT_TRACK PZ_CACHE_DIR="$CACHE" HOME="$SCRATCH/home" \
    "$PZ" "${LAZY_ARGS[@]}" --offline
echo "== the second lazy run inside the interval"
new_env twice
twice_start=$(grep -c 'GET /ok/catalog.json ' "$LOG")
for _ in 1 2; do
    env -u CI -u DO_NOT_TRACK PZ_CACHE_DIR="$CACHE" PZ_CATALOG_PUBKEY="$KEY1" HOME="$SCRATCH/home" \
        "$PZ" "${LAZY_ARGS[@]}" >/dev/null 2>&1
done
check "two runs, one request for the manifest" 1 \
    "$(($(grep -c 'GET /ok/catalog.json ' "$LOG") - twice_start))"

# --- no network where there must be none -------------------------------------------------------
echo "== no network call from --help, list or a model run"
FAKE="$SCRATCH/fakebin"
mkdir -p "$FAKE"
printf '#!/bin/sh\necho "$@" >>"%s/curl.log"\nexit 7\n' "$SCRATCH" >"$FAKE/curl"
chmod +x "$FAKE/curl"
: >"$SCRATCH/curl.log"
new_env nonet
quiet() { env -u CI -u DO_NOT_TRACK PATH="$FAKE:$PATH" PZ_CACHE_DIR="$CACHE" HOME="$SCRATCH/home" \
    "$PZ" "$@" >/dev/null 2>&1; }
quiet --help
quiet list
quiet catalog --offline
MODEL="$(dirname "$HERE")/models/smollm2-q8_0.gguf"
if [ -f "$MODEL" ]; then
    quiet --model "$MODEL" --prompt "Hi" --max-tokens 2 --temperature 0 --threads 2 --no-calibrate
else
    echo "  [SKIP] no models/smollm2-q8_0.gguf for the model-load case"
fi
check "curl was never run" 0 "$(wc -l <"$SCRATCH/curl.log")"

echo
if [ "$FAIL" -eq 0 ]; then
    echo "e2e_catalog_refresh: all passed"
else
    echo "e2e_catalog_refresh: $FAIL FAILED"
fi
exit "$FAIL"
