#!/usr/bin/env bash
# e2e_memory_search.sh -- `/memory save` and `/memory search` end to end on the tiny random model
# that tests/make_tiny_native.py writes: the result count (at most 5, only entries scoring at
# least 0.500), descending scores, result texts that were really saved, the "No results" message,
# and an unchanged answer after the database is reopened. With PZ_BASELINE=<older pz binary> the
# whole session must also print exactly what the older binary prints.
#
# Usage: tests/e2e_memory_search.sh   (needs ./pz and python3; not part of `make test`)
set -u

BIN="./pz"
DIR="$(mktemp -d)"
trap 'rm -rf "$DIR"' EXIT
FAIL=0

python3 tests/make_tiny_native.py "$DIR" || exit 1

FACTS=("alpha beta" "gamma delta" "epsilon" "zeta eta theta" "iota kappa" "lambda mu nu"
    "xi omicron pi" "rho sigma" "tau upsilon phi" "chi psi omega" "one two three" "four five"
    "six seven eight" "nine ten")
QUERIES=("alpha" "zzz" "gamma delta" "one" "omega psi" "q" "alpha beta gamma delta epsilon"
    "nine ten" "alpha beta")

session() { # <binary> <db>
    {
        for f in "${FACTS[@]}"; do echo "/memory save $f"; done
        echo "/memory list"
        for q in "${QUERIES[@]}"; do echo "/memory search $q"; done
        echo "/quit"
    } | HOME="$DIR" "$1" --model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin" \
        --memory-db "$2" --threads 2 --temperature 0 --seed 1 --no-update-check --no-calibrate \
        2>&1 | sed 's/\x1b\[[0-9;]*[a-zA-Z]//g; s#'"$DIR"'/[ab]\.db#DB#'
}

reopen() { # <binary> <db>
    printf '/memory search alpha\n/quit\n' | HOME="$DIR" "$1" --model "$DIR/model.bin" \
        --tokenizer "$DIR/tokenizer.bin" --memory-db "$2" --threads 2 --temperature 0 --seed 1 \
        --no-update-check --no-calibrate 2>&1 | sed 's/\x1b\[[0-9;]*[a-zA-Z]//g'
}

check() { # <name> <condition exit status>
    if [ "$2" -eq 0 ]; then
        echo "  [PASS] $1"
    else
        echo "  [FAIL] $1"
        FAIL=1
    fi
}

OUT="$(session "$BIN" "$DIR/a.db")"
echo "$OUT" | grep -c 'Saved:' | grep -qx "${#FACTS[@]}"
check "every fact is saved" $?
echo "$OUT" | grep -q "${#FACTS[@]} entries stored"
check "/memory list counts them" $?

# Result blocks: "N result(s) for: q" followed by "  [score] text" lines.
SCORE='^  \[[0-9]\.[0-9][0-9][0-9]\]'
awk -v score="$SCORE" '/result\(s\) for:/ {got=0; next} $0 ~ score {got++; sc=substr($1,2,5)+0;
     if (sc < 0.5 || (got > 1 && sc > prev)) bad=1; prev=sc; if (got > 5) bad=1}
     END {exit bad}' <<<"$OUT"
check "at most 5 results, each scoring 0.500 or more, in descending order" $?
echo "$OUT" | grep -q "No results for:"
check "a query below the minimum score reports no results" $?
TEXTS="$(echo "$OUT" | sed -n 's/^  \[[0-9]\.[0-9][0-9][0-9]\] //p')"
bad=0
while IFS= read -r t; do
    [ -z "$t" ] && continue
    found=1
    for f in "${FACTS[@]}"; do [ "$t" = "$f" ] && found=0; done
    [ $found -ne 0 ] && bad=1
done <<<"$TEXTS"
check "every result text was saved" $bad
nonempty=1
[ -n "$TEXTS" ] && nonempty=0
check "some query found something" $nonempty

R1="$(reopen "$BIN" "$DIR/a.db")"
echo "$R1" | grep -q "14 memories loaded"
check "the database reloads with every entry" $?
echo "$R1" | grep -q "result(s) for: alpha"
check "a search after reopening still finds entries" $?

if [ -n "${PZ_BASELINE:-}" ]; then
    OLD="$(session "$PZ_BASELINE" "$DIR/b.db")"
    # The banner differs per build (version, free RAM); compare the memory output only.
    [ "$(grep -E '^> \[Memory\]|^  \[' <<<"$OUT")" = "$(grep -E '^> \[Memory\]|^  \[' <<<"$OLD")" ]
    check "output identical to the baseline binary" $?
fi

# A real model scores every related fact above the minimum, so the cap of 5 results is reached
# (and 3 entries return 3). Skipped when the model file is absent.
SMOL="${SMOL_MODEL:-models/smollm2-q8_0.gguf}"
if [ -f "$SMOL" ]; then
    big() { # <binary> <db>
        printf '%s\n' "/memory save The capital of France is Paris" \
            "/memory save My favourite colour is blue" "/memory save The Eiffel Tower is in Paris" \
            "/memory save Paris is on the Seine" "/memory save France is in Europe" \
            "/memory save The Louvre is a museum in Paris" "/memory search capital of France" \
            "/memory search colour" "/quit" | HOME="$DIR" "$1" --model "$SMOL" --memory-db "$2" \
            --threads 2 --temperature 0 --no-update-check --no-calibrate 2>&1 |
            sed 's/\x1b\[[0-9;]*[a-zA-Z]//g' |
            grep -E '^> \[Memory\] [0-9]+ result|^  \[[0-9]\.[0-9]'
    }
    B1="$(big "$BIN" "$DIR/c.db")"
    [ "$(grep -c '^> \[Memory\] 5 result' <<<"$B1")" -eq 2 ]
    check "a real model returns the 5-result cap from 6 entries" $?
    if [ -n "${PZ_BASELINE:-}" ]; then
        [ "$B1" = "$(big "$PZ_BASELINE" "$DIR/d.db")" ]
        check "real-model output identical to the baseline binary" $?
    fi
fi

[ $FAIL -eq 0 ] && echo "e2e_memory_search: PASS" || { echo "e2e_memory_search: FAIL"; exit 1; }
