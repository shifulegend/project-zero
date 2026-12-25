#!/usr/bin/env bash
# lib_fake_hub.sh — a model hub on disk for the catalogue e2e scripts, served through file://
# (PZ_HF_ENDPOINT), like tests/test_model_pull.c: the listing is under api/models/<repo>/tree/main
# and the files under <repo>/resolve/main/ and, for the commit the catalogue pins (FAKE_HUB_REV),
# under <repo>/resolve/<FAKE_HUB_REV>/. Source it, then call: fake_hub_setup <scratch dir>.
#
# Sets HUB_DIR, PZ_HF_ENDPOINT, PZ_CATALOG (a one-model manifest: id tiny-1b, repo acme/tiny-GGUF,
# files Q4_K_M 60000 bytes and Q8_0 70000 bytes) and XDG_DATA_HOME / PZ_CACHE_DIR inside the
# scratch dir, so nothing touches the user's own models folder or cache.

FAKE_HUB_REV=0123456789abcdef0123456789abcdef01234567

# add_hub_file <scratch> <name> <bytes>: writes the file, prints its tree entry (no newline).
add_hub_file() {
    local dir="$1/hub/acme/tiny-GGUF/resolve/main" name="$2" bytes="$3" sha
    local pinned="$1/hub/acme/tiny-GGUF/resolve/$FAKE_HUB_REV"
    mkdir -p "$dir" "$pinned"
    head -c "$bytes" /dev/urandom >"$dir/$name"
    cp "$dir/$name" "$pinned/$name"
    sha=$(sha256sum "$dir/$name" | cut -d' ' -f1)
    printf '{"type":"file","path":"%s","size":%s,"lfs":{"oid":"%s","size":%s}}' \
        "$name" "$bytes" "$sha" "$bytes"
    printf '%s' "$sha" >"$1/sha.$name"
}

fake_hub_setup() {
    local root="$1" tree="$1/hub/api/models/acme/tiny-GGUF/tree"
    mkdir -p "$tree" "$root/data" "$root/cache"
    local e1 e2
    e1=$(add_hub_file "$root" tiny-Q4_K_M.gguf 60000)
    e2=$(add_hub_file "$root" tiny-Q8_0.gguf 70000)
    printf '[%s,%s]' "$e1" "$e2" >"$tree/main"
    local s4 s8
    s4=$(cat "$root/sha.tiny-Q4_K_M.gguf")
    s8=$(cat "$root/sha.tiny-Q8_0.gguf")
    cat >"$root/catalog.json" <<JSON
{"schema":1,"catalog_version":1,"generated_at":"2026-12-25T00:00:00Z",
 "expires_at":"2099-01-01T00:00:00Z","families":[{"id":"tiny","name":"Tiny","vendor":"Acme",
 "blurb":"A fake family for tests.","arch":"llama","models":[{"id":"tiny-1b","name":"Tiny 1B",
 "params":1000000000,"license":{"spdx":"mit"},"support":"tested",
 "source":{"repo":"acme/tiny-GGUF","revision":"$FAKE_HUB_REV"},"variants":[
 {"quant":"Q4_K_M","file":"tiny-Q4_K_M.gguf","bytes":60000,"sha256":"$s4","recommended":true},
 {"quant":"Q8_0","file":"tiny-Q8_0.gguf","bytes":70000,"sha256":"$s8"}
 ]}]}]}
JSON
    export HUB_DIR="$root/hub" PZ_HF_ENDPOINT="file://$root/hub" PZ_CATALOG="$root/catalog.json"
    export XDG_DATA_HOME="$root/data" PZ_CACHE_DIR="$root/cache"
}
