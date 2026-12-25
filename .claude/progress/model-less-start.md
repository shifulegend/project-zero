# Start with no model (issue #153) — before the pre-release

Stories and acceptance: see issue #153.

## Design
- Server started without --model: `ApiContext.slot` (api/model_slot): phase none -> loading ->
  ready, one way (no swapping). 0 = ready, so contexts built with a model are unchanged.
- Routes are tagged in the route table: needs a model (503 `no_model_loaded` / `model_loading`
  until ready), reads model fields (runs under the publish lock while pending), or neither.
- Loading runs on its own thread; only publishing the pointers holds the lock.
- `POST /v1/models/load {"model":"id[:QUANT]"}` (same guard as config writes).
- REPL: a small loop before a model exists (/catalog /pull /use), then the normal run_repl.
- Downloads: no queue, every one starts at once (#150 owner decision).

## Phases
1. downloads all at once  2. API/server  3. web UI  4. REPL + pz run <id>  5. docs, installer

## Verify
make release/test/debug CC=gcc and clang; make test-tsan; tests/e2e_no_model.sh;
python3 tools/changelog.py check; tools/check_*.py
