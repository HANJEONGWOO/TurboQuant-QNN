# Canonical native runtime

`device/runtime/turboquant_full_model.cpp` is the single integrated
implementation. It owns
the model loop, QNN linear contexts, CURRENT_PACKED cache, CPU validation
oracles and dispatch boundary for HTP append, attention and resident decoder
adapters.

The surrounding HTP adapters remain in `device/` because they are independently
built into Android and V81 artifacts. Their active inventory is documented in
`docs/current_runtime.md`.

Old receipts retain their historical source names and hashes. New builds use
this canonical path and enter through `scripts/turboquant_full_model.py`.
