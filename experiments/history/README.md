# Historical experiment index

The project was developed cumulatively. Phase directories are therefore an
evidence history, not separate copies of the model runtime.

| Phase | Historical focus | Code now used by the canonical runtime |
| --- | --- | --- |
| 1 | Host TurboQuant cache and read semantics | quantizer/cache reference |
| 2 | Full-model QNN linears and artifact pipeline | linear contexts and plan |
| 3 | HTP CURRENT_PACKED KV append | HTP append adapter |
| 4 | direct-packed fused HTP attention | attention adapter/custom op |
| 5 | HTP-resident decoder glue and hidden state | current runtime |

Historical host and device harnesses live below this directory. Old receipts
continue to record the exact paths and hashes captured at measurement time;
they are not rewritten to pretend the moved files are the original sources.
The current runtime is selected through `scripts/turboquant_full_model.py`.

Historical result JSON stays under `benchmarks/`; it must never be rewritten to
claim current-source provenance after a refactor.
