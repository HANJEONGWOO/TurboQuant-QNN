# Script ownership

## Current user entry points

- `turboquant_full_model.py`: canonical export/build/context/stage/run command.
- `turboquant_adapter.py`: unified append/attention/decoder HTP adapter builder.
- `turboquant_ppl.py`: canonical WikiText scorer.
- `turboquant_compare.py`: CPU-decoder versus HTP-resident comparator.

## Active validation implementations

- `runtime/full_model.py`: export/build/context/stage/run implementation.
- `runtime/htp_adapter.py`: unified append/attention/decoder adapter builder.
- `validation/chunk128_ppl.py`: source-bound PPL scorer implementation.
- `validation/compare_decoder.py`: decoder correctness implementation.
- `validation/attention_fault_retry.sh`: fail-closed hardware regression.

## Compatibility and historical entry points

Earlier milestone commands live under `experiments/history/`. They are retained
for receipt reproduction but are not runtime entry points.

New automation must use the canonical entry points unless it is explicitly
reproducing a historical receipt.
