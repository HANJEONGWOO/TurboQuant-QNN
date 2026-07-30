#!/usr/bin/env python3
"""Phase-3B numerical core: prove the S26 HTP fp16 conversion is byte-identical
to the CPU reference float_to_half (round-to-nearest-even) that tq_kv_append_cpu
uses for the FP16 KV encoding.

The FP16 KV append store is exactly `float_to_half(clamp(x, +/-65504))`
(device/phase2_full_model.cpp tq_store_vector_cpu, TQ_KV_ENCODING_FLOAT16). This
harness isolates the conversion half: it feeds a stress set (round-to-even ties,
fp16 denormals, negatives, near/over fp16-max) through a Cast(fp32->fp16) graph
on the HTP and compares the result byte-for-byte to numpy float16 (which equals
the C++ _Float16 cast bit-for-bit).

Usage:
  generate : phase3_fp16_rounding_parity.py generate  <workdir>
  compare  : phase3_fp16_rounding_parity.py compare   <workdir>
Between the two, run on device:
  qnn-net-run --backend libQnnHtp.so --model libqnn_cast_model.so \\
    --input_list input_list.txt --output_dir out
(model source: device/tq_htp_cast_fp16_model.cpp; qnn-net-run widens the fp16
output to fp32 losslessly, so the comparison is done in fp32 space.)

Verified result (SM8850 / Hexagon V81, QAIRT 2.48): in-range byte-exact match
7669/7669; the only divergence is |x|>65504, where raw Cast yields +/-inf while
the CPU clamps to +/-65504 -- i.e. TqKvAppendFp16 must apply the +/-65504 clamp
before conversion to be byte-exact. See benchmarks/phase3_htp_feasibility_receipt.json.
"""
import sys
import numpy as np

N_FIXED = 7672  # must match the tensor shape in device/tq_htp_cast_fp16_model.cpp
FP16_MAX = 65504.0


def build_vectors() -> np.ndarray:
    rng = np.random.default_rng(20260731)
    parts = [
        rng.uniform(-8, 8, 2000).astype(np.float32),          # typical K/V range
        rng.standard_normal(1000).astype(np.float32),
    ]
    f16 = np.arange(0, 2048, dtype=np.uint16)                 # exact fp16 ties
    lo = f16.view(np.float16).astype(np.float32)
    hi = (f16 + 1).astype(np.uint16).view(np.float16).astype(np.float32)
    mid = ((lo + hi) * 0.5).astype(np.float32)
    parts += [mid, -mid]
    parts.append(rng.uniform(-6e-5, 6e-5, 500).astype(np.float32))   # fp16 denormals
    parts.append(np.array([65504, 65505, 70000, -65504, -70000,
                           65472, 65488], np.float32))               # clamp edge
    parts.append(np.arange(-16, 16, 0.5, dtype=np.float32))          # exact values
    x = np.concatenate(parts).astype(np.float32)
    if x.size % 8:
        x = np.concatenate([x, np.zeros(8 - x.size % 8, np.float32)])
    assert x.size == N_FIXED, f"expected {N_FIXED} elements, got {x.size}"
    return x


def generate(workdir: str) -> None:
    x = build_vectors()
    x.tofile(f"{workdir}/input_fp32.raw")
    ref = np.clip(x, -FP16_MAX, FP16_MAX).astype(np.float32).astype(np.float16)
    ref.tofile(f"{workdir}/ref_fp16.raw")
    with open(f"{workdir}/input_list.txt", "w") as fh:
        fh.write(f"in_fp32:={workdir}/input_fp32.raw\n")
    print(f"wrote {x.size} elements to {workdir}/input_fp32.raw + ref_fp16.raw")


def compare(workdir: str) -> int:
    x = np.fromfile(f"{workdir}/input_fp32.raw", dtype=np.float32)
    ref16 = np.fromfile(f"{workdir}/ref_fp16.raw", dtype=np.uint16)
    got_f32 = np.fromfile(f"{workdir}/out/Result_0/out_fp16.raw", dtype=np.float32)
    got16 = got_f32.astype(np.float16).view(np.uint16)
    inrange = np.abs(x) <= FP16_MAX
    eq = ref16 == got16
    n_in = int(inrange.sum())
    print(f"in-range byte-exact fp16 match: {int(eq[inrange].sum())}/{n_in}")
    oor = ~inrange
    if oor.any():
        print("out-of-range (clamp) inputs :", x[oor])
        print("  CPU ref (clamped)         :",
              ref16[oor].view(np.float16).astype(np.float32))
        print("  HTP raw Cast              :", got_f32[oor])
    ok = bool(eq[inrange].all())
    print("PASS" if ok else "FAIL",
          "- HTP fp16 rounding == CPU float_to_half (in-range)")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("generate", "compare"):
        print(__doc__)
        sys.exit(2)
    if sys.argv[1] == "generate":
        generate(sys.argv[2])
    else:
        sys.exit(compare(sys.argv[2]))
