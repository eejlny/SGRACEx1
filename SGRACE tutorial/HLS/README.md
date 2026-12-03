# SGRACE kernel – source layout

The kernel is in 4 `.cpp` files and 2 headers, grouped by stage. The code is the
same as in the previous 13-file version. Functions were only moved between files,
and every `#pragma HLS` line is unchanged.

## How the files are connected

```
sgrace_main.h          configuration switches + data types (MAX_N, GAT_ENABLE, SPMM_BLOCK, ...)
      ^
sgrace_core.h          includes, constants, buf types, and the declaration of EVERY kernel function
      ^
every .cpp file        starts with  #include "sgrace_core.h"
```

Every function is declared in `sgrace_core.h`, so any `.cpp` file can call a
function in another `.cpp` file. Each file compiles on its own, and the linker joins them.

**Vitis HLS project:** put all 6 files in the same folder and add the **4** `.cpp`
files as kernel sources (`add_files` for each one in `script.tcl`).
The hardware top function is `mmult_top` (it holds all `#pragma HLS INTERFACE` lines).
`kernelmult1` is a software wrapper around it (sets some defaults and prints outputs).

## Files

| File | Contents | Was |
|---|---|---|
| `sgrace_main.h` | Configuration switches and data types | `sgrace_main.h` |
| `sgrace_core.h` | Shared includes, constants, `buf`/`bufl` types, all function declarations | `sgrace_kernel.h` |
| `sgrace_main.cpp` | FIFO profiling counters, `check_fifo_*`, `mmult_wrapper`, `mmult_top` (hardware top), `kernelmult1` | `sgrace_main.cpp` |
| `collect.cpp` | **Collect stage, FEA × W.** Part 1 `readb`, `readbl`, `loop_fea` · Part 2 `float_to_fix`, `compute1_1`, `compute1_12` · Part 3 `dsp_kernel_wrapper_fea`, `_lin` · Part 4 `dsp_kernel_float_fea`, `dsp_kernel_int_fea`, `_lin` | `loop_fea.cpp` + the feature parts of `compute.cpp`, `dsp_kernel_wrappers.cpp`, `dsp_kernels.cpp` |
| `aggregate.cpp` | **Aggregate stage, attention + ADJ × C.** Part 1 `loop_adj`, `loop_adj2` · Part 2 `loop_attention` · Part 3 `mxv*`, `prepare_attentional_mechanism_*`, `generate_attention_candidates`, `func_*`, `compute_attention2` · Part 4 `scale`, `compute2_4`, `compute2_2`, `compute2_1` · Part 5 `dsp_kernel_wrapper_adj_*` · Part 6 `dsp_kernel_float_adj_*`, `dsp_kernel_int_adj_*` | `loop_adj.cpp`, `loop_attention.cpp`, `attention.cpp` + the adjacency parts of `compute.cpp`, `dsp_kernel_wrappers.cpp`, `dsp_kernels.cpp` |
| `read_write.cpp` | **Reading and writing.** Part 1 `reada1_coo`, `reada2_*`, `reada22_*` · Part 2 `readptr_*`, `read_ptr*`, `proc_ptr*`, `read_dataflow*` · Part 3 `readval_*` · Part 4 `quanta`, `quantf`, `quantl`, `quantw`, `quantwl` · Part 5 `writec`, `writeout`, `writes`, `writesx4`, `writec_transpose` | `read_matrices.cpp`, `read_pointers.cpp`, `read_values.cpp`, `quantization.cpp`, `write_output.cpp` |

Each `.cpp` file starts with a header that lists its parts. Each part starts with
a banner that names the old file it came from, followed by that file's original
description.

## Call order

`kernelmult1` → `mmult_top` → `mmult_wrapper`, which runs two DATAFLOW processes:

- `loop_fea` (collect.cpp): `readb` / `readbl` → `reada1_coo` → `compute1_1` (+ `compute1_12`)
- `loop_adj2` (aggregate.cpp), which runs
  - `loop_attention`: `reada22_coo` (or `reada2_coo` + the GAT attention chain + `writes`)
  - `loop_adj`: `compute2_1` → `writec` → `writeout`

The readers, quantisers and writers it calls are in sgrace_read_write.cpp. The
`model` instruction bits are explained at the top of `sgrace_main.cpp`.

## Verification of the merge

The merge was checked against the previous 13-file version with g++, the
open-source Xilinx `ap_int` headers and the C-simulation shims from
`sgrace_clean/test/csim_shim`:

- With comments and whitespace removed, the old and new `.cpp` files contain
  exactly the same code lines. `sgrace_core.h` differs from `sgrace_kernel.h`
  only in its include-guard name, and `sgrace_main.h` is byte-identical.
- Both versions define the same 74 kernel functions, and each function
  compiles to identical machine code (`-O0`, ignoring the positions of
  addresses and constants). This was checked for the default build and for
  `GAT_ENABLE=1`, `GAT_ENABLE=1 GATV2=1`, `qbits=1`, `GAT_ENABLE=1 qbits=1`,
  `SPMM_BLOCK=4` and `LINEAR_ENABLE=0`.
