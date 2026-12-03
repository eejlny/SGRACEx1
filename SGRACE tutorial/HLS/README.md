# SGRACE HLS kernel – code guide

SGRACE is a Vitis HLS accelerator for graph neural networks (GCN, GAT, SAGE and Linear layers).
It runs on Zynq UltraScale+ devices and is called from PyTorch through PYNQ. This guide explains
how the code is organised, how data moves through the accelerator, and how to configure and build it.

## 1. What the accelerator computes

Each layer computes

```
OUT = ADJ x (FEA x W)
```

- **FEA** – node features (sparse or dense), one row per node
- **W** – layer weights
- **ADJ** – adjacency matrix of the graph (sparse or dense)

The work is done in two stages:

1. **Collect:** `C = FEA x W` transforms the features of every node.
2. **Aggregate:** `OUT = ADJ x C` combines the results of each node's neighbours.

Two optional paths extend this:

- **GAT attention:** the adjacency values are replaced by attention weights computed on the device.
- **Linear path:** `FEA x W2` is computed in parallel and added to the output (Linear and SAGE layers).

All inputs and outputs in DDR are `float`. The hardware quantises them to 1–8 bits, computes in
fixed point, and de-quantises the result.

## 2. Files

```
sgrace_main.h          configuration switches + data types
      ^
sgrace_core.h          HLS includes, constants, buffer types, declaration of every function
      ^
every .cpp file        starts with  #include "sgrace_core.h"
```

| File | What it contains |
|---|---|
| `sgrace_main.h` | Build-time switches (sizes, precision, GAT, linear path) and all data types |
| `sgrace_core.h` | Shared includes, FIFO depths, `buf`/`bufl` buffer types, declarations of all functions |
| `sgrace_main.cpp` | `mmult_top` (hardware top function and all interface ports), `mmult_wrapper`, `kernelmult1` (software wrapper for testing) |
| `sgrace_collect.cpp` | Collect stage: `loop_fea`, weight loaders `readb`/`readbl`, `compute1_1` (FEA x W), `compute1_12` (FEA x W2), and their multiply kernels |
| `sgrace_aggregate.cpp` | Aggregate stage: `loop_adj2`, `loop_attention`, `loop_adj`, the GAT attention functions, `compute2_1` (ADJ x C), and their multiply kernels |
| `sgrace_read_write.cpp` | Matrix readers (`reada*`, `readptr*`, `readval*`), quantisers (`quant*`) and output writers (`writec`, `writeout`, `writes`) |

Each `.cpp` file starts with a header that lists its parts. Each part starts with a banner and a
short description, so you can jump straight to the section you need.

## 3. Suggested reading order

1. **`sgrace_main.h`**: see the sizes, switches and data types.
2. **`sgrace_main.cpp`**: start at `mmult_top`, then `mmult_wrapper`. This shows the two top-level stages and the buffers between them.
3. **`sgrace_collect.cpp`, Part 1 (`loop_fea`)**: one iteration per layer: load weights, read features, compute C.
4. **`sgrace_aggregate.cpp`, Parts 1–2 (`loop_adj2`, `loop_attention`, `loop_adj`)**: read the adjacency, optionally compute attention, compute ADJ x C and write the output.
5. **`sgrace_read_write.cpp`**: how matrices are read from DDR and turned into FIFO streams, and how results are written back.
6. **Compute units and DSP kernels** (the later parts of the collect and aggregate files): the inner multiply-accumulate loops.

## 4. Data flow

```
mmult_top
 └─ mmult_wrapper                                  (DATAFLOW)
     ├─ loop_fea          for every layer          sgrace_collect.cpp
     │    readb / readbl  -> weights into on-chip memory
     │    reada1_coo      -> feature values, columns, row lengths
     │    compute1_1      -> C = FEA x W           -> C_buffer11 (+ A_buffer11 for GAT)
     │    compute1_12     -> FEA x W2              -> linear_pipo
     │
     └─ loop_adj2                                  (DATAFLOW)   sgrace_aggregate.cpp
          ├─ loop_attention   for every layer
          │    reada22_coo                        (no GAT)  adjacency -> loop_adj
          │    reada2_coo + attention + writes    (GAT)     attention weights -> loop_adj, E1/S1 to DDR
          └─ loop_adj         for every layer
               compute2_1     -> ADJ x C, optional ReLU
               writec         -> add linear result, de-quantise
               writeout       -> D1 in DDR, or DS1/DS1R/DS1C AXI streams
```

**Ping-pong buffers.** `C_buffer11`, `A_buffer11` and `linear_pipo` are `hls::stream_of_blocks`
with 2 blocks. While `loop_adj2` works on layer L from one block, `loop_fea` can fill the other
block with layer L+1.

**Sparse streams.** Every reader produces three FIFOs that a compute unit consumes:

| FIFO | Content |
|---|---|
| `A_fifo` | non-zero values, row by row |
| `col_indices_fifo` | column index of each value |
| `rnnz_fifo` | number of non-zeros in each row |

The multiply kernels read one non-zero per clock and multiply it with a whole row of the dense
operand (`B_WIDTH_BLOCK` columns in parallel).

## 5. Configuration (`sgrace_main.h`)

| Setting | Default | Meaning |
|---|---|---|
| `MAX_N` | 4096 | Maximum number of graph nodes |
| `MAX_M` | 4096 | Maximum number of input features |
| `MAX_P` | 64 | Hidden channels = parallel compute lanes (must be even) |
| `qbits` | 8 | 8 = 8-bit build, 1 = binary build |
| `GAT_ENABLE` | 0 | 1 = build the attention engine (needs much more memory) |
| `GATV2` | 0 | 1 = GATv2 scoring |
| `LINEAR_ENABLE` | 1 | 1 = build the linear path (needed for Linear and SAGE layers) |
| `SPMM_BLOCK` | 1 | Feature rows processed together (1, 2 or 4) |
| `OPT_ATTN` | 1 | Attention FIFO depth = `MAX_N / OPT_ATTN` |
| `MAX_FIFO` | 16 | Depth of the FIFOs between processes |

Keep these settings at their current values: `FEA_THREADS = ADJ_THREADS = 1`, `COO_MODE = 1`,
`PIPO_BLOCKS = 2`, `SIGNED_MODE = 0`, `FIXEDPOINT`, `ATEN_BLOCK = 1`. Their other values are not
supported by the current code.

Example board settings: RFSoC 2x2 uses `MAX_N = MAX_M = 4096`, `MAX_P = 64`, `GAT_ENABLE = 1`.
Ultra96-V2 uses `4096 / 4096 / 16` with `GAT_ENABLE = 0`.

## 6. Per-layer instruction word

The host sends one byte `model[L]` per layer (up to 5 layers). Each bit selects a behaviour:

| Bit | Name | When set |
|---|---|---|
| 0 | adjacency `gemm_mode` | adjacency is dense (otherwise sparse COO) |
| 1 | feature `gemm_mode` | features are dense (otherwise sparse COO) |
| 2 | output `stream_mode` | output goes to AXI streams instead of DDR |
| 3 | input `stream_mode` | features come from AXI streams instead of DDR |
| 4 | `relu` | apply ReLU with threshold `srelu[L]` |
| 5 | `gat_mode` | use attention weights instead of adjacency values |
| 6 | `linear_mode` | run the linear path (FEA x W2) |
| 7 | `sage_mode` | together with bit 6: SAGE layer |

Bits 6 and 7 select the layer type:

| Bit 7 | Bit 6 | Layer | Paths used |
|---|---|---|---|
| 0 | 0 | GCN (GAT if bit 5 is set) | collect + aggregate |
| 0 | 1 | Linear | linear path only |
| 1 | 1 | SAGE | collect + aggregate + linear path |

In the code this appears as `gcn_path = !(linear_mode ^ sage_mode)`.

## 7. Input and output data

**Sparse matrices (COO).** `rowPtr_*` holds the **row index of every non-zero**, sorted by row,
plus one extra entry at the end (`nnz + 1` entries). `columnIndex_*` and `values_*` hold `nnz`
entries each.

> Every row must have at least one entry. If a row is empty, store an explicit `0.0`.
> Adjacency matrices with self-loops already meet this rule.

**Dense matrices.** `values_*` is the matrix in row-major order. Column indices are generated
by a counter.

**Weights.** `B[i + j*M]` is the weight from input feature `i` to output channel `j`. Layer 0
starts at offset 0 with `M = M_fea`. Layer L > 0 starts at `MAX_P*M_fea + (L-1)*MAX_P*MAX_P` with
`M = MAX_P`. `B2` holds the linear weights in the same layout. `ate_m` holds the GAT attention
vector (`2*MAX_P` values).

**Outputs.**

| Port | Content |
|---|---|
| `D1` | Row-major `N_adj x P_w[L]` floats (bit 2 clear) |
| `DS1`, `DS1R`, `DS1C` | Value, row and column of each output (bit 2 set). If the next layer is sparse, zeros are skipped |
| `E1` | GAT: attention score of every edge |
| `S1` | GAT: attention coefficient (softmax) of every edge |

Only the `*1` ports are used. The `*2/3/4` ports and a few other ports (`shift`, `bias`,
`profiling`, `zero_point_*`, `clamp_*`, `array_c_adjust`) are part of the interface so the
register map matches the host driver, but the logic does not read them.

## 8. Quantisation

Every input value is converted to fixed point in four steps (`quant*` in `sgrace_read_write.cpp`):

```
v = clip( round(s * x), alpha, beta )      q = v >> (bits - f_align - 1)
```

| Function | Used for | Range |
|---|---|---|
| `quanta` | adjacency | unsigned `[0, beta_qu]` |
| `quantf` | features | unsigned `[0, beta_qu]` |
| `quantl` | linear-path features | signed `±beta_qul/2` |
| `quantw` | weights and attention vector | signed `±beta_qu/2` |
| `quantwl` | linear-path weights | signed `±beta_qul/2` |

With the usual 8-bit settings (`beta_qu = 255`, `f_align = 0`) the stored value is `v / 128`.
`f_align = 7` selects binary (±1) quantisation.

After FEA x W, `compute1_1` shifts the result by `scale_fea[L]` and stores it with 1, 2, 4 or 8 bits,
chosen at run time by `quantized_multiplier`. This lets one 8-bit bitstream emulate lower
precisions during training. `writec` multiplies the final result by `deq_factor[L]` to return
float values.

## 9. Building

1. Set `MAX_N`, `MAX_M`, `MAX_P`, `GAT_ENABLE` and `LINEAR_ENABLE` in `sgrace_main.h` for your board.
2. Put all six files in one folder and add the four `.cpp` files as kernel sources in Vitis HLS
   (one `add_files` line each in `script.tcl`). Set the top function to `mmult_top`.
3. Check `set_part` in `script.tcl` (for example `xczu27dr-ffve1156-2-i` for the RFSoC 2x2), then run
   `vitis_hls -f ./script.tcl` for C simulation, synthesis and IP export.
4. Build the bitstream with the Vivado project script (`project_3.tcl` for Vivado 2022.1, or
   `project_1.tcl` for 2025.2).
5. Copy the bitstream to the board and use `sgrace.py` / `config.py` from the demo notebook.

Tested tool versions: Vitis/Vivado 2022.1 with PYNQ 2.7.0; Vitis 2025.2 also compiles cleanly.

## 10. Where to look when you want to…

| Task | Place |
|---|---|
| Change buffer sizes or enable GAT | `sgrace_main.h` |
| Add or change a port | `mmult_top` in `sgrace_main.cpp` (and the host driver) |
| Change how weights are loaded | `readb` / `readbl`, `sgrace_collect.cpp` Part 1 |
| Change the re-quantisation of C | `compute1_1`, `sgrace_collect.cpp` Part 2 |
| Change the activation | `compute2_1`, `sgrace_aggregate.cpp` Part 4 |
| Change the attention maths | `sgrace_aggregate.cpp` Part 3 |
| Change how inputs are read or quantised | `sgrace_read_write.cpp` Parts 1–4 |
| Change the output format | `writec` / `writeout`, `sgrace_read_write.cpp` Part 5 |
