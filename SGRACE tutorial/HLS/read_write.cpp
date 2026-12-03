/*===============================================================================
* This file is part of the SGRACE GNN accelerator
* has been written at Linkoping/UPM University
* Author : Jose Nunez-Yanez
*Copyright (C) 2026 Jose Nunez-Yanez
*Licensed under the MIT license. See LICENSE file in the project root for details
===============================================================================
*/

// READ / WRITE: everything that moves data between DDR / AXI streams and the
// compute stages.
//
//   Part 1  reada1_coo, reada2_*, reada22_* : top-level readers of one matrix.
//           Each one calls a pointer reader and a value reader and produces
//           the 3 FIFOs a compute unit needs:
//               A_fifo (values), col_indices_fifo (columns), rnnz_fifo (non-zeros per row)
//   Part 2  readptr_*, read_ptr*, proc_ptr*, read_dataflow* : non-zeros per row (rnnz).
//   Part 3  readval_* : quantised values and their column indices.
//   Part 4  quanta, quantf, quantl, quantw, quantwl : float -> fixed-point
//           quantisers, used by the readers and by the weight loaders.
//   Part 5  writec, writeout, writes, writesx4 (+ legacy writec_transpose) :
//           combination, de-quantisation and write-back of the results.
//
// The readers are called from loop_fea (sgrace_collect.cpp) and
// loop_attention (sgrace_aggregate.cpp); the writers from loop_adj and
// loop_attention (sgrace_aggregate.cpp). All functions are declared in sgrace_core.h.

/**
 * @file    sgrace_read_write.cpp
 * @brief   Input readers, quantisers and output writers of the SGRACE accelerator.
 */

#include "sgrace_core.h"


// ============================================================================
// Part 1: top-level matrix readers (reada1_coo, reada2_*, reada22_*)
// (formerly read_matrices.cpp)
// ============================================================================


// Matrix readers (one per input matrix).
//
// Each function prepares the start pointers for the rows it must read and then
// calls the pointer reader (rnnz per row) and the value reader (value + column).
// Together they produce the 3 FIFOs a compute unit needs:
//     A_fifo (values), col_indices_fifo (columns), rnnz_fifo (non-zeros per row)
//
//   reada1_coo  : feature matrix FEA (COO), feeds compute1 (FEA x W)
//   reada2_*    : adjacency matrix ADJ, ATYPE values, used when GAT is enabled
//   reada22_*   : adjacency matrix ADJ, ITYPE values, used when GAT is disabled

/*
 * Top-level readers for the sparse/dense input matrices of the SGRACE accelerator.
 *
 * Each reader positions the DDR pointers at the block of rows assigned to it
 * and then calls two sub-readers:
 *   - a pointer reader (readptr_*) that produces the number of non-zeros per row;
 *   - a value reader   (readval_*) that produces the quantised values and their
 *                      column indices.
 *
 * Storage modes, selected per layer by the gemm_mode bits of the model word:
 *   - gemm_mode = 0 : sparse (CSR or COO), described by rowPtr / columnIndex / values;
 *   - gemm_mode = 1 : dense, row-major with M values per row (only values is used).
 * Feature matrices use bit 1 (FEA gemm_mode); adjacency matrices use bit 0.
 *
 * Feature data can also be streamed over AXI-Stream (*_feas ports) instead of
 * read from DDR, selected by bit 3 (input stream) of the model word.
 */


// ----------------------------------------------------------------------------
// Read the feature matrix of layer B_index.
// Layer 0 has M input features, hidden layers have B_WIDTH_BLOCK features.
// ----------------------------------------------------------------------------
/**
 * @brief  Read the feature matrix of layer B_index (COO format).
 *
 * @param nnz_fea                Number of non-zeros of the feature matrix.
 * @param beta_qu, f_align       Quantisation range and alignment, GNN path.
 * @param beta_qul, f_alignl     Quantisation range and alignment, linear path.
 * @param quantization_scale_fea Per-layer feature scales, GNN path.
 * @param quantization_scale_lin Per-layer feature scales, linear path.
 * @param last_index             [out] Reserved (not assigned).
 * @param model                  Per-layer instruction bits.
 * @param M                      Number of input features of layer 0.
 * @param first_row, row_count   Block of rows to read.
 * @param A_fifo_fea, col_indices_fifo_fea, rnnz_fifo_fea
 *                               [out] Value, column and row-length streams (GNN path).
 * @param A_fifo_fea_sage, col_indices_fifo_fea_sage, rnnz_fifo_fea_sage
 *                               [out] Value, column and row-length streams (linear path).
 * @param rowPtr_fea, columnIndex_fea, values_fea
 *                               Feature matrix in DDR.
 * @param rowPtr_feas, columnIndex_feas, values_feas
 *                               Feature matrix as AXI streams (stream mode).
 * @param B_index                Index of the layer being processed.
 * @param layer_loop             Number of layers (not used here).
 */
void reada1_coo(int nnz_fea, int beta_qu, int f_align, int beta_qul, int f_alignl, float quantization_scale_fea[5],
                float quantization_scale_lin[5], int &last_index, ap_uint<1> model[5][8], int M, int first_row,
                int row_count, hls::stream<FTYPE> &A_fifo_fea, hls::stream<int> &col_indices_fifo_fea,
                hls::stream<int> &rnnz_fifo_fea, hls::stream<LTYPE> &A_fifo_fea_sage,
                hls::stream<int> &col_indices_fifo_fea_sage, hls::stream<int> &rnnz_fifo_fea_sage, int *rowPtr_fea,
                int *columnIndex_fea, INTYPE *values_fea, hls::stream<ASTYPE> &rowPtr_feas,
                hls::stream<ASTYPE> &columnIndex_feas, hls::stream<ASTYPE> &values_feas, int B_index, int layer_loop)
{
    // Number of values (non-zeros, or dense elements) to read for this block
    int last_index_fea;
    bool gemm_mode, stream_mode, linear_mode, sage_mode;
    int M_int;

    // Decode the layer instruction
    gemm_mode = model[B_index][1];
    stream_mode = model[B_index][3];
    linear_mode = model[B_index][6];
    sage_mode = model[B_index][7];

    if (B_index == 0) // first layer
        M_int = M;
    else
        M_int = B_WIDTH_BLOCK; // in hidden layers the input width (number of features) is the B_WDITH BLOCK

    // move the pointers to the first row of this block
    if (gemm_mode == 0)
    {
        columnIndex_fea += first_row;
        values_fea += first_row;
        rowPtr_fea += first_row;
        last_index_fea = nnz_fea;
    }
    else
    {
        values_fea += first_row * M_int;
        last_index_fea = row_count * M_int;
    }

    std::cout << "Last_index_fea " << last_index_fea << std::endl;

    // rnnz per row -> rnnz_fifo_fea (GNN) / rnnz_fifo_fea_sage (linear)
    readptr_coo_fea(nnz_fea, sage_mode, linear_mode, stream_mode, gemm_mode, row_count, M_int, rowPtr_fea, rowPtr_feas,
                    rnnz_fifo_fea, rnnz_fifo_fea_sage);
    // values + columns -> A_fifo_fea / col_indices_fifo_fea (and the _sage FIFOs)
    readval_coo_fea(beta_qu, f_align, beta_qul, f_alignl, quantization_scale_fea, quantization_scale_lin, sage_mode,
                    linear_mode, stream_mode, gemm_mode, M_int, last_index_fea, A_fifo_fea, col_indices_fifo_fea,
                    A_fifo_fea_sage, col_indices_fifo_fea_sage, values_fea, values_feas, columnIndex_fea,
                    columnIndex_feas, B_index);
}

// ----------------------------------------------------------------------------
// Read a CSR adjacency block (rows first_row .. first_row+row_count-1), ATYPE values.
// Also sends the total number of non-zeros to the E/S writers.
// ----------------------------------------------------------------------------
/**
 * @brief  Read a block of a CSR adjacency matrix with ATYPE values (GAT builds).
 *
 * @param beta_qu, f_align        Quantisation range and alignment.
 * @param quantization_scale_adj  Adjacency quantisation scale.
 * @param gemm_mode               0 = sparse (CSR), 1 = dense.
 * @param M                       Number of columns (dense mode).
 * @param first_row, row_count    Block of rows to read.
 * @param A_fifo_adj, col_indices_fifo_adj, rnnz_fifo_adj
 *                                [out] Value, column and row-length streams.
 * @param rnnz_fifo_adj_total_e, rnnz_fifo_adj_total_s
 *                                [out] Total non-zeros of the block, for the E1 / S1 writers.
 * @param rowPtr_adj, columnIndex_adj, values_adj
 *                                CSR adjacency matrix in DDR.
 */
void reada2_csr(int beta_qu, int f_align, float quantization_scale_adj, bool gemm_mode, int M, int first_row,
                int row_count, hls::stream<ATYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                hls::stream<int> &rnnz_fifo_adj_total_e, hls::stream<int> &rnnz_fifo_adj_total_s,
                hls::stream<int> &rnnz_fifo_adj, int *rowPtr_adj, int *columnIndex_adj, INTYPE *values_adj)
{
    // feature sparse matrix

    // Number of values (non-zeros, or dense elements) to read for this block
    int last_index_adj;

    // gemm_mode 0 (sparse): position the pointers at the first non-zero of row first_row
    // gemm_mode 1 (dense) : position the value pointer at row first_row (M values per row)
    if (gemm_mode == 0)
    {
        last_index_adj = rowPtr_adj[first_row + row_count] - rowPtr_adj[first_row];

        columnIndex_adj += rowPtr_adj[first_row];
        values_adj += rowPtr_adj[first_row];
        rowPtr_adj += first_row;
    }
    else
    {
        last_index_adj = row_count * M;
        values_adj += first_row * M;
    }

    // Total non-zeros of the block, used by the E1 and S1 writers
    rnnz_fifo_adj_total_e << last_index_adj;
    rnnz_fifo_adj_total_s << last_index_adj;

    // feature sparse matrix

    // adjacency sparse matrix

    // rnnz per row -> rnnz_fifo_adj
    readptr_csr_adj(gemm_mode, row_count, M, rowPtr_adj, rnnz_fifo_adj);

    // values + columns -> A_fifo_adj / col_indices_fifo_adj
    readval_csr_adj(beta_qu, f_align, quantization_scale_adj, gemm_mode, M, last_index_adj, A_fifo_adj,
                    col_indices_fifo_adj, values_adj, columnIndex_adj);
}

// ----------------------------------------------------------------------------
// Read a COO adjacency matrix, ATYPE values (GAT path).
// For GAT layers it also sends the total non-zeros to the E/S writers.
// ----------------------------------------------------------------------------
/**
 * @brief  Read a COO adjacency matrix with ATYPE values (GAT builds).
 *
 * @param nnz_adj                 Number of non-zeros of the adjacency matrix.
 * @param beta_qu, f_align        Quantisation range and alignment.
 * @param quantization_scale_adj  Adjacency quantisation scale.
 * @param model                   Per-layer instruction bits (bit 0 = ADJ gemm_mode,
 *                                bit 5 = gat_mode, bit 6 = linear_mode, bit 7 = sage_mode).
 * @param M                       Number of columns (dense mode).
 * @param first_row, row_count    Block of rows to read.
 * @param A_fifo_adj, col_indices_fifo_adj, rnnz_fifo_adj
 *                                [out] Value, column and row-length streams.
 * @param rnnz_fifo_adj_total_e, rnnz_fifo_adj_total_s
 *                                [out] Total non-zeros, for the E1 / S1 writers (GAT layers only).
 * @param rowPtr_adj, columnIndex_adj, values_adj
 *                                COO adjacency matrix in DDR.
 * @param B_index                 Index of the layer being processed.
 */
void reada2_coo(int nnz_adj, int beta_qu, int f_align, float quantization_scale_adj, ap_uint<1> model[5][8], int M,
                int first_row, int row_count, hls::stream<ATYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                hls::stream<int> &rnnz_fifo_adj_total_e, hls::stream<int> &rnnz_fifo_adj_total_s,
                hls::stream<int> &rnnz_fifo_adj, int *rowPtr_adj, int *columnIndex_adj, INTYPE *values_adj, int B_index)
{
    // feature sparse matrix

    // Decode the layer instruction
    bool gemm_mode;

    gemm_mode = model[B_index][0];

    bool linear_mode;

    linear_mode = model[B_index][6];

    bool gat_mode;

    gat_mode = model[B_index][5];

    bool sage_mode;

    sage_mode = model[B_index][7];

    // Number of values (non-zeros, or dense elements) to read for this block
    int last_index_adj;

    // gemm_mode 0 (sparse): position the pointers at the first non-zero of row first_row
    // gemm_mode 1 (dense) : position the value pointer at row first_row (M values per row)
    if (gemm_mode == 0)
    {
        columnIndex_adj += rowPtr_adj[first_row];
        values_adj += rowPtr_adj[first_row];
        rowPtr_adj += first_row;
        last_index_adj = nnz_adj;
    }
    else
    {
        values_adj += first_row * M;
        last_index_adj = row_count * M;
    }

    // GAT layers only: total non-zeros, used by the E1 and S1 writers
    if (gat_mode == 1)
    {
        rnnz_fifo_adj_total_e << nnz_adj;
        rnnz_fifo_adj_total_s << nnz_adj;
    }

    // rnnz per row -> rnnz_fifo_adj
    readptr_coo_adj(nnz_adj, sage_mode, linear_mode, gemm_mode, row_count, M, rowPtr_adj, rnnz_fifo_adj);

    // values + columns -> A_fifo_adj / col_indices_fifo_adj
    readval_coo_adj(beta_qu, f_align, quantization_scale_adj, sage_mode, linear_mode, gemm_mode, M, last_index_adj,
                    A_fifo_adj, col_indices_fifo_adj, values_adj, columnIndex_adj);
}

// CHECK THIS A_FIFO ITYPE should be ATYPE

// ----------------------------------------------------------------------------
// Read a COO adjacency matrix, ITYPE values (used when GAT is disabled).
// ----------------------------------------------------------------------------
/**
 * @brief  Read a COO adjacency matrix with ITYPE values (builds without GAT).
 *
 * Same interface as reada2_coo, without the E1 / S1 total streams. The output
 * streams connect directly to loop_adj.
 */
void reada22_coo(int nnz_adj, int beta_qu, int f_align, float quantization_scale_adj, ap_uint<1> model[5][8], int M,
                 int first_row, int row_count, hls::stream<ITYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                 hls::stream<int> &rnnz_fifo_adj, int *rowPtr_adj, int *columnIndex_adj, INTYPE *values_adj,
                 int B_index)
{
    // Number of values (non-zeros, or dense elements) to read for this block
    int last_index_adj;
    // Decode the layer instruction
    bool gemm_mode;

    gemm_mode = model[B_index][0];

    bool linear_mode;

    linear_mode = model[B_index][6];

    bool sage_mode;

    sage_mode = model[B_index][7];

    // gemm_mode 0 (sparse): position the pointers at the first non-zero of row first_row
    // gemm_mode 1 (dense) : position the value pointer at row first_row (M values per row)
    if (gemm_mode == 0)
    {
        columnIndex_adj += rowPtr_adj[first_row];
        values_adj += rowPtr_adj[first_row];
        rowPtr_adj += first_row;
        last_index_adj = nnz_adj;
    }
    else
    {
        values_adj += first_row * M;
        last_index_adj = row_count * M;
    }

    // feature sparse matrix

    // adjacency sparse matrix

    // rnnz per row -> rnnz_fifo_adj
    readptr_coo_adj(nnz_adj, sage_mode, linear_mode, gemm_mode, row_count, M, rowPtr_adj, rnnz_fifo_adj);
    // values + columns -> A_fifo_adj / col_indices_fifo_adj
    readval_coo_adj2(beta_qu, f_align, quantization_scale_adj, sage_mode, linear_mode, gemm_mode, M, last_index_adj,
                     A_fifo_adj, col_indices_fifo_adj, values_adj, columnIndex_adj);
}

// ----------------------------------------------------------------------------
// Read a CSR adjacency block, ITYPE values (used when GAT is disabled).
// ----------------------------------------------------------------------------
/**
 * @brief  Read a block of a CSR adjacency matrix with ITYPE values (builds without GAT).
 *
 * Same interface as reada2_csr, without the E1 / S1 total streams. The output
 * streams connect directly to loop_adj.
 */
void reada22_csr(int beta_qu, int f_align, float quantization_scale_adj, bool gemm_mode, int M, int first_row,
                 int row_count, hls::stream<ITYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                 hls::stream<int> &rnnz_fifo_adj, int *rowPtr_adj, int *columnIndex_adj, INTYPE *values_adj)
{
    // feature sparse matrix

    // Number of values (non-zeros, or dense elements) to read for this block
    int last_index_adj;

    // gemm_mode 0 (sparse): position the pointers at the first non-zero of row first_row
    // gemm_mode 1 (dense) : position the value pointer at row first_row (M values per row)
    if (gemm_mode == 0)
    {
        last_index_adj = rowPtr_adj[first_row + row_count] - rowPtr_adj[first_row];
        columnIndex_adj += rowPtr_adj[first_row];
        values_adj += rowPtr_adj[first_row];
        rowPtr_adj += first_row;
    }
    else
    {
        last_index_adj = row_count * M;
        values_adj += first_row * M;
    }

    // feature sparse matrix

    // adjacency sparse matrix

    // rnnz per row -> rnnz_fifo_adj
    readptr_csr_adj(gemm_mode, row_count, M, rowPtr_adj, rnnz_fifo_adj);
    // values + columns -> A_fifo_adj / col_indices_fifo_adj
    readval_csr_adj2(beta_qu, f_align, quantization_scale_adj, gemm_mode, M, last_index_adj, A_fifo_adj,
                     col_indices_fifo_adj, values_adj, columnIndex_adj);
}


// ============================================================================
// Part 2: row-pointer readers (readptr_*, read_ptr*, proc_ptr*, read_dataflow*)
// (formerly read_pointers.cpp)
// ============================================================================


// Row pointer readers.
//
// The compute units need to know how many non-zeros each matrix row has
// (called "rnnz" = row non-zeros). These functions produce that number for
// every row and push it into an rnnz FIFO.
//
// COO format (COO_MODE = 1, the default):
//   rowPtr holds the ROW INDEX of every non-zero, e.g.  0 0 0 1 1 3 ...
//   proc_ptr / proc_ptr2 count how many times the same row index repeats
//   -> rnnz = 3, 2, 1, ...   (note: rows with no non-zeros produce no count)
// CSR format:
//   rowPtr holds the start offset of each row, so rnnz = rowPtr[i+1] - rowPtr[i].
// gemm_mode = 1 (dense matrix): every row has exactly M values, so rnnz = M.
//
// gcn_path = !(linear_mode ^ sage_mode) is true for a normal GCN/GAT layer
// (linear=0, sage=0) and for a SAGE layer (linear=1, sage=1). It is false for a
// linear-only layer, in which case the GNN path receives no data.

/*
 * Row-length (rnnz) generators for the sparse input matrices of the SGRACE accelerator.
 *
 * Call structure:
 *   readptr_coo_fea  -> read_dataflow2 -> { read_ptr  -> proc_ptr2 }   (features, COO)
 *   readptr_coo_adj  -> read_dataflow  -> { read_ptr2 -> proc_ptr  }   (adjacency, COO)
 *   readptr_csr_adj                                                    (adjacency, CSR)
 *   readptr_csr_fea                                                    (features, CSR, unused)
 *
 * In the COO path the DDR read (read_ptr*) and the counting (proc_ptr*) are
 * separate dataflow processes connected by index_fifo, so the memory reads
 * and the comparison logic overlap.
 *
 * Requirements on the COO row-index array:
 *   - row indices must be sorted (non-zeros of a row are contiguous);
 *   - the DDR array must hold nnz + 1 entries, since nnz + 1 indices are read.
 */


// ----------------------------------------------------------------------------
// CSR feature matrix: rnnz = rowPtr[i+1] - rowPtr[i]. Not called at the moment.
// ----------------------------------------------------------------------------
/**
 * @brief  Row lengths of a CSR feature matrix (not used).
 *
 * @param gemm_mode  0 = sparse (CSR), 1 = dense.
 * @param N          Number of rows.
 * @param M          Number of columns (dense mode).
 * @param rowPtr     CSR row-offset array (N + 1 entries).
 * @param rnnz_fifo  [out] Number of non-zeros in each row.
 */
void readptr_csr_fea(bool gemm_mode, int N, int M, int *rowPtr, hls::stream<int> &rnnz_fifo)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off
    int rnnz, current_index, next_index;

    // Start offset of the first row of the block
    current_index = rowPtr[0];

    // Sparse (CSR): row length = difference of consecutive row offsets
    if (gemm_mode == 0)
    {
        LOOP_A_INDEX_SPMM1: for (int A_index = 0; A_index < N; A_index++)
        {
            #pragma HLS PIPELINE
            next_index = rowPtr[A_index + 1];
            rnnz = next_index - current_index;
            current_index = next_index;
            rnnz_fifo << rnnz;
        }
    }
    else
    {
        // Dense: every row has exactly M values
        LOOP_A_INDEX_SPMM2: for (int A_index = 0; A_index < N; A_index++)
        {
            #pragma HLS PIPELINE
            rnnz = M;
            rnnz_fifo << rnnz;
        }
    } // end else
}

// ----------------------------------------------------------------------------
// Read nnz+1 row indices from DDR and push them into index_fifo (adjacency).
// ----------------------------------------------------------------------------
/**
 * @brief  Stream the COO row indices of the adjacency matrix from DDR.
 *
 * @param nnz_fea     Number of non-zeros (nnz + 1 indices are read).
 * @param rowPtr      COO row-index array in DDR.
 * @param index_fifo  [out] Row index of every non-zero.
 */
void read_ptr2(int nnz_fea, int *rowPtr, hls::stream<int> &index_fifo)
{
    int next_index1;
    // ADJ dataflow
    LOOP_A_INDEX0: for (int A_index = 0; A_index < nnz_fea + 1; A_index++)
    {
        #pragma HLS PIPELINE
        next_index1 = rowPtr[A_index];
        index_fifo << next_index1;
    }
}

// ----------------------------------------------------------------------------
// Read nnz+1 row indices from DDR into index_fifo (features). Nothing to do in stream mode.
// ----------------------------------------------------------------------------
/**
 * @brief  Stream the COO row indices of the feature matrix from DDR.
 *
 * @param stream_mode 1 = indices arrive over AXI-Stream instead (no DDR read).
 * @param nnz_fea     Number of non-zeros (nnz + 1 indices are read).
 * @param rowPtr      COO row-index array in DDR.
 * @param index_fifo  [out] Row index of every non-zero.
 */
void read_ptr(bool stream_mode, int nnz_fea, int *rowPtr, hls::stream<int> &index_fifo)
{
    int next_index1;
    // FEA dataflow
    if (stream_mode == 0)
    {
        LOOP_A_INDEX0: for (int A_index = 0; A_index < nnz_fea + 1; A_index++)
        {
            #pragma HLS PIPELINE
            next_index1 = rowPtr[A_index];
            index_fifo << next_index1;
        }
    }
}

// ----------------------------------------------------------------------------
// Count how many consecutive non-zeros share the same row index -> rnnz per row (adjacency).
// ----------------------------------------------------------------------------
/**
 * @brief  Convert a sorted stream of COO row indices into row lengths (adjacency).
 *
 * @param nnz_fea     Number of non-zeros.
 * @param index_fifo  Row index of every non-zero (nnz + 1 entries).
 * @param rnnz_fifo   [out] Number of non-zeros in each non-empty row.
 */
void proc_ptr(int nnz_fea, hls::stream<int> &index_fifo, hls::stream<int> &rnnz_fifo)
{
    int next_index2;
    int rnnz = 0;
    int current_index;
    int B_index = 0;
    int first_read = 1;

    // first non-zero starts the first row
    current_index = index_fifo.read();
    rnnz++;

    // Each change of row index closes the current row and emits its count
    LOOP_A_INDEX1: while (B_index < nnz_fea - 1)
    {
        #pragma HLS PIPELINE
        next_index2 = index_fifo.read();
        B_index++;
        if (next_index2 == current_index)
        {
            rnnz++;
        }
        else
        {
            rnnz_fifo << rnnz;
            current_index = next_index2;
            rnnz = 1;
        }
    }

    // count of the last row
    rnnz_fifo << rnnz;

    // read the extra (nnz+1)-th index so the FIFO is empty at the end
    next_index2 = index_fifo.read();
}

// ----------------------------------------------------------------------------
// Same as proc_ptr for the feature matrix. Row indices come from index_fifo (DDR)
// or from the rowPtrs AXI stream (stream_mode = 1). The count is sent to the GNN path
// (rnnz_fifo) and/or to the linear path (rnnz_fifo_sage).
// ----------------------------------------------------------------------------
/**
 * @brief  Convert a sorted stream of COO row indices into row lengths (features).
 *
 * @param gcn_path       1 = send the row lengths to the GNN path.
 * @param linear_mode    1 = send the row lengths to the linear path.
 * @param stream_mode    0 = indices from index_fifo (DDR), 1 = from rowPtrs (AXI-Stream).
 * @param nnz_fea        Number of non-zeros (DDR mode only).
 * @param index_fifo     Row indices read from DDR (nnz + 1 entries).
 * @param rowPtrs        Row indices over AXI-Stream; the last word has last = 1.
 * @param rnnz_fifo      [out] Row lengths for the GNN path.
 * @param rnnz_fifo_sage [out] Row lengths for the linear path.
 */
void proc_ptr2(bool gcn_path, bool linear_mode, bool stream_mode, int nnz_fea, hls::stream<int> &index_fifo,
               hls::stream<ASTYPE> &rowPtrs, hls::stream<int> &rnnz_fifo, hls::stream<int> &rnnz_fifo_sage)
{
    int next_index2;
    int rnnz = 0;
    int current_index;
    ASTYPE temp;
    int B_index = 0;
    int first_read = 1;

    // row indices come from DDR (via index_fifo)
    if (stream_mode == 0)
    {
        current_index = index_fifo.read();
        rnnz++;
        // Each change of row index closes the current row and emits its count
        LOOP_A_INDEX1: while (B_index < nnz_fea - 1)
        {
            #pragma HLS PIPELINE
            next_index2 = index_fifo.read();
            B_index++;
            if (next_index2 == current_index)
            {
                rnnz++;
            }
            else
            {
                // Send the count to each active path
                if (gcn_path == 1)
                    rnnz_fifo << rnnz;

                #if (LINEAR_ENABLE == 1)
                if (linear_mode == 1)
                    rnnz_fifo_sage << rnnz;
                #endif

                current_index = next_index2;
                rnnz = 1;
            }
        }

        // count of the last row
        if (gcn_path == 1)
            rnnz_fifo << rnnz;

        #if (LINEAR_ENABLE == 1)
        if (linear_mode == 1)
            rnnz_fifo_sage << rnnz;
        #endif
        // read the extra (nnz+1)-th index so the FIFO is empty at the end
        next_index2 = index_fifo.read();
    }
    else // stream mode on
    {
        // row indices come from the AXI stream, until last = 1
        temp = rowPtrs.read();
        rnnz = 1;
        current_index = temp.data;

        // A stream whose first word already has last = 1 contains a single non-zero
        if (temp.last != 1)
        {
            LOOP_A_INDEX2: do
            {
                #pragma HLS PIPELINE
                temp = rowPtrs.read();
                next_index2 = temp.data;
                if (next_index2 == current_index)
                {
                    rnnz++;
                }
                else
                {
                    // Send the count to each active path
                    if (gcn_path == 1)
                        rnnz_fifo << rnnz;

                    #if (LINEAR_ENABLE == 1)
                    if (linear_mode == 1)
                        rnnz_fifo_sage << rnnz;
                    #endif

                    current_index = next_index2;
                    rnnz = 1;
                }
            } while (temp.last != 1);
        }

        // count of the last row
        if (gcn_path == 1)
            rnnz_fifo << rnnz;

        #if (LINEAR_ENABLE == 1)
        if (linear_mode == 1)
            rnnz_fifo_sage << rnnz;
        #endif
    }
}

// ----------------------------------------------------------------------------
// Dataflow: read_ptr -> proc_ptr2 (feature row pointers).
// ----------------------------------------------------------------------------
/**
 * @brief  Dataflow region pairing the feature row-index reader and counter.
 */
void read_dataflow2(bool gcn_path, bool linear_mode, bool stream_mode, int nnz_fea, int *rowPtr,
                    hls::stream<ASTYPE> &rowPtrs, hls::stream<int> &rnnz_fifo, hls::stream<int> &rnnz_fifo_sage)
{
    // Row indices from the DDR reader to the counter
    hls::stream<int> index_fifo("index fifo");
    #pragma HLS STREAM variable= index_fifo depth=FIFO_DEPTH

    // FEA READDATAFLOW

    #pragma HLS DATAFLOW
    read_ptr(stream_mode, nnz_fea, rowPtr, index_fifo);
    proc_ptr2(gcn_path, linear_mode, stream_mode, nnz_fea, index_fifo, rowPtrs, rnnz_fifo, rnnz_fifo_sage);
}

// ----------------------------------------------------------------------------
// Dataflow: read_ptr2 -> proc_ptr (adjacency row pointers).
// ----------------------------------------------------------------------------
/**
 * @brief  Dataflow region pairing the adjacency row-index reader and counter.
 */
void read_dataflow(int nnz_fea, int *rowPtr, hls::stream<int> &rnnz_fifo)
{
    // Row indices from the DDR reader to the counter
    hls::stream<int> index_fifo("index fifo");
    #pragma HLS STREAM variable= index_fifo depth=FIFO_DEPTH

    // ADJ READDATAFLOW

    #pragma HLS DATAFLOW
    read_ptr2(nnz_fea, rowPtr, index_fifo);
    proc_ptr(nnz_fea, index_fifo, rnnz_fifo);
}

// ----------------------------------------------------------------------------
// Produce rnnz per row for the feature matrix. Sparse: count row indices.
// Dense (gemm_mode = 1): every row has M values.
// ----------------------------------------------------------------------------
/**
 * @brief  Generate the row lengths of the feature matrix of one layer.
 *
 * @param nnz_fea        Number of non-zeros (sparse mode).
 * @param sage_mode, linear_mode  Layer type, used to select the destination path(s).
 * @param stream_mode    1 = row indices arrive over AXI-Stream.
 * @param gemm_mode      0 = sparse (COO), 1 = dense.
 * @param N              Number of rows (dense mode).
 * @param M              Number of columns; every row has M values in dense mode.
 * @param rowPtr         COO row-index array in DDR.
 * @param rowPtrs        COO row indices over AXI-Stream.
 * @param rnnz_fifo      [out] Row lengths for the GNN path.
 * @param rnnz_fifo_sage [out] Row lengths for the linear path.
 */
void readptr_coo_fea(int nnz_fea, bool sage_mode, bool linear_mode, bool stream_mode, bool gemm_mode, int N, int M,
                     int *rowPtr, hls::stream<ASTYPE> &rowPtrs, hls::stream<int> &rnnz_fifo,
                     hls::stream<int> &rnnz_fifo_sage)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off

    // The GNN path is active for GNN/GAT layers and SAGE layers
    bool gcn_path = !(linear_mode ^ sage_mode);

    if (gemm_mode == 0)
    {
        read_dataflow2(gcn_path, linear_mode, stream_mode, nnz_fea, rowPtr, rowPtrs, rnnz_fifo, rnnz_fifo_sage);
    }
    else
    {
        // Dense: every row has exactly M values
        int rnnz;
        LOOP_A_INDEX2: for (int A_index = 0; A_index < N; A_index++)
        {
            #pragma HLS PIPELINE
            rnnz = M;

            // Send the count to each active path
            if (gcn_path == 1)
                rnnz_fifo << rnnz;

            #if (LINEAR_ENABLE == 1)
            if (linear_mode == 1)
                rnnz_fifo_sage << rnnz;
            #endif
        }
    } // end else
}

// ----------------------------------------------------------------------------
// Produce rnnz per row for a CSR adjacency matrix (or M per row if dense).
// ----------------------------------------------------------------------------
/**
 * @brief  Generate the row lengths of a CSR adjacency matrix.
 *
 * @param gemm_mode  0 = sparse (CSR), 1 = dense.
 * @param N          Number of rows.
 * @param M          Number of columns (dense mode).
 * @param rowPtr     CSR row-offset array, already advanced to the first row of the block.
 * @param rnnz_fifo  [out] Number of non-zeros in each row.
 */
void readptr_csr_adj(bool gemm_mode, int N, int M, int *rowPtr, hls::stream<int> &rnnz_fifo)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off
    int rnnz, current_index, next_index;

    // Start offset of the first row of the block
    current_index = rowPtr[0];

    // Sparse (CSR): row length = difference of consecutive row offsets
    if (gemm_mode == 0)
    {
        LOOP_A_INDEX_SPMM1: for (int A_index = 0; A_index < N; A_index++)
        {
            next_index = rowPtr[A_index + 1];
            rnnz = next_index - current_index;
            current_index = next_index;
            rnnz_fifo << rnnz;
        }
    }
    else
    {
        // Dense: every row has exactly M values
        LOOP_A_INDEX_SPMM2: for (int A_index = 0; A_index < N; A_index++)
        {
            #pragma HLS PIPELINE
            rnnz = M;
            rnnz_fifo << rnnz;
        }
    } // end else
}

// ----------------------------------------------------------------------------
// Produce rnnz per row for a COO adjacency matrix (or M per row if dense).
// Only on the GNN path.
// ----------------------------------------------------------------------------
/**
 * @brief  Generate the row lengths of a COO adjacency matrix.
 *
 * @param nnz_adj    Number of non-zeros (sparse mode).
 * @param sage_mode, linear_mode  Layer type; nothing is produced for pure linear layers.
 * @param gemm_mode  0 = sparse (COO), 1 = dense.
 * @param N          Number of rows (dense mode).
 * @param M          Number of columns; every row has M values in dense mode.
 * @param rowPtr     COO row-index array in DDR.
 * @param rnnz_fifo  [out] Number of non-zeros in each row.
 */
void readptr_coo_adj(int nnz_adj, bool sage_mode, bool linear_mode, bool gemm_mode, int N, int M, int *rowPtr,
                     hls::stream<int> &rnnz_fifo)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off

    // The GNN path is active for GNN/GAT layers and SAGE layers
    bool gcn_path = !(linear_mode ^ sage_mode);

    // Pure linear layers do not use the adjacency matrix
    if (gcn_path == 1)
    {
        if (gemm_mode == 0)
        {
            read_dataflow(nnz_adj, rowPtr, rnnz_fifo);
        }
        else
        {
            // Dense: every row has exactly M values
            int rnnz;
            LOOP_A_INDEX2: for (int A_index = 0; A_index < N; A_index++)
            {
                #pragma HLS PIPELINE
                rnnz = M;

                rnnz_fifo << rnnz;
            }
        } // end else
    } // end linear
}


// ============================================================================
// Part 3: value / column-index readers (readval_*)
// (formerly read_values.cpp)
// ============================================================================


// Value / column-index readers.
//
// These functions read the non-zero values and their column indices of the
// sparse matrices from DDR (or from an AXI stream), quantize each value and
// push (value, column) pairs into FIFOs for the compute units.
//
//   readval_csr_adj / readval_coo_adj   : adjacency -> ATYPE FIFO (attention path)
//   readval_csr_adj2 / readval_coo_adj2 : adjacency -> ITYPE FIFO (no-attention path)
//   readval_coo_fea                     : features  -> FTYPE FIFO (GNN path)
//                                         and LTYPE FIFO (linear path)
// In gemm_mode (dense matrix) there is no column-index array: the column is
// generated with a counter c = 0..ccount-1 that wraps around for every row.

/*
 * Value and column-index readers for the input matrices of the SGRACE accelerator.
 *
 * Each reader streams last_index entries of a matrix, quantises every value
 * and emits matching (value, column) pairs. The row structure is supplied
 * separately by the pointer readers (Part 2 of this file).
 *
 * Column generation:
 *   - gemm_mode = 0 (sparse): column index read from the columnIndex array;
 *   - gemm_mode = 1 (dense) : column index produced by a counter that runs
 *                             0 .. ccount-1 and wraps at the end of each row.
 *
 * Quantisation is enabled per operand at build time (INT_QUANT_A for the
 * adjacency matrix, INT_QUANT_F for the features); otherwise the value is
 * passed through with a type conversion only.
 *
 * Note: in the adjacency readers the parameter named quantization_scale_fea
 * receives the adjacency scale (quantization_scale_adj at the call site).
 */


// ----------------------------------------------------------------------------
// Read last_index adjacency values + columns, quantize to ATYPE, push to the FIFOs.
// ----------------------------------------------------------------------------
/**
 * @brief  Read the values and columns of a CSR (or dense) adjacency block, ATYPE output.
 *
 * @param beta_qu, f_align        Quantisation range and alignment.
 * @param quantization_scale_fea  Adjacency quantisation scale.
 * @param gemm_mode               0 = sparse, 1 = dense.
 * @param ccount                  Number of columns per row (dense mode).
 * @param last_index              Number of entries to read.
 * @param A_fifo                  [out] Quantised values.
 * @param col_indices_fifo        [out] Column index of each value.
 * @param values, columnIndex     Value and column-index arrays in DDR.
 */
void readval_csr_adj(int beta_qu, int f_align, float quantization_scale_fea, bool gemm_mode, int ccount, int last_index,
                     hls::stream<ATYPE> &A_fifo, hls::stream<int> &col_indices_fifo, INTYPE *values, int *columnIndex)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off
    // gemm_mode 0 (sparse): column index read from columnIndex
    // gemm_mode 1 (dense) : column index generated by a wrapping counter
    if (gemm_mode == 0)
    {
        LOOP_J_SPMM: for (int j = 0; j < last_index; j++)
        {
            #pragma HLS PIPELINE

            INTYPE value_temp;
            ATYPE value_temp2;
            value_temp = (INTYPE)values[j];

            // Quantise to the adjacency format (or pass through)
            #if (INT_QUANT_A == 1)
            quanta(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu);
            #else
            value_temp2 = value_temp;
            #endif

            A_fifo << value_temp2;
            col_indices_fifo << columnIndex[j];
        }
    }
    else
    {
        int c = 0;
        LOOP_J_SPMM2: for (int j = 0; j < last_index; j++)
        {
            #pragma HLS PIPELINE

            INTYPE value_temp;
            ATYPE value_temp2;

            value_temp = (INTYPE)values[j];

            // Quantise to the adjacency format (or pass through)
            #if (INT_QUANT_A == 1)
            quanta(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu);
            #else
            value_temp2 = value_temp;
            #endif

            A_fifo << value_temp2;
            col_indices_fifo << c;
            // Advance the column counter, wrapping at the end of each row
            if (c == (ccount - 1)) // column count
                c = 0;
            else
                c++;
        }
    }
}

// ----------------------------------------------------------------------------
// Same as readval_csr_adj for COO input. Only on the GNN path.
// ----------------------------------------------------------------------------
/**
 * @brief  Read the values and columns of a COO (or dense) adjacency matrix, ATYPE output.
 *
 * Same as readval_csr_adj; additionally skips pure linear layers, which do
 * not use the adjacency matrix.
 *
 * @param sage_mode, linear_mode  Layer type, used to derive the GNN-path enable.
 */
void readval_coo_adj(int beta_qu, int f_align, float quantization_scale_fea, bool sage_mode, bool linear_mode,
                     bool gemm_mode, int ccount, int last_index, hls::stream<ATYPE> &A_fifo,
                     hls::stream<int> &col_indices_fifo, INTYPE *values, int *columnIndex)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off

    // Pure linear layers do not use the adjacency matrix
    bool cgn_path = !(linear_mode ^ sage_mode);

    if (cgn_path == 1)
    {
        // gemm_mode 0 (sparse): column index read from columnIndex
        // gemm_mode 1 (dense) : column index generated by a wrapping counter
        if (gemm_mode == 0)
        {
            LOOP_J_SPMM: for (int j = 0; j < last_index; j++)
            {
                #pragma HLS PIPELINE

                INTYPE value_temp;
                ATYPE value_temp2;
                value_temp = (INTYPE)values[j];

                // Quantise to the adjacency format (or pass through)
                #if (INT_QUANT_A == 1)
                quanta(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu);
                #else
                value_temp2 = value_temp;
                #endif

                A_fifo << value_temp2;
                col_indices_fifo << columnIndex[j];
            }
        }
        else
        {
            int c = 0;
            LOOP_J_SPMM2: for (int j = 0; j < last_index; j++)
            {
                #pragma HLS PIPELINE

                INTYPE value_temp;
                ATYPE value_temp2;

                value_temp = (INTYPE)values[j];

                // Quantise to the adjacency format (or pass through)
                #if (INT_QUANT_A == 1)
                quanta(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu);
                #else
                value_temp2 = value_temp;
                #endif

                A_fifo << value_temp2;
                col_indices_fifo << c;
                // Advance the column counter, wrapping at the end of each row
                if (c == (ccount - 1)) // column count
                    c = 0;
                else
                    c++;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Same as readval_csr_adj, but the output FIFO is ITYPE (GAT disabled path).
// ----------------------------------------------------------------------------
/**
 * @brief  CSR adjacency reader with ITYPE output (builds without GAT).
 *
 * Same interface and behaviour as readval_csr_adj; the quantised value is
 * widened to ITYPE so the stream connects directly to loop_adj.
 */
void readval_csr_adj2(int beta_qu, int f_align, float quantization_scale_fea, bool gemm_mode, int ccount,
                      int last_index, hls::stream<ITYPE> &A_fifo, hls::stream<int> &col_indices_fifo, INTYPE *values,
                      int *columnIndex)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off
    // gemm_mode 0 (sparse): column index read from columnIndex
    // gemm_mode 1 (dense) : column index generated by a wrapping counter
    if (gemm_mode == 0)
    {
        LOOP_J_SPMM: for (int j = 0; j < last_index; j++)
        {
            #pragma HLS PIPELINE

            INTYPE value_temp;
            ATYPE value_temp2;
            value_temp = (INTYPE)values[j];

            // Quantise to the adjacency format (or pass through)
            #if (INT_QUANT_A == 1)
            quanta(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu);
            #else
            value_temp2 = value_temp;
            #endif

            // Widen to ITYPE for the no-attention path
            A_fifo << (ITYPE)value_temp2;
            col_indices_fifo << columnIndex[j];
        }
    }
    else
    {
        int c = 0;
        LOOP_J_SPMM2: for (int j = 0; j < last_index; j++)
        {
            #pragma HLS PIPELINE

            INTYPE value_temp;
            ATYPE value_temp2;
            value_temp = (INTYPE)values[j];

            // Quantise to the adjacency format (or pass through)
            #if (INT_QUANT_A == 1)
            quanta(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu);
            #else
            value_temp2 = value_temp;
            #endif

            // Widen to ITYPE for the no-attention path
            A_fifo << (ITYPE)value_temp2;
            col_indices_fifo << c;
            // Advance the column counter, wrapping at the end of each row
            if (c == (ccount - 1)) // column count
                c = 0;
            else
                c++;
        }
    }
}

// ----------------------------------------------------------------------------
// Same as readval_coo_adj, but the output FIFO is ITYPE (GAT disabled path).
// ----------------------------------------------------------------------------
/**
 * @brief  COO adjacency reader with ITYPE output (builds without GAT).
 *
 * Same interface and behaviour as readval_coo_adj; the quantised value is
 * widened to ITYPE so the stream connects directly to loop_adj.
 */
void readval_coo_adj2(int beta_qu, int f_align, float quantization_scale_fea, bool sage_mode, bool linear_mode,
                      bool gemm_mode, int ccount, int last_index, hls::stream<ITYPE> &A_fifo,
                      hls::stream<int> &col_indices_fifo, INTYPE *values, int *columnIndex)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off

    // Pure linear layers do not use the adjacency matrix
    bool cgn_path = !(linear_mode ^ sage_mode);

    if (cgn_path == 1)
    {
        // gemm_mode 0 (sparse): column index read from columnIndex
        // gemm_mode 1 (dense) : column index generated by a wrapping counter
        if (gemm_mode == 0)
        {
            LOOP_J_SPMM: for (int j = 0; j < last_index; j++)
            {
                #pragma HLS PIPELINE

                INTYPE value_temp;
                ATYPE value_temp2;
                value_temp = (INTYPE)values[j];

                // Quantise to the adjacency format (or pass through)
                #if (INT_QUANT == 1)
                quanta(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu);
                #else
                value_temp2 = value_temp;
                #endif

                // Widen to ITYPE for the no-attention path
                A_fifo << (ITYPE)value_temp2;
                col_indices_fifo << columnIndex[j];
            }
        }
        else
        {
            int c = 0;
            LOOP_J_SPMM2: for (int j = 0; j < last_index; j++)
            {
                #pragma HLS PIPELINE

                INTYPE value_temp;
                ATYPE value_temp2;
                value_temp = (INTYPE)values[j];

                // Quantise to the adjacency format (or pass through)
                #if (INT_QUANT_A == 1)
                quanta(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu);
                #else
                value_temp2 = value_temp;
                #endif

                // Widen to ITYPE for the no-attention path
                A_fifo << (ITYPE)value_temp2;

                col_indices_fifo << c;

                // Advance the column counter, wrapping at the end of each row
                if (c == (ccount - 1)) // column count
                    c = 0;
                else
                    c++;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Read the feature values + columns (from DDR or from AXI streams), quantize them
// and push them to the GNN path FIFOs (FTYPE) and/or the linear path FIFOs (LTYPE).
// In stream mode the loop ends when the 'last' flag of the column stream is set.
// ----------------------------------------------------------------------------
/**
 * @brief  Read, quantise and distribute the feature values of one layer.
 *
 * Each value is quantised twice, for the GNN path (FTYPE, quantf) and for the
 * linear path (LTYPE, quantl), and sent to whichever paths are active.
 *
 * @param beta_qu, f_align        Quantisation range and alignment, GNN path.
 * @param beta_qul, f_alignl      Quantisation range and alignment, linear path.
 * @param quantization_scale_fea  Per-layer feature scales, GNN path.
 * @param quantization_scale_lin  Per-layer feature scales, linear path.
 * @param sage_mode, linear_mode  Layer type, used to select the destination path(s).
 * @param stream_mode             0 = read from DDR, 1 = read from AXI-Stream.
 * @param gemm_mode               0 = sparse, 1 = dense.
 * @param ccount                  Number of columns per row (dense mode).
 * @param last_index              Number of entries to read (not used in sparse stream
 *                                mode, which ends on the 'last' flag).
 * @param A_fifo, col_indices_fifo           [out] GNN-path value and column streams.
 * @param A_fifo_sage, col_indices_fifo_sage [out] Linear-path value and column streams.
 * @param values, columnIndex     Feature arrays in DDR.
 * @param valuess, columnIndex_feas  Feature values and columns over AXI-Stream
 *                                (32-bit words holding float bit patterns / integers).
 * @param B_index                 Index of the layer being processed.
 */
void readval_coo_fea(int beta_qu, int f_align, int beta_qul, int f_alignl, float quantization_scale_fea[5],
                     float quantization_scale_lin[5], bool sage_mode, bool linear_mode, bool stream_mode,
                     bool gemm_mode, int ccount, int last_index, hls::stream<FTYPE> &A_fifo,
                     hls::stream<int> &col_indices_fifo, hls::stream<LTYPE> &A_fifo_sage,
                     hls::stream<int> &col_indices_fifo_sage, INTYPE *values, hls::stream<ASTYPE> &valuess,
                     int *columnIndex, hls::stream<ASTYPE> &columnIndex_feas, int B_index)
{
    // Keep this function as a separate hardware module (not inlined into the caller)
    #pragma HLS inline off

    // C-simulation trace (ignored by synthesis)
    std::cout << "gemm mode " << gemm_mode << std::endl;
    std::cout << "stream mode " << stream_mode << std::endl;
    std::cout << "read count " << last_index << std::endl;

    // The GNN path is active for GNN/GAT layers and SAGE layers
    bool gcn_path = !(linear_mode ^ sage_mode);

    if (gemm_mode == 0)
    {
        // Union used to reinterpret a 32-bit stream word as a float
        fp_int C_float_int;

        // sparse features from AXI streams (value stream + column stream)
        if (stream_mode == 1)
        {
            bool last_index1;
            LOOP_J_SPMM11: do
            {
                #pragma HLS PIPELINE
                INTYPE value_temp;
                FTYPE value_temp2;
                LTYPE value_temp3;

                // Value word: bit pattern of a float
                ASTYPE temp = valuess.read();

                C_float_int.i = temp.data;

                value_temp = (INTYPE)C_float_int.f;

                // Column word: its 'last' flag marks the final non-zero of the matrix
                temp = columnIndex_feas.read();

                last_index1 = temp.last;

                int c = temp.data;

                // Quantise for both paths: FTYPE (GNN path) and LTYPE (linear path)
                #if (INT_QUANT_F == 1)
                quantf(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu, B_index);
                quantl(value_temp3, value_temp, quantization_scale_lin, f_alignl, beta_qul, B_index);
                #else
                value_temp2 = value_temp;
                value_temp3 = value_temp;
                #endif

                // Send to the GNN path
                if (gcn_path)
                {
                    A_fifo << value_temp2;

                    col_indices_fifo << c;
                }

                // Send to the linear path (linear and SAGE layers)
                #if (LINEAR_ENABLE == 1)

                if (linear_mode)
                {
                    col_indices_fifo_sage << c;
                    A_fifo_sage << value_temp3;
                }
                #endif

            } while (last_index1 == 0);
        }
        else
        {
            // sparse features from DDR arrays
            LOOP_J_SPMM12: for (int j = 0; j < last_index; j++)
            {
                #pragma HLS PIPELINE
                INTYPE value_temp;
                FTYPE value_temp2;
                LTYPE value_temp3;
                int col_temp;

                value_temp = (INTYPE)values[j];
                col_temp = columnIndex[j];

                // Quantise for both paths: FTYPE (GNN path) and LTYPE (linear path)
                #if (INT_QUANT_F == 1)
                quantf(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu, B_index);
                quantl(value_temp3, value_temp, quantization_scale_lin, f_alignl, beta_qul, B_index);
                #else
                value_temp2 = value_temp;
                value_temp3 = value_temp;
                #endif

                // Send to the GNN path
                if (gcn_path)
                {
                    A_fifo << value_temp2;
                    col_indices_fifo << col_temp;
                }

                // Send to the linear path (linear and SAGE layers)
                #if (LINEAR_ENABLE == 1)

                if (linear_mode)
                {
                    col_indices_fifo_sage << col_temp;
                    A_fifo_sage << value_temp3;
                }

                #endif
            }
        }
    }
    else // gemm mode
    {
        int c = 0;
        // Union used to reinterpret a 32-bit stream word as a float
        fp_int C_float_int;

        bool last_index1 = 0;

        // dense features from the AXI value stream
        if (stream_mode == 1)
        {
            LOOP_J_SPMM21: for (int j = 0; j < last_index; j++)
            {
                #pragma HLS PIPELINE
                INTYPE value_temp;
                FTYPE value_temp2;
                LTYPE value_temp3;

                ASTYPE temp = valuess.read();

                C_float_int.i = temp.data;

                value_temp = (INTYPE)C_float_int.f;

                // Recorded only: in dense mode the loop length is set by last_index
                last_index1 = temp.last;

                // Quantise for both paths: FTYPE (GNN path) and LTYPE (linear path)
                #if (INT_QUANT_F == 1)
                quantf(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu, B_index);
                quantl(value_temp3, value_temp, quantization_scale_lin, f_alignl, beta_qul, B_index);
                #else
                value_temp2 = value_temp;
                value_temp3 = value_temp;
                #endif

                // Send to the GNN path
                if (gcn_path)
                {
                    A_fifo << value_temp2;
                    col_indices_fifo << c;
                }

                // Send to the linear path (linear and SAGE layers)
                #if (LINEAR_ENABLE == 1)
                if (linear_mode)
                {
                    col_indices_fifo_sage << c;
                    A_fifo_sage << value_temp3;
                }
                #endif
                // Advance the column counter, wrapping at the end of each row
                if (c == (ccount - 1)) // column count
                    c = 0;
                else
                    c++;
            }
        }
        else
        {
            // dense features from DDR
            LOOP_J_SPMM22: for (int j = 0; j < last_index; j++)
            {
                #pragma HLS PIPELINE
                INTYPE value_temp;
                FTYPE value_temp2;
                LTYPE value_temp3;

                value_temp = (INTYPE)values[j];

                // Quantise for both paths: FTYPE (GNN path) and LTYPE (linear path)
                #if (INT_QUANT_F == 1)
                quantf(value_temp2, value_temp, quantization_scale_fea, f_align, beta_qu, B_index);
                quantl(value_temp3, value_temp, quantization_scale_lin, f_alignl, beta_qul, B_index);
                #else
                value_temp2 = value_temp;
                #endif

                // Send to the GNN path
                if (gcn_path)
                {
                    A_fifo << value_temp2;
                    col_indices_fifo << c;
                }

                // Send to the linear path (linear and SAGE layers)
                #if (LINEAR_ENABLE == 1)
                if (linear_mode)
                {
                    col_indices_fifo_sage << c;
                    A_fifo_sage << value_temp3;
                }
                #endif

                // Advance the column counter, wrapping at the end of each row
                if (c == (ccount - 1)) // column count
                    c = 0;
                else
                    c++;
            }
        }
    }
}


// ============================================================================
// Part 4: float-to-fixed quantisers (quanta, quantf, quantl, quantw, quantwl)
// (formerly quantization.cpp)
// ============================================================================


// Quantization helpers.
//
// The accelerator receives float values from DDR (features, adjacency, weights)
// and converts them into small fixed-point numbers before computing.
// Every function here follows the same 4 steps:
//   1. scale     : v = quantization_scale * x + zero_point
//   2. round     : v = round(v)
//   3. clip      : keep v inside the allowed integer range [alpha, beta]
//                  (beta comes from beta_qu, e.g. 255 for 8 bits)
//   4. normalize : shift right by (qbits - f_align - 1) so the integer becomes
//                  a fixed-point value with the wanted number of fraction bits
// f_align == 7 is used as a flag for a binary (1-bit) model: values become -1/+1.
//
//   quanta  -> adjacency values      (ATYPE)
//   quantf  -> feature values        (FTYPE,  GNN path)
//   quantl  -> feature values        (LTYPE,  linear path, uses qbitsl)
//   quantw  -> GNN weights           (BTYPE)
//   quantwl -> linear weights        (BLTYPE, uses qbitsl)

/*
 * Float-to-fixed-point quantisers used when loading operands from DDR.
 *
 * All quantisers implement the same affine scheme:
 *   q = clip( round( s * x + zero_point ), alpha, beta ) >> (bits - f_align - 1)
 * where s is the quantisation scale, zero_point is a build-time constant
 * (not a function argument), bits is qbits (GNN path) or qbitsl (linear path),
 * and the final right shift places the binary point so that f_align + 1
 * integer bits remain.
 *
 * Integer range [alpha, beta]:
 *   - SIGNED_MODE == 0 (quanta, quantf) : [0, beta_qu]
 *   - signed                            : [-(beta_qu >> 1), beta_qu >> 1]
 *
 * Binary operation:
 *   - Model binary mode (f_align == 7)  : weights and linear features are
 *     quantised by sign to -1 / +1; the normalisation then uses f_align = 6.
 *   - Device binary mode (qbits == 1)   : the hardware stores one bit per
 *     weight (1 = negative, 0 = positive), decoded to -0.5 / +0.5 by the
 *     DSP kernels.
 *
 * Common parameters:
 *   BW                  [out] Quantised value.
 *   B                   Input value read from DDR.
 *   quantization_scale  Scale s (per layer when passed as an array).
 *   f_align             Number of integer bits minus one (7 = binary model).
 *   beta_qu             Upper limit of the integer range (e.g. 255 for 8 bits).
 *   B_index             Layer index selecting the per-layer scale.
 */


// ----------------------------------------------------------------------------
// Quantize one adjacency value (float) to ATYPE. Single scale for the whole matrix.
// ----------------------------------------------------------------------------
/**
 * @brief  Quantise one adjacency value to ATYPE using a single matrix-wide scale.
 */
void quanta(ATYPE &BW, float B, float quantization_scale, int f_align, int beta_qu)
{
    // 1. scale
    float vfloat = quantization_scale * B + zero_point;
    float vround = hls::round(vfloat);

    // 2. round -> integer
    ITYPE vquant = ITYPE(vround);

    // allowed range: unsigned [0, beta_qu] or signed [-beta_qu/2, beta_qu/2]
    #if (SIGNED_MODE == 0)
    ITYPE ibeta_q = (ITYPE)beta_qu;
    ITYPE ialpha_q = (ITYPE)(0.0);
    #else
    ITYPE beta_q = ITYPE(beta_qu >> 1);
    ITYPE ibeta_q = (ITYPE)beta_q;
    ITYPE ialpha_q = -(ITYPE)beta_q;
    #endif

    // 3. clip to [ialpha_q, ibeta_q]
    // clippping
    if (vquant > ibeta_q)
        vquant = ibeta_q;
    else if (vquant < ialpha_q)
        vquant = ialpha_q;

    // 4. normalize: shift the integer into fixed-point format
    // A binary model uses the same normalisation as f_align == 6
    if (f_align == 7) // MODEL BINARY MODE
        f_align = 6;

    // 1-bit device: fixed one-bit shift
    #if (qbits == 1) // DEVICE BINARY MODE
    ITYPE vnorm = vquant >> (1);
    #else
    ITYPE vnorm = vquant >> (qbits - f_align - 1);
    #endif

    ATYPE fval = ATYPE(vnorm);

    BW = fval;
}

// ----------------------------------------------------------------------------
// Quantize one feature value to FTYPE (GNN path). The scale of layer B_index is used.
// ----------------------------------------------------------------------------
/**
 * @brief  Quantise one feature value to FTYPE (GNN path) using the scale of layer B_index.
 */
void quantf(FTYPE &BW, float B, float quantization_scale[5], int f_align, int beta_qu, int B_index)
{
    // 1. scale (per-layer scale)
    float vfloat = quantization_scale[B_index] * B + zero_point;
    // 2. round
    float vround = hls::round(vfloat);

    ITYPE vquant = ITYPE(vround);

    // allowed range: unsigned [0, beta_qu] or signed [-beta_qu/2, beta_qu/2]
    #if (SIGNED_MODE == 0)
    ITYPE ibeta_q = (ITYPE)beta_qu;
    ITYPE ialpha_q = (ITYPE)(0.0);
    #else
    ITYPE beta_q = ITYPE(beta_qu >> 1);
    ITYPE ibeta_q = (ITYPE)beta_q;
    ITYPE ialpha_q = -(ITYPE)beta_q;
    #endif

    // 3. clip to [ialpha_q, ibeta_q]
    // clippping
    if (vquant > ibeta_q)
        vquant = ibeta_q;
    else if (vquant < ialpha_q)
        vquant = ialpha_q;

    // 4. normalize: shift the integer into fixed-point format
    // (a binary model uses the same normalisation as f_align == 6)
    if (f_align == 7) // MODEL BINARY MODE
        f_align = 6;

    // 1-bit device: fixed one-bit shift
    #if (qbits == 1) // DEVICE BINARY MODE
    ITYPE vnorm = vquant >> (1);
    #else
    ITYPE vnorm = vquant >> (qbits - f_align - 1);
    #endif

    FTYPE fval = FTYPE(vnorm);

    BW = fval;
}

// ----------------------------------------------------------------------------
// Quantize one feature value to LTYPE (linear path, qbitsl bits, signed).
// ----------------------------------------------------------------------------
/**
 * @brief  Quantise one feature value to LTYPE (linear path, qbitsl bits, signed range).
 */
void quantl(LTYPE &BW, float B, float quantization_scale[5], int f_align, int beta_qu, int B_index)
{
    // 1. scale (per-layer scale)
    float vfloat = quantization_scale[B_index] * B + zero_point;

    float vround;

    ITYPE ibeta_q, ialpha_q, beta_q;

    // 2. round: sign quantisation to -1 / +1 for a binary model,
    //    otherwise round to nearest within the signed range [-beta_qu/2, beta_qu/2]
    if (f_align == 7)
    {
        ibeta_q = 1;
        ialpha_q = -1;
        if (vfloat < 0.0) // BINARY MODE
            vround = -1.0;
        else
            vround = 1.0;
    }
    else
    {
        beta_q = ITYPE(beta_qu >> 1);
        ibeta_q = (ITYPE)beta_q;
        ialpha_q = -(ITYPE)beta_q;
        vround = hls::round(vfloat);
    }

    ITYPE vquant = ITYPE(vround);

    // 3. clip to [ialpha_q, ibeta_q]
    // clippping
    if (vquant > ibeta_q)
        vquant = ibeta_q;
    else if (vquant < ialpha_q)
        vquant = ialpha_q;

    // 4. normalize with the linear-path width qbitsl
    if (f_align == 7) // BINARY MODE
        f_align = 6;
    ITYPE vnorm = vquant >> (qbitsl - f_align - 1);
    LTYPE lval = LTYPE(vnorm);

    BW = lval;
}

// ----------------------------------------------------------------------------
// Quantize one GNN weight to BTYPE (signed). Binary model (f_align == 7) gives -1/+1.
// ----------------------------------------------------------------------------
/**
 * @brief  Quantise one GNN weight to BTYPE (signed range, supports both binary modes).
 */
void quantw(BTYPE &BW, float B, float quantization_scale[5], int f_align, int beta_qu, int B_index)
{
    // 1. scale (per-layer scale)
    float vfloat = quantization_scale[B_index] * B + zero_point;

    float vround;

    ITYPE ibeta_q, ialpha_q, beta_q;

    // device built for 1 bit: store 1 for negative, 0 for positive
    #if (qbits == 1)
    ibeta_q = 1;
    ialpha_q = 0;
    if (vfloat < 0.0) // BINARY MODE
        vround = 1.0;
    else
        vround = 0.0;
    #else
    // 2. round: sign quantisation to -1 / +1 for a binary model,
    //    otherwise round to nearest within the signed range [-beta_qu/2, beta_qu/2]
    if (f_align == 7)
    {
        ibeta_q = 1;
        ialpha_q = -1;
        if (vfloat < 0.0) // BINARY MODE
            vround = -1.0;
        else
            vround = 1.0;
    }
    else
    {
        beta_q = ITYPE(beta_qu >> 1);
        ibeta_q = (ITYPE)beta_q;
        ialpha_q = -(ITYPE)beta_q;
        vround = hls::round(vfloat);
    }
    #endif

    ITYPE vquant = ITYPE(vround);

    // 3. clip to [ialpha_q, ibeta_q]
    // clippping
    if (vquant > ibeta_q)
        vquant = ibeta_q;
    else if (vquant < ialpha_q)
        vquant = ialpha_q;

    // 4. normalize: shift the integer into fixed-point format
    if (f_align == 7) // MODEL BINARY MODE
        f_align = 6;

    ITYPE vnorm = vquant >> (qbits - f_align - 1);

    BTYPE fval = BTYPE(vnorm);

    BW = fval;
}

// ----------------------------------------------------------------------------
// Quantize one linear weight to BLTYPE (signed, qbitsl bits).
// ----------------------------------------------------------------------------
/**
 * @brief  Quantise one linear-path weight to BLTYPE (signed range, qbitsl bits).
 */
void quantwl(BLTYPE &BW, float B, float quantization_scale[5], int f_align, int beta_qu, int B_index)
{
    // 1. scale (per-layer scale)
    float vfloat = quantization_scale[B_index] * B + zero_point;

    float vround;

    ITYPE ibeta_q, ialpha_q, beta_q;

    // 2. round: sign quantisation to -1 / +1 for a binary model,
    //    otherwise round to nearest within the signed range [-beta_qu/2, beta_qu/2]
    if (f_align == 7)
    {
        ibeta_q = 1;
        ialpha_q = -1;
        if (vfloat < 0.0) // BINARY MODE
            vround = -1.0;
        else
            vround = 1.0;
    }
    else
    {
        beta_q = ITYPE(beta_qu >> 1);
        ibeta_q = (ITYPE)beta_q;
        ialpha_q = -(ITYPE)beta_q;
        vround = hls::round(vfloat);
    }

    ITYPE vquant = ITYPE(vround);

    // 3. clip to [ialpha_q, ibeta_q]
    // clippping
    if (vquant > ibeta_q)
        vquant = ibeta_q;
    else if (vquant < ialpha_q)
        vquant = ialpha_q;

    // 4. normalize with the linear-path width qbitsl
    if (f_align == 7) // BINARY MODE
        f_align = 6;
    ITYPE vnorm = vquant >> (qbitsl - f_align - 1);
    BLTYPE fval = BLTYPE(vnorm);

    BW = fval;
}


// ============================================================================
// Part 5: output writers (writec, writeout, writes, writesx4, writec_transpose)
// (formerly write_output.cpp)
// ============================================================================


// Output writers.
//
// These functions take the results computed by the accelerator and send them
// out, either to a DDR array or to an AXI stream.
//
//   writec           : reads one row of results per FIFO lane, adds the linear
//                      (residual) result if linear_mode is on, de-quantizes with
//                      deq_factor and sends the values to the CS stream.
//   writeout         : takes the values from writec and writes them either to the
//                      AXI stream (stream_mode = 1, sparse COO output possible)
//                      or to the DDR array C (stream_mode = 0).
//   writes           : writes the attention values (E or S) of one thread to DDR.
//   writesx4         : same as writes for 4 threads (ADJ_THREADS == 4 builds).
//   writec_transpose : old transposed writer, not called anywhere at the moment.

/*
 * Output stage of the SGRACE accelerator: combination, dequantisation and write-back.
 *
 * Data flow for the layer outputs:
 *   compute2_1 --write_fifo[j]--> writec --CS--> writeout --> DDR (C) or AXI-Stream (CS/CSR/CSC)
 *
 * Attention outputs (GAT layers):
 *   prepare_attentional_mechanism_input2 --EO_fifo--> writes --> E1 (DDR)
 *   compute_attention2                   --SO_fifo--> writes --> S1 (DDR)
 *
 * Dequantisation (INT_DEQUANT == 1) multiplies the fixed-point results by the
 * per-layer factor deq_factor[B_index] to obtain floating-point outputs.
 *
 * Sparse output: when the next layer reads its features in sparse mode, the
 * stream output is emitted in COO form (value, row, column on three streams)
 * and zero values are skipped, so the result can feed the next layer directly.
 */


// ----------------------------------------------------------------------------
// Collect the ADJ x C results of each row (one FIFO per output column j), add the
// linear residual (if linear_mode), de-quantize with deq_factor and push to CS.
// Only the first P[B_index] columns are written.
// ----------------------------------------------------------------------------
/**
 * @brief  Combine, dequantise and serialise the output rows of one layer.
 *
 * @param deq_factor  Per-layer dequantisation factors.
 * @param model       Per-layer instruction bits (bit 6 = linear_mode, bit 7 = sage_mode).
 * @param first_row   First output row (not used).
 * @param row_count   Number of output rows.
 * @param N_adj       Number of graph nodes (not used).
 * @param P           Per-layer number of output columns.
 * @param write_fifo  GNN-path results, one stream per output column.
 * @param linear_pipo Linear-path results FEA x W2, indexed [row][column].
 * @param CS          [out] Output values in row-major order, P[B_index] per row.
 * @param B_index     Index of the layer being processed.
 * @param layer_loop  Number of layers (not used).
 */
void writec(float deq_factor[5], ap_uint<1> model[5][8], int first_row, int row_count, int N_adj, ap_uint<8> P[5],
            hls::stream<ITYPE> write_fifo[B_WIDTH_BLOCK], QLTYPE linear_pipo[B_HEIGHT][B_WIDTH_BLOCK],
            hls::stream<OUTTYPE> &CS, int B_index, int layer_loop)
{
    int B_WIDTH_INT;

    bool linear_mode;
    bool sage_mode;

    // Number of output rows (identical for all number formats)
    int WL;

    #if defined FLOAT
    WL = row_count;
    #endif

    #if defined HALF
    WL = row_count;
    #endif

    #ifdef FIXEDPOINT
    WL = row_count;

    #endif

    // Decode the layer instruction
    linear_mode = model[B_index][6];
    sage_mode = model[B_index][7];
    // gcn_path: the GNN result (ADJ x C) is used in this layer
    bool gcn_path = !(linear_mode ^ sage_mode);

    // C_out stays 0 for pure linear layers, which have no GNN result
    DTYPE C_out = DTYPE(0.0);
    DTYPE residual;

    // i = output row, j = output column (one FIFO per column)
    LOOP_WRITE42: for (int i = 0; i < WL; i++)
    {
        LOOP_WRITE52: for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS PIPELINE II=1
            // GNN result of row i, column j
            if (gcn_path == 1)
                C_out = DTYPE(write_fifo[j].read());
            // Linear-path (residual) result of the same element
            #if LINEAR_ENABLE == 1
            if (linear_mode == 1)
                residual = DTYPE(linear_pipo[i][j]);
            else
                residual = 0;
            #else
            residual = DTYPE(0.0);
            #endif

// dequant
            #if (INT_DEQUANT == 1)
            OUTTYPE C_float = (OUTTYPE)C_out * deq_factor[B_index] + (OUTTYPE)residual * deq_factor[B_index];

            #else
            OUTTYPE C_float = (OUTTYPE)C_out;
            #endif

            // Only the P[B_index] active output columns are forwarded
            if (j < P[B_index]) // when relu only write non-zeros for sparse computation
                CS.write(C_float);
        }
    }
}

// ----------------------------------------------------------------------------
// Send the final results out.
// stream_mode = 1: to the AXI stream CS. If the next layer is sparse (gemm_mode = 0)
//                only non-zeros are sent, with their row (CSR) and column (CSC).
//                'last' is set on the final element.
// stream_mode = 0: to the DDR array C.
// ----------------------------------------------------------------------------
/**
 * @brief  Write the output of one layer to DDR or to the AXI output streams.
 *
 * @param model       Per-layer instruction bits (bit 2 = output stream of this
 *                    layer; bit 1 of the next layer = its FEA gemm_mode).
 * @param first_row   First output row (offset in DDR).
 * @param row_count   Number of output rows.
 * @param N_adj       Number of graph nodes (not used).
 * @param P           Per-layer number of output columns.
 * @param write_fifo  Output values from writec.
 * @param C           [out] Output matrix in DDR (stream_mode = 0).
 * @param CS          [out] Output values over AXI-Stream (stream_mode = 1).
 * @param CSR, CSC    [out] Row and column index of each value (sparse stream output).
 * @param B_index     Index of the layer being processed.
 * @param layer_loop  Number of layers (not used).
 */
void writeout(ap_uint<1> model[5][8], int first_row, int row_count, int N_adj, ap_uint<8> P[5],
              hls::stream<OUTTYPE> &write_fifo, OUTTYPE *C, hls::stream<ASTYPE> &CS, hls::stream<ASTYPE> &CSR,
              hls::stream<ASTYPE> &CSC, int B_index, int layer_loop)
{
    int B_WIDTH_INT;

    int WL;

    WL = row_count;

    // Number of active output columns of this layer
    B_WIDTH_INT = P[B_index];
    // Output destination of this layer and input format of the next layer
    ap_uint<1> stream_mode = model[B_index][2];
    ap_uint<1> gemm_mode = model[B_index + 1][1]; // check if next layer wants sparse features

    // C-simulation trace (ignored by synthesis)
    std::cout << "stream mode in adj is " << stream_mode << std::endl;

    if (stream_mode == 1) // write to stream
    {
        bool last = 0;
        std::cout << "write to stream count " << WL * B_WIDTH_BLOCK << std::endl;

        LOOP_WRITE42: for (int i = 0; i < WL; i++)
        {
            LOOP_WRITE52: for (int j = 0; j < B_WIDTH_INT; j++)
            {
                #pragma HLS PIPELINE II=1

                // terminate stream
                if (i * j == (WL - 1) * (B_WIDTH_INT - 1))
                    last = 1;

                // Reinterpret the float result as a 32-bit word for the AXI stream
                OUTTYPE C_float = OUTTYPE(write_fifo.read());
                ASTYPE temp;
                fp_int C_float_int;
                C_float_int.f = C_float;
                temp.data = C_float_int.i;

                // Next layer dense: send every value
                if (gemm_mode == 1)
                {
                    temp.last = last;
                    CS.write(temp);
                }
                else
                {
                    // Next layer sparse: COO output (value on CS, row on CSR, column on CSC)
                    if (j == 0 or C_float != 0 or
                        last == 1) // do not write zero but always write if last=1 or if first element of row
                    {
                        temp.last = last;
                        CS.write(temp);
                        temp.data = i;
                        temp.last = last;
                        CSR.write(temp);
                        temp.data = j;
                        temp.last = last;
                        CSC.write(temp);
                    }
                }
            }
        }
    }
    else // write to memory
    {
        LOOP_WRITE45: for (int i = 0; i < WL; i++)
        {
            LOOP_WRITE55: for (int j = 0; j < B_WIDTH_INT; j++)
            {
                #pragma HLS PIPELINE II=1
                // Row-major layout with P[B_index] values per row
                OUTTYPE C_float = OUTTYPE(write_fifo.read());
                C[i * B_WIDTH_INT + j + first_row * B_WIDTH_BLOCK] = C_float;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Old writer that stores the output transposed. Not called anywhere at the moment.
// ----------------------------------------------------------------------------
/**
 * @brief  Legacy writer storing the output in column-major (transposed) order (not used).
 *
 * Output goes to the AXI stream CS when STREAM_MODE_OUT == 1, otherwise to the
 * DDR array C, with one N_adj x B_WIDTH_BLOCK region per layer.
 */
void writec_transpose(float deq_factor, bool stream_mode, int first_row, int row_count, int N_adj, int P,
                      hls::stream<ITYPE> write_fifo[B_WIDTH_BLOCK], OUTTYPE *C, hls::stream<ASTYPE> &CS, int B_index)
{
    int B_WIDTH_INT;

    int WL;

    #if defined FLOAT
    WL = row_count;
    #endif

    #if defined HALF
    WL = row_count;
    #endif

    #ifdef FIXEDPOINT
    WL = row_count;
    #endif

    B_WIDTH_INT = B_WIDTH_BLOCK;

    // Process FIFO_DEPTH rows at a time, draining each column FIFO in turn
    LOOP_WRITE4: for (int i = 0; i < WL; i += FIFO_DEPTH)
    {
        LOOP_WRITE5: for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            DTYPE C_out;

            LOOP_WRITE6: for (int z = 0; z < FIFO_DEPTH; z++)
            {
                #pragma HLS PIPELINE II=1
                // Pad past the last row with zeros
                if (i + z < WL)
                    C_out = DTYPE(write_fifo[j].read());
                else
                    C_out = 0.0;
// dequant
                #if (INT_DEQUANT == 1)
                OUTTYPE C_float = (OUTTYPE)C_out * deq_factor;
                #else
                OUTTYPE C_float = (OUTTYPE)C_out;
                #endif

                // Destination selected at build time; column-major layout in DDR
                #if (STREAM_MODE_OUT == 1)
                {
                    ASTYPE temp;
                    temp.data = C_float;
                    CS.write(temp);
                }
                #else
                C[i * FIFO_DEPTH + j * WL + z + first_row * B_WIDTH_BLOCK + B_index * N_adj * B_WIDTH_BLOCK] = C_float;
                #endif
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Write the attention values of one thread (E or S) to DDR array C.
// Only active for GAT layers on the GNN path. rnnz_fifo gives how many values to write.
// ----------------------------------------------------------------------------
/**
 * @brief  Write the attention values (e or softmax coefficients) of one thread to DDR.
 *
 * @param deq_factor  Per-layer dequantisation factors.
 * @param model       Per-layer instruction bits (bit 5 = gat_mode,
 *                    bit 6 = linear_mode, bit 7 = sage_mode).
 * @param first_row, row_count, N_adj, P  Not used.
 * @param write_fifo  Attention values, one per edge, in row order.
 * @param rnnz_fifo   Total number of values to write (one entry per call).
 * @param C           [out] Destination array in DDR (E1 or S1), written from index 0.
 * @param B_index     Index of the layer being processed.
 */
void writes(float deq_factor[5], ap_uint<1> model[5][8], int first_row, int row_count, int N_adj, ap_uint<8> P[5],
            hls::stream<TTYPE> &write_fifo, hls::stream<int> &rnnz_fifo, OUTTYPE *C, int B_index)
{
    int B_WIDTH_INT;

    int WL;

    WL = row_count;

    B_WIDTH_INT = B_WIDTH_BLOCK;

    // Decode the layer instruction
    bool linear_mode = model[B_index][6];
    bool gat_mode = model[B_index][5];
    bool sage_mode = model[B_index][7];

    bool gcn_path = !(linear_mode ^ sage_mode);

    if (gcn_path == 1)
    {
        if (gat_mode == 1)
        {
            // Total number of attention values (edges) of this block
            int rnnz = rnnz_fifo.read();

            DTYPE C_out;

            LOOP_WRITE5: for (int i = 0; i < rnnz; i++)
            {
                #pragma HLS PIPELINE
                C_out = write_fifo.read();
                #if (INT_DEQUANT == 1)
                OUTTYPE C_float = (OUTTYPE)C_out * deq_factor[B_index];
                #else
                OUTTYPE C_float = (OUTTYPE)C_out;
                #endif
                // for multithreading each thread must know how many rnnz the other thred is generating
                C[i] = C_float;
            }
        }
    } // linear mode
}

// ----------------------------------------------------------------------------
// Same as writes, for 4 threads: the 4 results are stored one after the other in C.
// ----------------------------------------------------------------------------
/**
 * @brief  Write the attention values of four threads to DDR, one after the other.
 *
 * @param deq_factor        Dequantisation factor.
 * @param gat_mode          1 = GAT layer (values are written).
 * @param row_count1..4     Number of rows of each thread (not used).
 * @param write_fifo1..4    Attention values of each thread.
 * @param rnnz_fifo1..4     Number of values produced by each thread.
 * @param C                 [out] Destination array in DDR (E1 or S1).
 * @param B_index           Index of the layer being processed (not used).
 */
void writesx4(float deq_factor, bool gat_mode, int row_count1, int row_count2, int row_count3, int row_count4,
              hls::stream<TTYPE> &write_fifo1, hls::stream<TTYPE> &write_fifo2, hls::stream<TTYPE> &write_fifo3,
              hls::stream<TTYPE> &write_fifo4, hls::stream<int> &rnnz_fifo1, hls::stream<int> &rnnz_fifo2,
              hls::stream<int> &rnnz_fifo3, hls::stream<int> &rnnz_fifo4, OUTTYPE *C, int B_index)
{
    int B_WIDTH_INT;

    DTYPE C_out;

    B_WIDTH_INT = B_WIDTH_BLOCK;

    // Write offset of the current thread inside C
    int rnnz_total = 0;
    int rnnz1, rnnz2, rnnz3, rnnz4;

    // Number of values produced by each thread (always consumed, also for non-GAT layers)
    rnnz1 = rnnz_fifo1.read();
    rnnz2 = rnnz_fifo2.read();
    rnnz3 = rnnz_fifo3.read();
    rnnz4 = rnnz_fifo4.read();

    if (gat_mode == 1)
    {
        // Threads are written in order; each region starts where the previous one ended
        LOOP_WRITE51: for (int j = 0; j < rnnz1; j++)
        {
            #pragma HLS PIPELINE
            C_out = write_fifo1.read();
// for multithreading each thread must know how many rnnz the other thred is generating
            #if (INT_DEQUANT == 1)
            OUTTYPE C_float = (OUTTYPE)C_out * deq_factor;
            #else
            OUTTYPE C_float = (OUTTYPE)C_out;
            #endif
            C[j + rnnz_total] = C_float;
        }
        rnnz_total += rnnz1;

        LOOP_WRITE52: for (int j = 0; j < rnnz2; j++)
        {
            #pragma HLS PIPELINE
            C_out = write_fifo2.read();
// for multithreading each thread must know how many rnnz the other thred is generating
            #if (INT_DEQUANT == 1)
            OUTTYPE C_float = (OUTTYPE)C_out * deq_factor;
            #else
            OUTTYPE C_float = (OUTTYPE)C_out;
            #endif
            C[j + rnnz_total] = C_float;
        }
        rnnz_total += rnnz2;

        LOOP_WRITE53: for (int j = 0; j < rnnz3; j++)
        {
            #pragma HLS PIPELINE
            C_out = write_fifo3.read();
// for multithreading each thread must know how many rnnz the other thred is generating
            // note: this loop tests INT_QUANT, the other 3 loops test INT_DEQUANT (both are 1 now)
            #if (INT_QUANT == 1)
            OUTTYPE C_float = (OUTTYPE)C_out * deq_factor;
            #else
            OUTTYPE C_float = (OUTTYPE)C_out;
            #endif
            C[j + rnnz_total] = C_float;
        }
        rnnz_total += rnnz3;

        LOOP_WRITE54: for (int j = 0; j < rnnz4; j++)
        {
            #pragma HLS PIPELINE
            C_out = write_fifo4.read();
// for multithreading each thread must know how many rnnz the other thred is generating
            #if (INT_DEQUANT == 1)
            OUTTYPE C_float = (OUTTYPE)C_out * deq_factor;
            #else
            OUTTYPE C_float = (OUTTYPE)C_out;
            #endif
            C[j + rnnz_total] = C_float;
        }
        rnnz_total += rnnz4;
    }
}
