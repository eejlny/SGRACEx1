/*===============================================================================
* This file is part of the SGRACE GNN accelerator
* has been written at Linkoping/UPM University
* Author : Jose Nunez-Yanez
*Copyright (C) 2026 Jose Nunez-Yanez
*Licensed under the MIT license. See LICENSE file in the project root for details
===============================================================================
*/

// COLLECT stage: FEA x W (feature transformation) for every layer.
//
// This file holds everything that runs on the feature side of a layer:
//   Part 1  loop_fea   : per-layer loop. Loads the weights (readb / readbl),
//                        reads the feature matrix, computes C = FEA x W and the
//                        linear part FEA x W2, and fills the ping-pong buffers
//                        C_buffer11 / A_buffer11 / linear_pipo that are read
//                        by the aggregation stage (sgrace_aggregate.cpp).
//   Part 2  compute1_1, compute1_12 : row sequencing and re-quantisation of the results.
//   Part 3  dsp_kernel_wrapper_fea / _lin : multiply-accumulate of one sparse row.
//   Part 4  dsp_kernel_*_fea / _lin       : multiply of one non-zero by one row of W / W2.
//
// The feature readers (reada1_coo, readptr_*, readval_coo_fea) and the
// quantisers (quantw, quantwl, ...) are in sgrace_read_write.cpp.
// All functions are declared in sgrace_core.h.

/**
 * @file    sgrace_collect.cpp
 * @brief   Feature-transformation (collect) stage of the SGRACE accelerator: C = FEA x W.
 *
 * Call structure inside this file:
 *   loop_fea -> readb / readbl
 *            -> compute1_1  -> dsp_kernel_wrapper_fea -> dsp_kernel_int_fea
 *            -> compute1_12 -> dsp_kernel_wrapper_lin -> dsp_kernel_int_lin
 */

#include "sgrace_core.h"


// ============================================================================
// Part 1: feature stage loop (readb, readbl, loop_fea)
// (formerly loop_fea.cpp)
// ============================================================================


// Feature stage: FEA x W for every layer.
//
//   readb   : loads the GNN weights W of layer B_index from DDR into B_accel
//             (and quantizes them with quantw)
//   readbl  : loads the linear weights W2 of layer B_index into B_accel12
//   loop_fea: for every layer reads the feature matrix, computes C = FEA x W
//             (compute1_1) and the linear part FEA x W2 (compute1_12), and writes
//             the results into the ping-pong buffers C_buffer11 / linear_pipo
//             that are read by loop_adj (and A_buffer11 read by the attention).
//
// Weight layout in B: layer 0 is M_fea x P values, every following layer is
// B_WIDTH_BLOCK x B_WIDTH_BLOCK values (see B_shift in readb).

/*
 * Feature-transformation stage (FEA x W) of the SGRACE accelerator.
 *
 * This is the first process of the top-level DATAFLOW region created in
 * mmult_wrapper. For each layer it:
 *   1. Loads (and optionally quantises) the GNN weights W and, if enabled,
 *      the linear-path weights W2 into on-chip memory.
 *   2. Streams the sparse feature matrix (CSR or COO) into internal FIFOs.
 *   3. Computes C = FEA x W and linear = FEA x W2 with the compute units.
 *   4. Commits the results to ping-pong buffers consumed by loop_adj2.
 *
 * Build-time configuration (see sgrace_main.h):
 *   - FEA_THREADS   : number of parallel feature threads (only 1 is supported).
 *   - ADJ_THREADS   : number of parallel aggregation threads (multi-thread builds).
 *   - LINEAR_ENABLE : instantiates the linear path (FEA x W2).
 *   - GAT_ENABLE    : instantiates the attention output buffer A_buffer11.
 *   - COO_MODE      : selects the COO (1) or CSR (0) feature reader.
 *   - INT_QUANT_W   : enables on-the-fly weight quantisation.
 *   - PIPO_BLOCKS   : >= 2 enables ping-pong buffering and the per-layer loop.
 */


// ----------------------------------------------------------------------------
// Load the GNN weights of layer B_index (quantized) into B_accel[M][P].
// Only when load_weights = 1 and the layer uses the GNN path.
// ----------------------------------------------------------------------------
/**
 * @brief  Load and quantise the GNN-path weight matrix of one layer.
 *
 * @param load_weights          Global weight-reload enable.
 * @param model                 Per-layer instruction bits (bit 6 = linear, bit 7 = SAGE).
 * @param beta_qu               Quantisation range of the GNN path.
 * @param f_align               Fixed-point alignment of the GNN path.
 * @param quantization_scale_w  Per-layer weight quantisation scales.
 * @param M_fea                 Number of input features of layer 0.
 * @param P_w                   Per-layer number of output columns.
 * @param B_index               Index of the layer being processed.
 * @param B_accel               [out] On-chip weight buffer, indexed [row][column].
 * @param B                     Weight array in DDR, stored column-major per layer.
 *
 * @note The GNN path is active when linear_mode and sage_mode are equal
 *       (both 0: pure GNN layer; both 1: SAGE layer using both paths).
 */
void readb(bool load_weights, ap_uint<1> model[5][8], int beta_qu, int f_align, float quantization_scale_w[5],
           int M_fea, ap_uint<8> P_w[5], int B_index, BTYPE B_accel[B_HEIGHT][B_WIDTH_BLOCK], INTYPES *B)
{
    int B_shift;        // word offset of this layer's weights inside B
    int M_fea_current;  // number of input rows of this layer's weight matrix

    // layer 0: M_fea x P weights at the start of B; next layers: B_WIDTH_BLOCK x B_WIDTH_BLOCK
    if (B_index == 0)
    {
        B_shift = 0;
        M_fea_current = M_fea;
    }
    else
    {
        B_shift = B_WIDTH_BLOCK * M_fea + (B_index - 1) * B_WIDTH_BLOCK * B_WIDTH_BLOCK; // shift the weight loading
        M_fea_current = B_WIDTH_BLOCK;
    }

    bool linear_mode = model[B_index][6];
    bool sage_mode = model[B_index][7];
    bool gcn_path = !(linear_mode ^ sage_mode);

    bool load_weights_gcn = load_weights & gcn_path;

    // Weights are retained on chip between invocations when no reload is requested
    if (load_weights_gcn == 1)
    {
        // Column-major traversal matches the DDR layout and yields sequential bursts
        LOOP_BLOCKB1: for (int j = 0; j < P_w[B_index]; j++)
        {
            LOOP_BLOCKB2: for (int i = 0; i < M_fea_current; i++)
            {
                #pragma HLS PIPELINE

                INTYPE BF = (INTYPE)B[i + j * M_fea_current + B_shift];
                BTYPE B_accel_temp;
                // Convert to the accelerator weight format (quantised or pass-through)
                #if (INT_QUANT_W == 1)
                quantw(B_accel_temp, BF, quantization_scale_w, f_align, beta_qu, B_index);
                #else
                B_accel_temp = BF;
                #endif

                B_accel[i][j] = B_accel_temp;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Load the linear weights of layer B_index (quantized) into B_accel[M][P].
// Only when load_weights = 1 and linear_mode = 1.
// ----------------------------------------------------------------------------
/**
 * @brief  Load and quantise the linear-path weight matrix (W2) of one layer.
 *
 * Mirrors readb, but targets the linear-path buffer (BLTYPE) and uses the
 * linear-path quantiser quantwl. The weight layout in B is identical to
 * that of the GNN weights.
 *
 * @param load_weights          Global weight-reload enable.
 * @param model                 Per-layer instruction bits (bit 6 = linear_mode).
 * @param beta_qu               Quantisation range of the linear path.
 * @param f_align               Fixed-point alignment of the linear path.
 * @param quantization_scale_w  Per-layer weight quantisation scales.
 * @param M_fea                 Number of input features of layer 0.
 * @param P_w                   Per-layer number of output columns.
 * @param B_index               Index of the layer being processed.
 * @param B_accel               [out] On-chip linear weight buffer, indexed [row][column].
 * @param B                     Linear weight array in DDR (B2 at the call site).
 */
void readbl(bool load_weights, ap_uint<1> model[5][8], int beta_qu, int f_align, float quantization_scale_w[5],
            int M_fea, ap_uint<8> P_w[5], int B_index, BLTYPE B_accel[B_HEIGHT][B_WIDTH_BLOCK], INTYPES *B)
{
    int B_shift;        // word offset of this layer's weights inside B
    int M_fea_current;  // number of input rows of this layer's weight matrix

    // Same layout as readb: layer 0 is M_fea x P, later layers are B_WIDTH_BLOCK x B_WIDTH_BLOCK
    if (B_index == 0)
    {
        B_shift = 0;
        M_fea_current = M_fea;
    }
    else
    {
        B_shift = B_WIDTH_BLOCK * M_fea + (B_index - 1) * B_WIDTH_BLOCK * B_WIDTH_BLOCK; // shift the weight loading
        M_fea_current = B_WIDTH_BLOCK;
    }

    bool linear_mode = model[B_index][6];

    bool load_weights_linear = load_weights & linear_mode;

    if (load_weights_linear == 1)
    {
        // Column-major traversal matches the DDR layout and yields sequential bursts
        LOOP_BLOCKB1: for (int j = 0; j < P_w[B_index]; j++)
        {
            LOOP_BLOCKB2: for (int i = 0; i < M_fea_current; i++)
            {
                #pragma HLS PIPELINE

                INTYPE BF = (INTYPE)B[i + j * M_fea_current + B_shift];
                BLTYPE B_accel_temp;
                // Convert to the linear-path weight format (quantised or pass-through)
                #if (INT_QUANT_W == 1)
                quantwl(B_accel_temp, BF, quantization_scale_w, f_align, beta_qu, B_index);
                #else
                B_accel_temp = BF;
                #endif

                B_accel[i][j] = B_accel_temp;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Feature stage, one iteration per layer (see the Part 1 intro above).
// ----------------------------------------------------------------------------
/**
 * @brief  Per-layer feature-transformation process.
 *
 * Parameter groups:
 *   - Quantisation   : beta_qu, f_align (GNN path), beta_qul, f_alignl (linear path),
 *                      quantization_scale_fea/_w/_lin, quantized_multiplier(l),
 *                      zero_point_lhs, zero_point_rhs
 *   - Layer control  : model[layer][bit], scale_fea, P_w, layer_loop, load_weights
 *   - Feature input  : CSR/COO descriptors in DDR (rowPtr_fea*, columnIndex_fea*,
 *                      values_fea*, nnz_fea*) or as AXI streams (*_feas*)
 *   - Weights        : B (GNN path), B2 (linear path)
 *   - Dimensions     : N_fea (graph nodes), M_fea (input features of layer 0)
 *   - Outputs        : C_buffer11 (FEA x W), A_buffer11 (copy for attention),
 *                      linear_pipo (FEA x W2), max_fea (observed maximum)
 *
 * Buffers with suffixes other than 11 belong to the multi-thread builds and
 * are not written in the default single-thread configuration.
 */
void loop_fea(bool load_weights, int beta_qu, int f_align, int beta_qul, int f_alignl, float quantization_scale_fea[5],
              float quantization_scale_w[5], float quantization_scale_lin[5], ap_uint<1> model[5][8],
              STYPE scale_fea[5], ITYPE *max_fea, int quantized_multiplier, int quantized_multiplierl, int nnz_fea1,
              int nnz_fea2, int nnz_fea3, int nnz_fea4, int *rowPtr_fea1, int *rowPtr_fea2, int *rowPtr_fea3,
              int *rowPtr_fea4, int *columnIndex_fea1, int *columnIndex_fea2, int *columnIndex_fea3,
              int *columnIndex_fea4, INTYPE *values_fea1, INTYPE *values_fea2, INTYPE *values_fea3, INTYPE *values_fea4,
              hls::stream<ASTYPE> &rowPtr_feas1, hls::stream<ASTYPE> &rowPtr_feas2, hls::stream<ASTYPE> &rowPtr_feas3,
              hls::stream<ASTYPE> &rowPtr_feas4, hls::stream<ASTYPE> &columnIndex_feas1,
              hls::stream<ASTYPE> &columnIndex_feas2, hls::stream<ASTYPE> &columnIndex_feas3,
              hls::stream<ASTYPE> &columnIndex_feas4, hls::stream<ASTYPE> &values_feas1,
              hls::stream<ASTYPE> &values_feas2, hls::stream<ASTYPE> &values_feas3, hls::stream<ASTYPE> &values_feas4,
              INTYPES *B, INTYPES *B2, int N_fea, int M_fea, ap_uint<8> P_w[5], ap_int<8> zero_point_lhs,
              ap_int<8> zero_point_rhs,
              #if (PIPO_BLOCKS >= 2)
              hls::stream_of_blocks<buf> &C_buffer11, hls::stream_of_blocks<buf> &C_buffer12,
              #else
              buf C_buffer11, hls::stream_of_blocks<buf> &C_buffer12,
              #endif
              hls::stream_of_blocks<buf> &C_buffer13, hls::stream_of_blocks<buf> &C_buffer14,
              hls::stream_of_blocks<buf> &C_buffer21, hls::stream_of_blocks<buf> &C_buffer22,
              hls::stream_of_blocks<buf> &C_buffer23, hls::stream_of_blocks<buf> &C_buffer24,
              hls::stream_of_blocks<buf> &C_buffer31, hls::stream_of_blocks<buf> &C_buffer32,
              hls::stream_of_blocks<buf> &C_buffer33, hls::stream_of_blocks<buf> &C_buffer34,
              hls::stream_of_blocks<buf> &C_buffer41, hls::stream_of_blocks<buf> &C_buffer42,
              hls::stream_of_blocks<buf> &C_buffer43, hls::stream_of_blocks<buf> &C_buffer44,
              #if (PIPO_BLOCKS >= 2)
              hls::stream_of_blocks<buf> &A_buffer11, hls::stream_of_blocks<buf> &A_buffer21,
              #else
              buf A_buffer11, hls::stream_of_blocks<buf> &A_buffer21,
              #endif
              hls::stream_of_blocks<buf> &A_buffer31, hls::stream_of_blocks<buf> &A_buffer41,
              #if (PIPO_BLOCKS >= 2)
              hls::stream_of_blocks<bufl> &linear_pipo,
              #else
              bufl linear_pipo,
              #endif
              int layer_loop)
{
    // on-chip copies of the weights (GNN: B_accelX, linear: B_accelX2)
    BTYPE B_accel1[B_HEIGHT][B_WIDTH_BLOCK];
    #pragma HLS array_partition variable=B_accel1 block factor= BLOCK/2 dim=2
    BTYPE B_accel2[B_HEIGHT][B_WIDTH_BLOCK];
    #pragma HLS array_partition variable=B_accel2 block factor= BLOCK/2 dim=2
    BTYPE B_accel3[B_HEIGHT][B_WIDTH_BLOCK];
    #pragma HLS array_partition variable=B_accel3 block factor= BLOCK/2 dim=2
    BTYPE B_accel4[B_HEIGHT][B_WIDTH_BLOCK];
    #pragma HLS array_partition variable=B_accel4 block factor= BLOCK/2 dim=2

    BLTYPE B_accel12[B_HEIGHT][B_WIDTH_BLOCK];
    #pragma HLS array_partition variable=B_accel12 block factor= BLOCK/2 dim=2
    BLTYPE B_accel22[B_HEIGHT][B_WIDTH_BLOCK];
    #pragma HLS array_partition variable=B_accel22 block factor= BLOCK/2 dim=2
    BLTYPE B_accel32[B_HEIGHT][B_WIDTH_BLOCK];
    #pragma HLS array_partition variable=B_accel32 block factor= BLOCK/2 dim=2
    BLTYPE B_accel42[B_HEIGHT][B_WIDTH_BLOCK];
    #pragma HLS array_partition variable=B_accel42 block factor= BLOCK/2 dim=2

    // ------------------------------------------------------------------------
    // Internal FIFOs between the sparse reader and the compute units.
    // Suffix 1..4 : thread index; suffix x2 : linear-path counterpart.
    //   rnnz_fifo_*        : number of non-zeros in each feature row
    //   A_fifo_*           : non-zero feature values (FTYPE / LTYPE)
    //   col_indices_fifo_* : column index of each non-zero value
    // ------------------------------------------------------------------------
    hls::stream<int> rnnz_fifo_fea1;
    #pragma HLS STREAM variable=rnnz_fifo_fea1 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_fea2;
    #pragma HLS STREAM variable=rnnz_fifo_fea2 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_fea3;
    #pragma HLS STREAM variable=rnnz_fifo_fea3 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_fea4;
    #pragma HLS STREAM variable=rnnz_fifo_fea4 depth=FIFO_DEPTH

    hls::stream<int> rnnz_fifo_fea12;
    #pragma HLS STREAM variable=rnnz_fifo_fea12 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_fea22;
    #pragma HLS STREAM variable=rnnz_fifo_fea22 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_fea32;
    #pragma HLS STREAM variable=rnnz_fifo_fea32 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_fea42;
    #pragma HLS STREAM variable=rnnz_fifo_fea42 depth=FIFO_DEPTH

    hls::stream<FTYPE> A_fifo_fea1;
    #pragma HLS STREAM variable=A_fifo_fea1 depth=FIFO_DEPTH
    hls::stream<FTYPE> A_fifo_fea2;
    #pragma HLS STREAM variable=A_fifo_fea2 depth=FIFO_DEPTH
    hls::stream<FTYPE> A_fifo_fea3;
    #pragma HLS STREAM variable=A_fifo_fea3 depth=FIFO_DEPTH
    hls::stream<FTYPE> A_fifo_fea4;
    #pragma HLS STREAM variable=A_fifo_fea4 depth=FIFO_DEPTH

    hls::stream<LTYPE> A_fifo_fea12;
    #pragma HLS STREAM variable=A_fifo_fea12 depth=FIFO_DEPTH
    hls::stream<LTYPE> A_fifo_fea22;
    #pragma HLS STREAM variable=A_fifo_fea22 depth=FIFO_DEPTH
    hls::stream<LTYPE> A_fifo_fea32;
    #pragma HLS STREAM variable=A_fifo_fea32 depth=FIFO_DEPTH
    hls::stream<LTYPE> A_fifo_fea42;
    #pragma HLS STREAM variable=A_fifo_fea42 depth=FIFO_DEPTH

    hls::stream<bool> exit_loop; // reserved termination channel, currently unused
    #pragma HLS STREAM variable=exit_loop depth=FIFO_DEPTH

    hls::stream<int> col_indices_fifo_fea1;
    #pragma HLS STREAM variable=col_indices_fifo_fea1 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_fea2;
    #pragma HLS STREAM variable=col_indices_fifo_fea2 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_fea3;
    #pragma HLS STREAM variable=col_indices_fifo_fea3 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_fea4;
    #pragma HLS STREAM variable=col_indices_fifo_fea4 depth=FIFO_DEPTH

    hls::stream<int> col_indices_fifo_fea12;
    #pragma HLS STREAM variable=col_indices_fifo_fea12 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_fea22;
    #pragma HLS STREAM variable=col_indices_fifo_fea22 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_fea32;
    #pragma HLS STREAM variable=col_indices_fifo_fea32 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_fea42;
    #pragma HLS STREAM variable=col_indices_fifo_fea42 depth=FIFO_DEPTH

    int B_WIDTH_INT; // weight-block width, used by the multi-thread builds

    // ------------------------------------------------------------------------
    // Layer loop. With ping-pong buffers every iteration is an independent
    // dataflow region, so layer N+1 can be processed here while loop_adj2
    // consumes layer N. Without ping-pong buffers only layer 0 is executed.
    // ------------------------------------------------------------------------
    #if (PIPO_BLOCKS >= 2)
    LOOP_FEA: for (int B_index = 0; B_index < layer_loop; B_index++)
    {
    #else
    int B_index = 0;
        #endif
        #pragma HLS DATAFLOW

        B_WIDTH_INT = B_WIDTH_BLOCK;

        std::cout << "fea layer " << B_index << std::endl; // C-simulation trace (ignored by synthesis)

        /*these are the weights*/

        // ================ single thread (default build) ================
        #if FEA_THREADS == 1

        // read weights before locking buffer faster?

        readb(load_weights, model, beta_qu, f_align, quantization_scale_w, M_fea, P_w, B_index, B_accel1,
              B); // gnn weights

        #if LINEAR_ENABLE == 1

        readbl(load_weights, model, beta_qul, f_alignl, quantization_scale_w, M_fea, P_w, B_index, B_accel12,
               B2); // linear weights

        #endif

        #if (PIPO_BLOCKS >= 2)
        // get a free ping-pong buffer to write C = FEA x W into
        hls::write_lock<buf> C_fea11(C_buffer11); // one output for the ADJ_LOOP and one for attention
        #if (LINEAR_ENABLE == 1)
        hls::write_lock<bufl> linear_fea(linear_pipo);
        #else
        QLTYPE linear_fea[B_HEIGHT][B_WIDTH_BLOCK];
        #endif
        #if GAT_ENABLE == 1
        hls::write_lock<buf> A_fea11(A_buffer11); // we write the same output to two buffers
        #else
        // Local scratch array keeps the compute1_1 interface unchanged when GAT is disabled
        QTYPE A_fea11[B_HEIGHT][B_WIDTH_BLOCK];
        #endif
        // Write locks are released automatically at the end of the iteration,
        // which hands the filled buffers over to loop_adj2
        #else
        #if GAT_ENABLE == 1
        #else
        QTYPE A_fea11[B_HEIGHT][B_WIDTH_BLOCK];
        #endif

        #endif

        // read sparse matrices

        // Row partitioning: in the single-thread build one thread processes all N_fea rows
        int first_row1, first_row2, first_row3, first_row4;
        int row_count1, row_count2, row_count3, row_count4;

        int N_fea_block = N_fea;
        int N_fea_rest = 0;
        row_count1 = N_fea_block;
        first_row1 = 0;

        int last_index1; // index of the last non-zero read (returned by the reader)

        // Sparse feature reader: fills the value, column-index and row-length FIFOs.
        // The COO reader also feeds the linear-path FIFOs (suffix 12).
        #if (COO_MODE == 0)
        reada1_csr(beta_qu, f_align, quantization_scale_fea, last_index1, stream_mode_int, gemm_mode_int, M_fea_int,
                   first_row1, row_count1, A_fifo_fea1, col_indices_fifo_fea1, rnnz_fifo_fea1, rowPtr_fea1,
                   columnIndex_fea1, values_fea1, values_feas1);
        #else
        reada1_coo(nnz_fea1, beta_qu, f_align, beta_qul, f_alignl, quantization_scale_fea, quantization_scale_lin,
                   last_index1, model, M_fea, first_row1, row_count1, A_fifo_fea1, col_indices_fifo_fea1,
                   rnnz_fifo_fea1, A_fifo_fea12, col_indices_fifo_fea12, rnnz_fifo_fea12, rowPtr_fea1, columnIndex_fea1,
                   values_fea1, rowPtr_feas1, columnIndex_feas1, values_feas1, B_index, layer_loop);
        #endif

        // inputs A_fifo_fea, col_indices_fifo_fea, rnnz_fifo_fea   and B_accel

        // outputs C_buffer

        // compute1 FEA * W = C

        std::cout << "COMPUTE1 " << std::endl;

        ITYPE max_fea1, max_fea2; // maximum output value of the GNN and linear paths

        #if (PIPO_BLOCKS >= 2)

        // C = FEA x W        -> C_fea11 (and A_fea11 for the attention)
        compute1_1(scale_fea, &max_fea1, quantized_multiplier, model, zero_point_lhs, zero_point_rhs, first_row1,
                   row_count1, A_fifo_fea1, col_indices_fifo_fea1, rnnz_fifo_fea1, B_accel1, C_fea11, A_fea11, B_index);

        #if LINEAR_ENABLE == 1
        // linear = FEA x W2  -> linear_fea
        compute1_12(scale_fea, &max_fea2, quantized_multiplierl, model, zero_point_lhs, zero_point_rhs, first_row1,
                    row_count1, A_fifo_fea12, col_indices_fifo_fea12, rnnz_fifo_fea12, B_accel12, linear_fea, B_index);
        #endif
        #else

        // Sequential build (PIPO_BLOCKS < 2): results are written directly to the plain arrays
        compute1_1(scale_fea, &max_fea1, quantized_multiplier, gemm_mode_int, zero_point_lhs, zero_point_rhs,
                   first_row1, row_count1, A_fifo_fea1, col_indices_fifo_fea1, rnnz_fifo_fea1, B_accel1, C_buffer11,
                   A_buffer11);

        #if LINEAR_ENABLE == 1
        compute1_12(scale_fea, &max_fea2, quantized_multiplier, gemm_mode_int, zero_point_lhs, zero_point_rhs,
                    first_row1, row_count1, A_fifo_fea12, col_indices_fifo_fea12, rnnz_fifo_fea12, B_accel12,
                    linear_pipo);
        #endif
        #endif
        *max_fea = max_fea1; // only the GNN-path maximum is reported to the host

        #endif

        // ================ 2 / 4 threads (old code) ================
        // note: these branches call reada1 / compute1_2, which do not exist any more,
        // so FEA_THREADS = 2 or 4 does not compile
        #if FEA_THREADS == 2

        hls::write_lock<buf> C_fea11(C_buffer11);
        #if ADJ_THREADS == 2
        hls::write_lock<buf> C_fea12(C_buffer12);
        hls::write_lock<buf> C_fea22(C_buffer22);
        #endif
        hls::write_lock<buf> C_fea21(C_buffer21);

        // Load the weights once and replicate them for each thread
        for (int j = 0; j < B_WIDTH_INT; j++)
        {
            LOOP_BLOCKB: for (int i = 0; i < M_fea; i++)
            {
                #pragma HLS PIPELINE
                BTYPE B_accel_temp = B[i + j * M_fea + B_index * B_WIDTH_BLOCK * M_fea];
                B_accel1[i][j] = B_accel_temp;
                B_accel2[i][j] = B_accel_temp;
            }
        }

        int first_row1, first_row2, first_row3, first_row4;
        int row_count1, row_count2, row_count3, row_count4;

        // Split the rows evenly; the last thread also takes the remainder
        int N_fea_block = N_fea / 2;
        int N_fea_rest = N_fea % 2;
        row_count1 = N_fea_block;
        row_count2 = N_fea_block + N_fea_rest;
        first_row1 = 0;
        first_row2 = N_fea_block;

        std::cout << "Thread fea 1" << std::endl;
        reada1(gemm_mode, M_fea, first_row1, row_count1, A_fifo_fea1, col_indices_fifo_fea1, rnnz_fifo_fea1,
               B_index_loop, tail, rowPtr_fea1, columnIndex_fea1, values_fea1);
        std::cout << "Thread fea 2" << std::endl;
        reada1(gemm_mode, M_fea, first_row2, row_count2, A_fifo_fea2, col_indices_fifo_fea2, rnnz_fifo_fea2,
               B_index_loop, tail, rowPtr_fea2, columnIndex_fea2, values_fea2);

        #if ADJ_THREADS == 2
        compute1_2(gemm_mode, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_fea1,
                   col_indices_fifo_fea1, rnnz_fifo_fea1, B_accel1, C_fea11, C_fea12, B_index, B_index_loop, tail);
        compute1_2(gemm_mode, zero_point_lhs, zero_point_rhs, first_row2, row_count2, A_fifo_fea2,
                   col_indices_fifo_fea2, rnnz_fifo_fea2, B_accel2, C_fea21, C_fea22, B_index, B_index_loop, tail);
        #endif

        #if ADJ_THREADS == 1

        compute1_1(gemm_mode, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_fea1,
                   col_indices_fifo_fea1, rnnz_fifo_fea1, B_accel1, C_fea11, );

        compute1_1(gemm_mode, zero_point_lhs, zero_point_rhs, first_row2, row_count2, A_fifo_fea2,
                   col_indices_fifo_fea2, rnnz_fifo_fea2, B_accel2, C_fea21, );
        #endif

        #endif

        #if FEA_THREADS == 4

        #if ADJ_THREADS == 4

        hls::write_lock<buf> C_fea11(C_buffer11);
        hls::write_lock<buf> C_fea12(C_buffer12);
        hls::write_lock<buf> C_fea13(C_buffer13);
        hls::write_lock<buf> C_fea14(C_buffer14);
        hls::write_lock<buf> C_fea21(C_buffer21);
        hls::write_lock<buf> C_fea22(C_buffer22);
        hls::write_lock<buf> C_fea23(C_buffer23);
        hls::write_lock<buf> C_fea24(C_buffer24);
        hls::write_lock<buf> C_fea31(C_buffer31);
        hls::write_lock<buf> C_fea32(C_buffer32);
        hls::write_lock<buf> C_fea33(C_buffer33);
        hls::write_lock<buf> C_fea34(C_buffer34);
        hls::write_lock<buf> C_fea41(C_buffer41);
        hls::write_lock<buf> C_fea42(C_buffer42);
        hls::write_lock<buf> C_fea43(C_buffer43);
        hls::write_lock<buf> C_fea44(C_buffer44);

        #if GAT_ENABLE == 1
        hls::write_lock<buf> A_fea11(A_buffer11);
        hls::write_lock<buf> A_fea21(A_buffer21);
        hls::write_lock<buf> A_fea31(A_buffer31);
        hls::write_lock<buf> A_fea41(A_buffer41);
        #else
        QTYPE A_fea11[B_HEIGHT][B_WIDTH_BLOCK];
        QTYPE A_fea21[B_HEIGHT][B_WIDTH_BLOCK];
        QTYPE A_fea31[B_HEIGHT][B_WIDTH_BLOCK];
        QTYPE A_fea41[B_HEIGHT][B_WIDTH_BLOCK];
        #endif

        #endif

        #if ADJ_THREADS == 2

        hls::write_lock<buf> C_fea11(C_buffer11);
        hls::write_lock<buf> C_fea12(C_buffer12);
        hls::write_lock<buf> C_fea21(C_buffer21);
        hls::write_lock<buf> C_fea22(C_buffer22);
        hls::write_lock<buf> C_fea31(C_buffer31);
        hls::write_lock<buf> C_fea32(C_buffer32);
        hls::write_lock<buf> C_fea41(C_buffer41);
        hls::write_lock<buf> C_fea42(C_buffer42);

        #endif

        // Load and quantise the weights once, then replicate them for each thread
        for (int j = 0; j < B_WIDTH_INT; j++)
        {
            LOOP_BLOCKB: for (int i = 0; i < M_fea; i++)
            {
                #pragma HLS PIPELINE
                INTYPE BF = (INTYPE)B[i + j * M_fea + B_index * B_WIDTH_BLOCK * M_fea];
                BTYPE B_accel_temp;
                #if (INT_QUANT_W == 1)
                quantw(B_accel_temp, BF, quantization_scale_w, f_align, beta_qu);
                #else
                B_accel_temp = BF;
                #endif

                B_accel1[i][j] = B_accel_temp;
                B_accel2[i][j] = B_accel_temp;
                B_accel3[i][j] = B_accel_temp;
                B_accel4[i][j] = B_accel_temp;
            }
        }

        // read sparse matrices

        int first_row1, first_row2, first_row3, first_row4;
        int row_count1, row_count2, row_count3, row_count4;

        // Split the rows evenly; the last thread also takes the remainder
        int N_fea_block = N_fea / 4;
        int N_fea_rest = N_fea % 4;
        row_count1 = N_fea_block;
        row_count2 = N_fea_block;
        row_count3 = N_fea_block;
        row_count4 = N_fea_block + N_fea_rest;
        first_row1 = 0;
        first_row2 = N_fea_block;
        first_row3 = 2 * N_fea_block;
        first_row4 = 3 * N_fea_block;
        ITYPE max_fea1, max_fea2, max_fea3, max_fea4;

        int last_index1, last_index2, last_index3, last_index4;
        #if (COO_MODE == 0)
        reada1_csr(beta_qu, f_align, quantization_scale_fea, last_index1, stream_mode, gemm_mode, M_fea, first_row1,
                   row_count1, A_fifo_fea1, col_indices_fifo_fea1, rnnz_fifo_fea1, rowPtr_fea1, columnIndex_fea1,
                   values_fea1, values_feas1);
        reada1_csr(beta_qu, f_align, quantization_scale_fea, last_index2, stream_mode, gemm_mode, M_fea, first_row2,
                   row_count2, A_fifo_fea2, col_indices_fifo_fea2, rnnz_fifo_fea2, rowPtr_fea2, columnIndex_fea2,
                   values_fea2, values_feas2);
        reada1_csr(beta_qu, f_align, quantization_scale_fea, last_index3, stream_mode, gemm_mode, M_fea, first_row3,
                   row_count3, A_fifo_fea3, col_indices_fifo_fea3, rnnz_fifo_fea3, rowPtr_fea3, columnIndex_fea3,
                   values_fea3, values_feas3);
        reada1_csr(beta_qu, f_align, quantization_scale_fea, last_index4, stream_mode, gemm_mode, M_fea, first_row4,
                   row_count4, A_fifo_fea4, col_indices_fifo_fea4, rnnz_fifo_fea4, rowPtr_fea4, columnIndex_fea4,
                   values_fea4, values_feas4);
        #else
        reada1_coo(nnz_fea1, beta_qu, f_align, quantization_scale_fea, last_index1, stream_mode, gemm_mode, M_fea,
                   first_row1, row_count1, A_fifo_fea1, col_indices_fifo_fea1, rnnz_fifo_fea1, rowPtr_fea1,
                   columnIndex_fea1, values_fea1, values_feas1);
        reada1_coo(nnz_fea2, beta_qu, f_align, quantization_scale_fea, last_index2, stream_mode, gemm_mode, M_fea,
                   first_row2, row_count2, A_fifo_fea2, col_indices_fifo_fea2, rnnz_fifo_fea2, rowPtr_fea2,
                   columnIndex_fea2, values_fea2, values_feas2);
        reada1_coo(nnz_fea3, beta_qu, f_align, quantization_scale_fea, last_index3, stream_mode, gemm_mode, M_fea,
                   first_row3, row_count3, A_fifo_fea3, col_indices_fifo_fea3, rnnz_fifo_fea3, rowPtr_fea3,
                   columnIndex_fea3, values_fea3, values_feas3);
        reada1_coo(nnz_fea4, beta_qu, f_align, quantization_scale_fea, last_index4, stream_mode, gemm_mode, M_fea,
                   first_row4, row_count4, A_fifo_fea4, col_indices_fifo_fea4, rnnz_fifo_fea4, rowPtr_fea4,
                   columnIndex_fea4, values_fea4, values_feas4);
        #endif

        // inputs A_fifo_fea, col_indices_fifo_fea, rnnz_fifo_fea   and B_accel

        // outputs C_buffer

        // compute1 FEA * W = C

        #if ADJ_THREADS == 4

        compute1_4(scale_fea, &max_fea1, quantized_multiplier, gemm_mode, zero_point_lhs, zero_point_rhs, first_row1,
                   row_count1, A_fifo_fea1, col_indices_fifo_fea1, rnnz_fifo_fea1, B_accel1, C_fea11, C_fea12, C_fea13,
                   C_fea14, A_fea11);
        compute1_4(scale_fea, &max_fea2, quantized_multiplier, gemm_mode, zero_point_lhs, zero_point_rhs, first_row2,
                   row_count2, A_fifo_fea2, col_indices_fifo_fea2, rnnz_fifo_fea2, B_accel2, C_fea21, C_fea22, C_fea23,
                   C_fea24, A_fea21);
        compute1_4(scale_fea, &max_fea3, quantized_multiplier, gemm_mode, zero_point_lhs, zero_point_rhs, first_row3,
                   row_count3, A_fifo_fea3, col_indices_fifo_fea3, rnnz_fifo_fea3, B_accel3, C_fea31, C_fea32, C_fea33,
                   C_fea34, A_fea31);
        compute1_4(scale_fea, &max_fea4, quantized_multiplier, gemm_mode, zero_point_lhs, zero_point_rhs, first_row4,
                   row_count4, A_fifo_fea4, col_indices_fifo_fea4, rnnz_fifo_fea4, B_accel4, C_fea41, C_fea42, C_fea43,
                   C_fea44, A_fea41);

        *max_fea = max_fea1;

        #endif

        #if ADJ_THREADS == 2

        compute1_2(gemm_mode, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_fea1,
                   col_indices_fifo_fea1, rnnz_fifo_fea1, B_accel1, C_fea11, C_fea12, B_index, B_index_loop, tail);
        compute1_2(gemm_mode, zero_point_lhs, zero_point_rhs, first_row2, row_count2, A_fifo_fea2,
                   col_indices_fifo_fea2, rnnz_fifo_fea2, B_accel2, C_fea21, C_fea22, B_index, B_index_loop, tail);
        compute1_2(gemm_mode, zero_point_lhs, zero_point_rhs, first_row3, row_count3, A_fifo_fea3,
                   col_indices_fifo_fea3, rnnz_fifo_fea3, B_accel3, C_fea31, C_fea32, B_index, B_index_loop, tail);
        compute1_2(gemm_mode, zero_point_lhs, zero_point_rhs, first_row4, row_count4, A_fifo_fea4,
                   col_indices_fifo_fea4, rnnz_fifo_fea4, B_accel4, C_fea41, C_fea42, B_index, B_index_loop, tail);

        #endif
        #endif

        #if (PIPO_BLOCKS >= 2)
    } // end LOOP_FEA
    #endif
}


// ============================================================================
// Part 2: compute units of the feature stage (compute1_1, compute1_12, float_to_fix)
// (formerly compute.cpp)
// ============================================================================


// Compute units of the collect stage.
//
//   compute1_1  : C = FEA x W (GNN path). The result is re-quantised (shifted by
//                 scale_fea and cast to 1/2/4/8 bits depending on
//                 quantized_multiplier) to keep the C buffer small.
//   compute1_12 : FEA x W2 for the linear / SAGE path (result to linear_pipo).
//   float_to_fix: old helper, not called anywhere at the moment.
//
// The inner multiply-accumulate loops are the dsp_kernel_wrapper_fea / _lin
// functions (Part 3 of this file). This part handles row sequencing,
// accumulator initialisation and re-quantisation.
//
// Path selection per layer (from the model instruction):
//   gcn_path = !(linear_mode XOR sage_mode)
//     linear=0, sage=0 : GNN layer          -> compute1_1 (+ compute2_1 in the aggregate stage)
//     linear=1, sage=0 : pure linear layer  -> compute1_12 only
//     linear=1, sage=1 : SAGE layer         -> both paths


// ----------------------------------------------------------------------------
// Old helper: float to QTYPE8. Not called anywhere at the moment.
// ----------------------------------------------------------------------------
/**
 * @brief  Legacy conversion of a float value to the QTYPE8 fixed-point format.
 *
 * @param f_in    Input value.
 * @param n_bits  Number of fractional bits of the scaling factor 2^n_bits.
 * @return        f_in converted to QTYPE8 (the scale and inverse scale cancel,
 *                so the result depends only on the QTYPE8 quantisation).
 */
QTYPE8 float_to_fix(float f_in, int n_bits)
{
    float f = (1 << n_bits);
    QTYPE8 i_out = (f_in * f) * (1.0 / f);
    return i_out;
}


// ----------------------------------------------------------------------------
// compute1 (GNN path): C = FEA x W for row_count rows, SPMM_BLOCK rows at a time.
// The result is shifted by scale_fea[B_index] and stored with the bit width chosen
// by quantized_multiplier (1, 2, 4, 8 bits, otherwise QTYPE) into C_buf1.
// If GAT is enabled the same value is also stored in A_buf1 (input of the attention).
// ----------------------------------------------------------------------------
/**
 * @brief  Feature transformation C = FEA x W (GNN path) with re-quantisation.
 *
 * @param scale_fea            Per-layer right-shift applied before re-quantisation.
 * @param max_fea              [out] Maximum feature value (see note below).
 * @param quantized_multiplier Stored bit width of C: 1, 2, 4, 8, otherwise QTYPE.
 * @param model                Per-layer instruction bits (bit 1 = FEA gemm_mode,
 *                             bit 6 = linear_mode, bit 7 = sage_mode).
 * @param zero_point_lhs       Zero point of the feature values.
 * @param zero_point_rhs       Zero point of the weights.
 * @param first_row            First feature row (not used).
 * @param row_count            Number of feature rows (graph nodes) to process.
 * @param A_fifo               Non-zero feature values, in row order.
 * @param col_indices_fifo     Column index of each feature value.
 * @param rnnz_fifo            Number of non-zeros in each feature row.
 * @param B_accel              On-chip weight matrix W.
 * @param C_buf1               [out] C = FEA x W, consumed by loop_adj.
 * @param A_buf1               [out] Copy of C for the attention stage (GAT builds).
 * @param B_index              Index of the layer being processed.
 *
 * @note *max_fea is reset to 0 inside the output loop and is not updated
 *       afterwards, so this function always reports 0.
 */
void compute1_1(STYPE scale_fea[5], ITYPE *max_fea, int quantized_multiplier, ap_uint<1> model[5][8],
                ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, int first_row, int row_count,
                hls::stream<FTYPE> &A_fifo, hls::stream<int> &col_indices_fifo, hls::stream<int> &rnnz_fifo,
                BTYPE B_accel[B_HEIGHT][B_WIDTH_BLOCK], QTYPE C_buf1[B_HEIGHT][B_WIDTH_BLOCK],
                QTYPE A_buf1[B_HEIGHT][B_WIDTH_BLOCK], int B_index)
{
    ITYPE acc[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc complete

    ITYPE acc2[B_WIDTH_BLOCK][SPMM_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc2 complete dim=0 // all dimensions are partitioned

    int B_WIDTH_INT;

    B_WIDTH_INT = B_WIDTH_BLOCK;

    // Decode the layer instruction
    bool gemm_mode;
    gemm_mode = model[B_index][1];

    bool linear_mode;

    linear_mode = model[B_index][6];

    bool sage_mode;

    sage_mode = model[B_index][7];

    bool gcn_path = !(linear_mode ^ sage_mode);

    if (gcn_path == 1)
    {
        // SPMM_BLOCK rows per iteration
        for (int A_index = 0; A_index < row_count; A_index += SPMM_BLOCK)
        {
            #pragma HLS dataflow

            // computing

            // Clear the accumulators of all rows in the block

            LOOP_ACC21: for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                #pragma HLS UNROLL
                LOOP_ACC22: for (int i = 0; i < SPMM_BLOCK; i++)
                {
                    #pragma HLS UNROLL
                    acc2[j][i] = 0;
                }
            }

            int rnnz[SPMM_BLOCK];

            // rnnz[i] = total non-zeros of rows 0..i of this block
            rnnz[0] = rnnz_fifo.read();

            int rnnz_temp;

            LOOP_RNNZ_SPMM: for (int i = 1; i < SPMM_BLOCK; i++)
            {
                #pragma HLS PIPELINE II=2
                // Rows past the end of the matrix contribute no non-zeros
                if ((A_index + i) < row_count)
                    rnnz_temp = rnnz_fifo.read();
                else
                    rnnz_temp = 0;
                rnnz[i] = rnnz_temp + rnnz[i - 1];
            }

            // acc2[j][i] = row i of FEA x W
            dsp_kernel_wrapper_fea(gemm_mode, rnnz, A_fifo, col_indices_fifo, B_accel, zero_point_lhs, zero_point_rhs,
                                   acc2);

            // Re-quantise and store every element of the block
            LOOP_C_BUF1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                #pragma HLS UNROLL
                if (j < B_WIDTH_INT)
                {
                    // Range tracking for quantisation analysis (C simulation only)
                    #ifdef simulation
                    if (acc2[j] < acc2_fea_min)
                        acc2_fea_min = acc2[j];
                    else if (acc2[j] > acc2_fea_max)
                        acc2_fea_max = acc2[j];
                    #endif
                    LOOP_C_BUF2: for (int i = 0; i < SPMM_BLOCK; i++)
                    {
                        #pragma HLS UNROLL
                        ITYPE cur_val = ITYPE(acc2[j][i]); // not used further

                        *max_fea = 0; // maximum tracking disabled for the GNN path

                        // re-quantize: shift by scale_fea and cast to 1, 2, 4, 8 or 16 bits
                        ap_fixed<32, 16> acc2_temp_1 = acc2[j][i];

                        // All candidate formats are computed in parallel; the multiplexer
                        // below selects one at run time, so no re-synthesis is needed
                        // to change the bit width
                        QTYPE1 acc2_temp_1_1 = QTYPE1(acc2_temp_1 >> scale_fea[B_index]);
                        QTYPE2 acc2_temp_1_2 = QTYPE2(acc2_temp_1 >> scale_fea[B_index]);
                        QTYPE4 acc2_temp_1_4 = QTYPE4(acc2_temp_1 >> scale_fea[B_index]);
                        QTYPE8 acc2_temp_1_8 = QTYPE8(acc2_temp_1 >> scale_fea[B_index]);
                        QTYPE acc2_temp_1_16 = QTYPE(acc2_temp_1 >> scale_fea[B_index]);

                        #if GAT_ENABLE == 1

                        // pick the stored bit width with quantized_multiplier (GAT build: also keep a copy for the attention)
                        if (quantized_multiplier == 1)
                        {
                            #if (qbits == 1)
                            C_buf1[A_index + i][j].range(0, 0) = acc2_temp_1_2
                                [1]; // need to use range to avoid rounding otherwise a bit 1 becomes 0 since only 0 and -1 are possible in the target.
                            A_buf1[A_index + i][j].range(0, 0) = acc2_temp_1_2[1];
                            #else
                            // Force the LSB to 1 so that the 2-bit value encodes a binary {-1, +1} level
                            acc2_temp_1_2[0] = 1;
                            C_buf1[A_index + i][j] = acc2_temp_1_2;
                            A_buf1[A_index + i][j] = acc2_temp_1_2;
                            #endif
                        }
                        else if (quantized_multiplier == 2)
                        {
                            C_buf1[A_index + i][j] = acc2_temp_1_2;
                            A_buf1[A_index + i][j] = acc2_temp_1_2;
                        }
                        else if (quantized_multiplier == 4)
                        {
                            C_buf1[A_index + i][j] = acc2_temp_1_4;
                            A_buf1[A_index + i][j] = acc2_temp_1_4;
                        }
                        else if (quantized_multiplier == 8)
                        {
                            C_buf1[A_index + i][j] = acc2_temp_1_8;
                            A_buf1[A_index + i][j] = acc2_temp_1_8;
                        }
                        else
                        {
                            C_buf1[A_index + i][j] = acc2_temp_1_16;
                            A_buf1[A_index + i][j] = acc2_temp_1_16;
                        }

                        #else

                        // pick the stored bit width with quantized_multiplier
                        if (quantized_multiplier == 1)
                        {
                            #if (qbits == 1)
                            C_buf1[A_index + i][j] = acc2_temp_1_1;
                            #else
                            // Force the LSB to 1 so that the 2-bit value encodes a binary {-1, +1} level
                            acc2_temp_1_2[0] = 1;
                            C_buf1[A_index + i][j] = acc2_temp_1_2;
                            #endif
                        }
                        else if (quantized_multiplier == 2)
                            C_buf1[A_index + i][j] = acc2_temp_1_2;
                        else if (quantized_multiplier == 4)
                            C_buf1[A_index + i][j] = acc2_temp_1_4;
                        else if (quantized_multiplier == 8)
                            C_buf1[A_index + i][j] = acc2_temp_1_8;

                        else
                        {
                            C_buf1[A_index + i][j] = acc2_temp_1_16;
                        }

                        #endif

                    } // c_buf loop2
                } // c_buf loop1

            } // j < B_WIDTH_BLOCK

        } // A_index loop
    } // linear_mode
}

// linear operator

// ----------------------------------------------------------------------------
// compute1 (linear path): FEA x W2 for row_count rows, stored in linear_pipo
// (re-quantized like compute1_1, with quantized_multiplierl).
// ----------------------------------------------------------------------------
/**
 * @brief  Linear-path transformation FEA x W2 with re-quantisation.
 *
 * @param scale_fea             Per-layer right-shift applied before re-quantisation.
 * @param max_fea               [out] Running maximum of the linear-path outputs.
 * @param quantized_multiplierl Stored bit width: 2, 4, 8, otherwise QLTYPE.
 * @param model                 Per-layer instruction bits (bit 1 = FEA gemm_mode,
 *                              bit 6 = linear_mode).
 * @param zero_point_lhs        Zero point of the feature values.
 * @param zero_point_rhs        Zero point of the weights.
 * @param first_row             First feature row (not used).
 * @param row_count             Number of feature rows (graph nodes) to process.
 * @param A_fifo, col_indices_fifo, rnnz_fifo  Sparse feature stream (linear path).
 * @param B_accel               On-chip linear weight matrix W2.
 * @param linear_pipo           [out] FEA x W2, consumed by writec in loop_adj.
 * @param B_index               Index of the layer being processed.
 *
 * @note Processes one row per iteration (no SPMM blocking).
 */
void compute1_12(STYPE scale_fea[5], ITYPE *max_fea, int quantized_multiplierl, ap_uint<1> model[5][8],
                 ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, int first_row, int row_count,
                 hls::stream<LTYPE> &A_fifo, hls::stream<int> &col_indices_fifo, hls::stream<int> &rnnz_fifo,
                 BLTYPE B_accel[B_HEIGHT][B_WIDTH_BLOCK], QLTYPE linear_pipo[B_HEIGHT][B_WIDTH_BLOCK], int B_index)
{
    ITYPE acc[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc complete

    ITYPE acc2[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc2 complete // all dimensions are partitioned

    int B_WIDTH_INT;

    B_WIDTH_INT = B_WIDTH_BLOCK;

    // Decode the layer instruction
    bool gemm_mode;
    gemm_mode = model[B_index][1];

    bool linear_mode;

    linear_mode = model[B_index][6];

    // The linear path is active for pure linear and SAGE layers
    if (linear_mode == 1)
    {
        for (int A_index = 0; A_index < row_count; A_index++)
        {
            // computing

            LOOP_ACC21: for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                #pragma HLS UNROLL
                acc2[j] = 0;
            }

            int rnnz;

            rnnz = rnnz_fifo.read();

            // acc2[j] = row A_index of FEA x W2
            dsp_kernel_wrapper_lin(gemm_mode, rnnz, A_fifo, col_indices_fifo, B_accel, zero_point_lhs, zero_point_rhs,
                                   acc2);

            LOOP_C_BUF1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                #pragma HLS UNROLL
                if (j < B_WIDTH_INT)
                {
                    #ifdef simulation
                    if (acc2[j] < acc2_fea_min)
                        acc2_fea_min = acc2[j];
                    else if (acc2[j] > acc2_fea_max)
                        acc2_fea_max = acc2[j];
                    #endif

                    ITYPE cur_val = ITYPE(acc2[j]);

                    // Track the maximum output value (reported to the host)
                    if (cur_val > *max_fea)
                    {
                        *max_fea = cur_val;
                    }

                    // re-quantize and store in linear_pipo (bit width from quantized_multiplierl)
                    ap_fixed<32, 16> acc2_temp_1 = acc2[j];

                    QTYPE2 acc2_temp_1_2 = QTYPE2(acc2_temp_1 >> scale_fea[B_index]);
                    QTYPE4 acc2_temp_1_4 = QTYPE4(acc2_temp_1 >> scale_fea[B_index]);
                    QTYPE8 acc2_temp_1_8 = QTYPE8(acc2_temp_1 >> scale_fea[B_index]);
                    QLTYPE acc2_temp_1_16 = QLTYPE(acc2_temp_1 >> scale_fea[B_index]);

                    if (quantized_multiplierl == 2)
                        linear_pipo[A_index][j] = acc2_temp_1_2;
                    else if (quantized_multiplierl == 4)
                        linear_pipo[A_index][j] = acc2_temp_1_4;
                    else if (quantized_multiplierl == 8)
                        linear_pipo[A_index][j] = acc2_temp_1_8;
                    else
                        linear_pipo[A_index][j] = acc2_temp_1_16;

                } // c_buf loop

            } // j < B_WIDTH_BLOCK

        } // A_index loop
    }
}


// ============================================================================
// Part 3: row-level wrappers of the feature stage (dsp_kernel_wrapper_fea / _lin)
// (formerly dsp_kernel_wrappers.cpp)
// ============================================================================


// Row-level wrappers around the DSP kernels.
//
// A wrapper computes the result of ONE output row (or SPMM_BLOCK rows):
// it reads the M non-zeros of the row from A_fifo / col_indices_fifo, calls a
// dsp_kernel for each of them and adds everything into acc2:
//
//     acc2[j] = sum over non-zeros k of  A[row][col_k] * B[col_k][j]
//
//   dsp_kernel_wrapper_fea   : FEA x W   (compute1_1)  - supports SPMM_BLOCK rows
//   dsp_kernel_wrapper_lin   : FEA x W2  (compute1_12, linear path)
//   dsp_kernel_wrapper_adj_1 : ADJ x C   (compute2_1, single thread)
//   dsp_kernel_wrapper_adj_2 / _4 : multi-thread versions (B split in 2 / 4 blocks)
// (the _fea / _lin wrappers are in sgrace_collect.cpp, the _adj_* wrappers in
//  sgrace_aggregate.cpp)
//
// Each wrapper has two implementations:
//   - FLOAT / HALF : the floating-point adder has a latency of several cycles,
//                    so FADD_LATENCY_* independent partial accumulators are
//                    used and reduced at the end. This keeps one non-zero per
//                    clock cycle despite the adder latency.
//   - FIXEDPOINT   : integer/fixed-point adders complete in one cycle, so a
//                    single accumulator per column is sufficient (default build).
//
// SPMM blocking: when several rows are processed together, M[z] holds the
// cumulative number of non-zeros up to and including row z. Non-zero i
// belongs to row z when M_aux[z] <= i < M_aux[z+1], with M_aux[0] = 0.
//
// Note: the accumulators in acc2 are not cleared here; the caller must
// initialise them before each call.


// ----------------------------------------------------------------------------
// SPMM_BLOCK output rows of FEA x W.
// M[z] = running total of non-zeros up to row z, so non-zero i belongs to
// row z when M_aux[z] <= i < M_aux[z+1].
// ----------------------------------------------------------------------------
/**
 * @brief  Accumulate SPMM_BLOCK output rows of FEA x W (GNN path).
 *
 * @param gemm_mode        FEA gemm_mode of the layer (not used here).
 * @param M                Cumulative non-zero counts of the SPMM_BLOCK rows.
 * @param A_fifo           Feature values of the block, in row order.
 * @param col_indices_fifo Column index of each value (selects the row of W).
 * @param b_block          Weight matrix W.
 * @param zero_point_lhs   Zero point of the feature values.
 * @param zero_point_rhs   Zero point of the weights.
 * @param acc2             [in,out] Accumulators, indexed [column][row in block].
 */
void dsp_kernel_wrapper_fea(bool gemm_mode, int M[SPMM_BLOCK], hls::stream<FTYPE> &A_fifo,
                            hls::stream<int> &col_indices_fifo, BTYPE b_block[B_HEIGHT / 4][B_WIDTH_BLOCK],
                            ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK][SPMM_BLOCK])
{
    // ---- FLOAT / HALF build ----
    #if defined FLOAT || defined HALF

    // One partial accumulator per adder pipeline stage: consecutive non-zeros
    // update different accumulators, hiding the floating-point adder latency
    ITYPE acc_part[FADD_LATENCY_FEA][B_WIDTH_BLOCK][SPMM_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_part complete dim=0 // partition all dimensions

    // Output of the DSP kernel for the current non-zero
    ITYPE acc_float[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_float complete

    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL

        acc_float[j] = 0;
    }

    RESET_ACC_LOOP_SPMM: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int l = 0; l < FADD_LATENCY_FEA; l++)
        {
            #pragma HLS UNROLL
            for (int z = 0; z < SPMM_BLOCK; z++)
            {
                #pragma HLS UNROLL
                acc_part[l][j][z] = 0;
            }
        }
    }

    // BM = total non-zeros of the block; M_aux = row boundaries, with M_aux[0] = 0
    int BM = M[SPMM_BLOCK - 1];

    int M_aux[SPMM_BLOCK + 1]; // store the different number of nonzeros intervals
    M_aux[0] = 0;
    for (int j = 1; j < SPMM_BLOCK + 1; j++)
    {
        #pragma HLS UNROLL
        M_aux[j] = M[j - 1];
    }

    // Each iteration processes FADD_LATENCY non-zeros, one per partial accumulator
    DSP_LOOP_SPMM: for (int k = 0; k < BM; k += FADD_LATENCY_FEA)
    {
        #pragma HLS PIPELINE II=FADD_LATENCY_FEA

        DSP_LOOP_SPMM2: for (int i = 0; i < FADD_LATENCY_FEA; i++)
        {
            DTYPE v;
            int ci;
            if ((k + i) < BM) // avoid trying to read empty FIFO that only contains BM elements
            {
                v = A_fifo.read();
                ci = col_indices_fifo.read();
            }
            else
            {
                v = 0;
                ci = 0;
            }

            dsp_kernel_float_fea(v, b_block, ci, zero_point_lhs, zero_point_rhs, acc_float);

            // Add the product to the partial accumulator of the row it belongs to
            SPMM_BLOCK_LOOP1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                #pragma HLS UNROLL
                SPMM_BLOCK_LOOP2: for (int z = 0; z < SPMM_BLOCK; z++)
                {
                    #pragma HLS PIPELINE II=1
                    if ((k + i) >= M_aux[z] && (k + i) < M_aux[z + 1])
                        acc_part[i][j][z] += acc_float[j];
                } // z loop
            } // j loop

        } // i loop

    } // k loop

    // Reduce the partial accumulators into acc_part[0]
    ACC_PART1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        ACC_PART2: for (int z = 0; z < SPMM_BLOCK; z++)
        {
            #pragma HLS UNROLL
            ACC_PART3: for (int l = 1; l < FADD_LATENCY_FEA; l++)
            {
                #pragma HLS PIPELINE II=1
                acc_part[0][j][z] += acc_part[l][j][z];
            }
        }
    }

    // Write the final sums to the output accumulators
    ACC_PART_FLOAT1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        ACC_PART_FLOAT2: for (int z = 0; z < SPMM_BLOCK; z++)
        {
            #pragma HLS UNROLL
            FTYPE acc_part_float = acc_part[0][j][z];
            acc2[j][z] = acc_part_float;
        }
    }

    #endif

    // ---- FIXEDPOINT build (default) ----
    #ifdef FIXEDPOINT

    // Product of the current non-zero with one row of B, one element per column
    ITYPE acc[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc complete
    // Map the accumulation adders to DSP slices
    #pragma HLS bind_op variable=acc op=add impl=dsp

    // BM = total non-zeros of the block; M_aux = row boundaries, with M_aux[0] = 0
    int BM = M[SPMM_BLOCK - 1];

    int M_aux[SPMM_BLOCK + 1]; // store the different number of nonzeros intervals
    M_aux[0] = 0;
    for (int j = 1; j < SPMM_BLOCK + 1; j++)
    {
        #pragma HLS UNROLL
        M_aux[j] = M[j - 1];
    }

    // one non-zero per clock; it is added to the row z it belongs to
    DSP_LOOP_SPMM: for (int i = 0; i < BM; i++)
    {
        #pragma HLS PIPELINE

        FTYPE v = A_fifo.read();

        int ci;
        ci = col_indices_fifo.read();

        dsp_kernel_int_fea(v, b_block, ci, zero_point_lhs, zero_point_rhs, acc);

        for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS UNROLL
            for (int z = 0; z < SPMM_BLOCK; z++)
            {
                #pragma HLS UNROLL
                if (i >= M_aux[z] && i < M_aux[z + 1])
                    acc2[j][z] += acc[j];
            } // z loop

        } // j loop

    } // i loop

    #endif
}

// ----------------------------------------------------------------------------
// One output row of FEA x W2 (linear path). M = non-zeros in this row.
// ----------------------------------------------------------------------------
/**
 * @brief  Accumulate one output row of FEA x W2 (linear path).
 *
 * @param gemm_mode        FEA gemm_mode of the layer (not used here).
 * @param M                Number of non-zeros in the feature row.
 * @param A_fifo           Feature values of the row (linear-path format).
 * @param col_indices_fifo Column index of each value (selects the row of W2).
 * @param b_block          Linear weight matrix W2.
 * @param zero_point_lhs   Zero point of the feature values.
 * @param zero_point_rhs   Zero point of the weights.
 * @param acc2             [in,out] Row accumulator, one element per column.
 */
void dsp_kernel_wrapper_lin(bool gemm_mode, int M, hls::stream<LTYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                            BLTYPE b_block[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<8> zero_point_lhs,
                            ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK])
{
    // ---- FLOAT / HALF build ----
    #if defined FLOAT || defined HALF

    // One partial accumulator per adder pipeline stage: consecutive non-zeros
    // update different accumulators, hiding the floating-point adder latency
    ITYPE acc_part[FADD_LATENCY_FEA][B_WIDTH_BLOCK][SPMM_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_part complete dim=0 // partition all dimensions

    // Output of the DSP kernel for the current non-zero
    ITYPE acc_float[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_float complete

    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL

        acc_float[j] = 0;
    }

    RESET_ACC_LOOP_SPMM: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int l = 0; l < FADD_LATENCY_FEA; l++)
        {
            #pragma HLS UNROLL
            for (int z = 0; z < SPMM_BLOCK; z++)
            {
                #pragma HLS UNROLL
                acc_part[l][j][z] = 0;
            }
        }
    }

    // BM = total non-zeros of the block; M_aux = row boundaries, with M_aux[0] = 0
    int BM = M[SPMM_BLOCK - 1];

    int M_aux[SPMM_BLOCK + 1]; // store the different number of nonzeros intervals
    M_aux[0] = 0;
    for (int j = 1; j < SPMM_BLOCK + 1; j++)
    {
        #pragma HLS UNROLL
        M_aux[j] = M[j - 1];
    }

    // Each iteration processes FADD_LATENCY non-zeros, one per partial accumulator
    DSP_LOOP_SPMM: for (int k = 0; k < BM; k += FADD_LATENCY_FEA)
    {
        #pragma HLS PIPELINE II=FADD_LATENCY_FEA

        DSP_LOOP_SPMM2: for (int i = 0; i < FADD_LATENCY_FEA; i++)
        {
            DTYPE v;
            int ci;
            if ((k + i) < BM) // avoid trying to read empty FIFO that only contains BM elements
            {
                v = A_fifo.read();
                ci = col_indices_fifo.read();
            }
            else
            {
                v = 0;
                ci = 0;
            }

            dsp_kernel_float_fea(v, b_block, ci, zero_point_lhs, zero_point_rhs, acc_float);

            // Add the product to the partial accumulator of the row it belongs to
            SPMM_BLOCK_LOOP1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                #pragma HLS UNROLL
                SPMM_BLOCK_LOOP2: for (int z = 0; z < SPMM_BLOCK; z++)
                {
                    #pragma HLS PIPELINE II=1
                    if ((k + i) >= M_aux[z] && (k + i) < M_aux[z + 1])
                        acc_part[i][j][z] += acc_float[j];
                } // z loop
            } // j loop

        } // i loop

    } // k loop

    // Reduce the partial accumulators into acc_part[0]
    ACC_PART1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        ACC_PART2: for (int z = 0; z < SPMM_BLOCK; z++)
        {
            #pragma HLS UNROLL
            ACC_PART3: for (int l = 1; l < FADD_LATENCY_FEA; l++)
            {
                #pragma HLS PIPELINE II=1
                acc_part[0][j][z] += acc_part[l][j][z];
            }
        }
    }

    // Write the final sums to the output accumulators
    ACC_PART_FLOAT1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        ACC_PART_FLOAT2: for (int z = 0; z < SPMM_BLOCK; z++)
        {
            #pragma HLS UNROLL
            FTYPE acc_part_float = acc_part[0][j][z];
            acc2[j][z] = acc_part_float;
        }
    }

    #endif

    // ---- FIXEDPOINT build (default) ----
    #ifdef FIXEDPOINT

    // Product of the current non-zero with one row of B, one element per column
    ITYPE acc[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc complete
    // Map the accumulation adders to DSP slices
    #pragma HLS bind_op variable=acc op=add impl=dsp

    // one non-zero per clock: read value + column, multiply with row W2[ci], accumulate
    DSP_LOOP_SPMM: for (int i = 0; i < M; i++)
    {
        #pragma HLS PIPELINE

        LTYPE v = A_fifo.read();

        int ci;
        ci = col_indices_fifo.read();

        dsp_kernel_int_lin(v, b_block, ci, zero_point_lhs, zero_point_rhs, acc);

        for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS UNROLL
            acc2[j] += acc[j];

        } // j loop

    } // i loop

    #endif
}


// ============================================================================
// Part 4: DSP multiply kernels of the feature stage (dsp_kernel_float_fea, dsp_kernel_int_fea / _lin)
// (formerly dsp_kernels.cpp)
// ============================================================================


// Inner multiply kernels (the "DSP" level).
//
// Each kernel takes ONE non-zero value a_value of the sparse matrix and the row
// b_row of the dense matrix B (b_block), and multiplies a_value with every
// column of that row:   acc[j] = a_value * B[b_row][j]   for j = 0..B_WIDTH_BLOCK-1
// The wrappers call these kernels once per non-zero and add the results
// together to build one output row.
//
//   *_float_* : versions for FLOAT / HALF builds (not used in FIXEDPOINT build)
//   *_int_*   : versions for the FIXEDPOINT build (the default)
//   *_adj_N   : for ADJ x (FEA x W). B is split in N blocks (multi-thread builds),
//               block_size tells which block holds row b_row.  (sgrace_aggregate.cpp)
//   *_fea     : for FEA x W   (GNN weights)                  (sgrace_collect.cpp)
//   *_lin     : for FEA x W2  (linear / SAGE weights)        (sgrace_collect.cpp)
// In 1-bit mode (qbits == 1) a stored bit 0 means +0.5 and bit 1 means -0.5.
//
// Common parameters:
//   a_value        Non-zero value of the sparse operand (FEA or ADJ).
//   b_block*       Dense operand (W, W2 or C), indexed [row][column].
//   b_row          Row of the dense operand to use (column index of a_value).
//   block_size     Number of rows per block in the multi-block variants.
//   zero_point_lhs, zero_point_rhs
//                  Zero points of the two operands (not used by these kernels;
//                  kept for interface compatibility).
//   acc            [out] One product per column of the dense operand.
//
// Multi-block variants (_adj_2, _adj_4): the dense operand is distributed
// over several memories. The block holding b_row is selected by comparing
// b_row with multiples of block_size; all blocks are read in parallel and a
// multiplexer (switch on sel_block) selects the result.


// ----------------------------------------------------------------------------
// FLOAT build: acc[j] = a_value * B[b_row][j] for FEA x W.
// ----------------------------------------------------------------------------
/**
 * @brief  Floating-point product of one feature value with one row of W.
 */
void dsp_kernel_float_fea(ATYPE a_value, BTYPE b_block[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row,
                          ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK])
{
    // Inline into the calling wrapper so the products are scheduled within its pipeline
    #pragma HLS INLINE

    // One product per column of the dense operand
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        BTYPE b_val = b_block[b_row][j];
        ATYPE a_val = a_value;
        acc[j] = (ITYPE)a_val * (ITYPE)b_val;

    } // j loop
}


// ----------------------------------------------------------------------------
// FIXEDPOINT: acc[j] = a_value * W[b_row][j]  (one non-zero of FEA times one row of W).
// ----------------------------------------------------------------------------
/**
 * @brief  Fixed-point product of one feature value with one row of W (default build).
 */
void dsp_kernel_int_fea(FTYPE a_value, BTYPE b_block[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<32> b_row,
                        ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK])
{
    // One product per column of the dense operand
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        FTYPE a_val = a_value;
        BTYPE b_val =
            b_block[b_row][j]; // only one value of B in each row. This is the result of the first matrix mult.

        // Widen both operands to the accumulator type before multiplying
        ITYPE b_val_i;
        ITYPE a_val_i;

        // 1-bit mode: decode the stored bit into the value +0.5 or -0.5
        #if (qbits == 1)
        if (b_val == 0)
            b_val_i = (ITYPE)(0.5);
        else
            b_val_i = (ITYPE)(-0.5);
        #else
        b_val_i = (ITYPE)b_val;
        #endif
        a_val_i = (ITYPE)a_val;

        ITYPE acc_i = a_val_i * b_val_i;
        acc[j] = acc_i;

    } // j loop
}

// ----------------------------------------------------------------------------
// FIXEDPOINT: acc[j] = a_value * W2[b_row][j]  (linear path).
// ----------------------------------------------------------------------------
/**
 * @brief  Fixed-point product of one feature value with one row of W2 (linear path, default build).
 */
void dsp_kernel_int_lin(LTYPE a_value, BLTYPE b_block[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<32> b_row,
                        ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK])
{
    // One product per column of the dense operand
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        LTYPE a_val = a_value;
        BLTYPE b_val =
            b_block[b_row][j]; // only one value of B in each row. This is the result of the first matrix mult.

        // Widen both operands to the accumulator type before multiplying
        ITYPE b_val_i;
        ITYPE a_val_i;
        b_val_i = (ITYPE)b_val;
        a_val_i = (ITYPE)a_val;

        ITYPE acc_i = a_val_i * b_val_i;
        acc[j] = acc_i;

    } // j loop
}
