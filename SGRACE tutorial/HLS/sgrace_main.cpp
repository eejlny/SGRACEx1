/*
==============================================================================
* This file is part of the SGRACE GNN accelerator
* has been written at Linkoping/UPM University
* Author : Jose Nunez-Yanez
*Copyright (C) 2026 Jose Nunez-Yanez
*Licensed under the MIT license. See LICENSE file in the project root for details
===============================================================================
*/

// Top level of the SGRACE kernel.
//
// Call order:
//   kernelmult1    (software wrapper: sets default values, prints some outputs)
//    -> mmult_top     (HARDWARE TOP: all #pragma HLS INTERFACE ports are here)
//        -> mmult_wrapper (creates the buffers between the stages)
//            -> loop_fea    FEA x W  for every layer              (sgrace_collect.cpp)
//            -> loop_adj2   attention + ADJ x (FEA x W) + output  (sgrace_aggregate.cpp)
//
// The "model" instruction (one 8-bit word per layer) selects what each layer does:
//   bit 0 : ADJ gemm_mode   (1 = adjacency is dense)
//   bit 1 : FEA gemm_mode   (1 = features are dense)
//   bit 2 : output stream   (1 = write result to AXI stream, 0 = to DDR)
//   bit 3 : input stream    (1 = read features from AXI stream, 0 = from DDR)
//   bit 4 : relu            (1 = apply ReLU with threshold srelu)
//   bit 5 : gat_mode        (1 = GAT attention layer)
//   bit 6 : linear_mode     (1 = linear path FEA x W2 is enabled)
//   bit 7 : sage_mode       (1 = SAGE layer: GNN path + linear path)
//
// This file also holds the FIFO profiling counters and the check_fifo_* helpers
// (debug helpers, not called at the moment). They stay in this file because the
// counters are static and are also reset in mmult_top.
//
// All other functions are in the other .cpp files and declared in sgrace_core.h:
//   sgrace_collect.cpp    collect stage   (FEA x W)
//   sgrace_aggregate.cpp  aggregate stage (attention + ADJ x C)
//   sgrace_read_write.cpp matrix readers, quantisers and output writers

/**
 * @file    sgrace_main.cpp
 * @brief   Top-level entry points of the SGRACE GNN accelerator kernel.
 *
 * Contents of this translation unit:
 *   - Static FIFO profiling counters used for stream-occupancy analysis.
 *   - check_fifo_0 / check_fifo_1 / check_fifo_2 : optional non-blocking
 *     stream pass-through stages that collect profiling statistics.
 *   - mmult_wrapper : instantiates the inter-stage ping-pong buffers and
 *     connects the two DATAFLOW processes (loop_fea and loop_adj2).
 *   - mmult_top     : synthesisable HLS top function; defines the complete
 *     AXI interface of the IP core and stages per-layer parameters.
 *   - kernelmult1   : host/testbench convenience wrapper around mmult_top.
 *
 * Types (ITYPE, INTYPE, INTYPES, OUTTYPE, ASTYPE, STYPE, buf, bufl) and
 * compile-time constants (PIPO_BLOCKS, BLOCK, SBLOCK, SBLOCK_LIN) are
 * defined in sgrace_main.h and sgrace_core.h.
 */

#include "sgrace_core.h"

// ============================================================================
// Profiling state
// ----------------------------------------------------------------------------
// One set of counters per check_fifo_* instance (suffix _0, _1, _2):
//   fifo_full_N  : cycles in which a write to the output stream was rejected
//   fifo_empty_N : cycles in which a read from the input stream returned no data
//   fifo_read_N  : number of successful reads from the input stream
//   fifo_write_N : number of successful writes to the output stream
//   fifo_cycle_N : total number of loop iterations (approximate cycle count)
// 64-bit width prevents overflow on long runs with large graphs.
// ============================================================================

// FIFO profiling counters (reset in mmult_top, counted in check_fifo_*)
static ap_int<64> fifo_full_0;
static ap_int<64> fifo_full_1;
static ap_int<64> fifo_full_2;
static ap_int<64> fifo_empty_0;
static ap_int<64> fifo_empty_1;
static ap_int<64> fifo_empty_2;
static ap_int<64> fifo_read_0;
static ap_int<64> fifo_read_1;
static ap_int<64> fifo_read_2;
static ap_int<64> fifo_write_0;
static ap_int<64> fifo_write_1;
static ap_int<64> fifo_write_2;
static ap_int<64> fifo_cycle_0;
static ap_int<64> fifo_cycle_1;
static ap_int<64> fifo_cycle_2;

// FIFO helper/check stages (check_fifo_*)
// ----------------------------------------------------------------------------
// Debug helper: copies A_fifo to A_fifo_out and counts full/read/write events. Not called.
// ----------------------------------------------------------------------------
/**
 * @brief  Non-blocking stream pass-through with occupancy profiling (instance 0).
 *
 * Moves a_values elements from A_fifo to A_fifo_out using only non-blocking
 * accesses, so that back-pressure from the consumer can be observed and
 * counted instead of stalling the pipeline. A one-element holding register
 * (data_buffer) retains a value whose write was rejected until it can be
 * forwarded.
 *
 * @param a_values    Number of elements expected on the input stream.
 * @param A_fifo      Input stream (producer side).
 * @param A_fifo_out  Output stream (consumer side).
 *
 * @note Updates fifo_cycle_0, fifo_read_0, fifo_write_0 and fifo_full_0.
 */

void check_fifo_0(int a_values, hls::stream<ITYPE> &A_fifo, hls::stream<ITYPE> &A_fifo_out)
{
    ITYPE data_buffer;        // holding register for one pending element
    int data_count = 0;       // number of elements consumed from A_fifo
    bool loop_done = 0;       // reserved, currently unused
    bool data_in_buffer = 0; // data exits in data_buffer
    
    // Continue while input elements remain, or while the holding register is idle
    while ((data_count < a_values) || data_in_buffer == 0)
    {
        #pragma HLS PIPELINE
        fifo_cycle_0++;
        if (data_in_buffer == 0) // data_buffer empty
        {
            // Attempt to fetch a new element and forward it immediately
            if (A_fifo.read_nb(data_buffer) == 1)
            {
                fifo_read_0++;
                data_count++;
                if (A_fifo_out.write_nb(data_buffer) == 0)
                {
                    fifo_full_0++;
                    data_in_buffer = 1; // fifo full and data stored in data_in_buffer
                }
                else
                {
                    fifo_write_0++;
                }
            }
            else
            {
            }
        }
        else // data_buffer not empty
        {
            // Retry the pending write; on success, refill the holding register
            if (A_fifo_out.write_nb(data_buffer) == 1)
            {
                fifo_write_0++;
                if (A_fifo.read_nb(data_buffer) == 0)
                {
                    data_in_buffer = 0; // data_buffer empty
                }
                else
                {
                    fifo_read_0++;
                    data_count++;
                }
            }
            else
            {
                fifo_full_0++;
            }
        }
    }
}


// ----------------------------------------------------------------------------
// Debug helper: copies C_fifo to C_fifo_out and counts full/empty events. Not called.
// ----------------------------------------------------------------------------
/**
 * @brief  Non-blocking stream pass-through with occupancy profiling (instance 2).
 *
 * Forwards exactly N elements from C_fifo to C_fifo_out. In addition to the
 * statistics collected by check_fifo_0, this instance also records
 * input-starvation events (fifo_empty_2). An element is counted only once it
 * has been successfully written to the output stream.
 *
 * @param N           Number of elements to forward.
 * @param C_fifo      Input stream (producer side).
 * @param C_fifo_out  Output stream (consumer side).
 *
 * @note Updates fifo_cycle_2, fifo_read_2, fifo_write_2, fifo_full_2 and fifo_empty_2.
 */

 void check_fifo_2(int N, hls::stream<ITYPE> &C_fifo, hls::stream<ITYPE> &C_fifo_out)
{
    ITYPE data_buffer;        // holding register for one pending element
    int data_count = 0;       // number of elements written to C_fifo_out
    bool data_in_buffer = 0; // data exits in data_buffer

    // Terminate once N elements have been delivered to the consumer
    while (data_count < N)
    {
        #pragma HLS PIPELINE
        fifo_cycle_2++;
        if (data_in_buffer == 0) // data_buffer empty
        {
            // Attempt to fetch a new element and forward it immediately
            if (C_fifo.read_nb(data_buffer) == 1)
            {
                fifo_read_2++;
                if (C_fifo_out.write_nb(data_buffer) == 0)
                {
                    fifo_full_2++;
                    data_in_buffer = 1; // fifo full and data stored in data_in_buffer
                }
                else
                {
                    data_count++;
                    fifo_write_2++;
                }
            }
            else
            {
                fifo_empty_2++;
            }
        }
        else // data_buffer not empty
        {
            // Retry the pending write; on success, refill the holding register
            if (C_fifo_out.write_nb(data_buffer) == 1)
            {
                fifo_write_2++;
                if (C_fifo.read_nb(data_buffer) == 0)
                {
                    fifo_empty_2++;
                    data_in_buffer = 0; // data_buffer empty
                }
                else
                {
                    fifo_read_2++;
                }
                data_count++;
            }
            else
            {
                fifo_full_2++;
            }
        }
    } // while
}


// ----------------------------------------------------------------------------
// Debug helper: like check_fifo_2 with an extra row-width check. Not called.
// ----------------------------------------------------------------------------
/**
 * @brief  Non-blocking stream pass-through with occupancy profiling (instance 1).
 *
 * Functionally equivalent to check_fifo_2, but without empty-cycle counting.
 * The block-tiling parameters are part of the interface for compatibility
 * with tiled call sites; they are not used inside the current loop body.
 *
 * @param N             Number of elements to forward.
 * @param B_index       Current column-block index of the B operand (unused).
 * @param B_index_loop  Total number of column blocks of B (unused).
 * @param tail          Width of the last, partial column block (unused).
 * @param C_fifo        Input stream (producer side).
 * @param C_fifo_out    Output stream (consumer side).
 *
 * @note Updates fifo_cycle_1, fifo_read_1, fifo_write_1 and fifo_full_1.
 */
void check_fifo_1(int N, int B_index, int B_index_loop, int tail, hls::stream<ITYPE> &C_fifo,
                  hls::stream<ITYPE> &C_fifo_out)
{
    ITYPE data_buffer;        // holding register for one pending element
    int data_count = 0;       // number of elements written to C_fifo_out
    bool data_in_buffer = 0; // data exits in data_buffer

    // Terminate once N elements have been delivered to the consumer
    while (data_count < N)
    {
        #pragma HLS PIPELINE
        fifo_cycle_1++;
        if (data_in_buffer == 0) // data_buffer empty
        {
            // Attempt to fetch a new element and forward it immediately
            if (C_fifo.read_nb(data_buffer) == 1)
            {
                fifo_read_1++;
                if (C_fifo_out.write_nb(data_buffer) == 0)
                {
                    fifo_full_1++;
                    data_in_buffer = 1; // fifo full and data stored in data_in_buffer
                }
                else
                {
                    data_count++;
                    fifo_write_1++;
                }
            }
            else
            {
            }
        }
        else // data_buffer not empty
        {
            // Retry the pending write; on success, refill the holding register
            if (C_fifo_out.write_nb(data_buffer) == 1)
            {
                fifo_write_1++;
                if (C_fifo.read_nb(data_buffer) == 0)
                {
                    data_in_buffer = 0; // data_buffer empty
                }
                else
                {
                    fifo_read_1++;
                }
                data_count++;
            }
            else
            {
                fifo_full_1++;
            }
        }
    } // while
}


// ----------------------------------------------------------------------------
// Creates the buffers that connect the stages, then runs (DATAFLOW):
//   loop_fea  : C = FEA x W        -> C_buffer11 (+ A_buffer11 for GAT, linear_pipo)
//   loop_adj2 : OUT = ADJ x C      -> D1 / DS1 (DDR array or AXI stream)
// hls::stream_of_blocks with PIPO_BLOCKS = 2 gives ping-pong buffers, so layer
// N+1 of loop_fea can run while loop_adj2 works on layer N.
// ----------------------------------------------------------------------------
/**
 * @brief  Dataflow region connecting the feature-transform and aggregation stages.
 *
 * Parameter groups (full semantics are documented at mmult_top):
 *   - Quantisation     : beta_qu, f_align, beta_qul, f_alignl, quantization_scale_*,
 *                        deq_factor, quantized_multiplier(l), zero_point_*, clamp_*
 *   - Layer control    : model[layer][bit], srelu, scale_fea, P_w, layer_loop
 *   - Dimensions       : N_adj, M_adj, M_fea, array_c_adjust
 *   - Weights          : B (GNN path), B2 (linear path)
 *   - Sparse operands  : CSR arrays (rowPtr_*, columnIndex_*, values_*, nnz_*)
 *                        for features (_fea) and adjacency (_adj), memory-mapped
 *                        or streamed (_feas)
 *   - Outputs          : D1..D4 (DDR), DS1..DS4 (AXI-Stream), E1, S1, ate_m
 *
 * @note All per-layer arrays passed in here are already local, fully
 *       partitioned copies created by mmult_top.
 */
void mmult_wrapper(
    bool load_weights, int beta_qu, int f_align, int beta_qul, int f_alignl, float quantization_scale_adj,
    float quantization_scale_fea[5], float quantization_scale_w[5], float quantization_scale_lin[5],
    float deq_factor[5], ap_uint<1> model[5][8], float srelu[5], STYPE scale_fea[5], ITYPE *max_fea,
    int quantized_multiplier, int quantized_multiplierl, ap_int<32> *shift, ap_int<32> *bias, ap_int<32> bias_count,
    ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ap_int<8> zero_point_dst, ap_int<8> clamp_max,
    ap_int<8> clamp_min, int N_adj, int M_adj, int M_fea, ap_uint<8> P_w[5], INTYPES *B, INTYPES *B2, OUTTYPE *D1,
    OUTTYPE *D2, OUTTYPE *D3, OUTTYPE *D4, hls::stream<ASTYPE> &DS1, hls::stream<ASTYPE> &DS1R,
    hls::stream<ASTYPE> &DS1C, hls::stream<ASTYPE> &DS2, hls::stream<ASTYPE> &DS3, hls::stream<ASTYPE> &DS4,
    OUTTYPE *E1, OUTTYPE *S1, INTYPE *ate_m, int array_c_adjust, ap_int<32> layer_loop, int nnz_fea1, int nnz_fea2,
    int nnz_fea3, int nnz_fea4, int *rowPtr_fea1, int *rowPtr_fea2, int *rowPtr_fea3, int *rowPtr_fea4,
    int *columnIndex_fea1, int *columnIndex_fea2, int *columnIndex_fea3, int *columnIndex_fea4, INTYPE *values_fea1,
    INTYPE *values_fea2, INTYPE *values_fea3, INTYPE *values_fea4, hls::stream<ASTYPE> &rowPtr_feas1,
    hls::stream<ASTYPE> &rowPtr_feas2, hls::stream<ASTYPE> &rowPtr_feas3, hls::stream<ASTYPE> &rowPtr_feas4,
    hls::stream<ASTYPE> &columnIndex_feas1, hls::stream<ASTYPE> &columnIndex_feas2,
    hls::stream<ASTYPE> &columnIndex_feas3, hls::stream<ASTYPE> &columnIndex_feas4, hls::stream<ASTYPE> &values_feas1,
    hls::stream<ASTYPE> &values_feas2, hls::stream<ASTYPE> &values_feas3, hls::stream<ASTYPE> &values_feas4,
    int nnz_adj1, int nnz_adj2, int nnz_adj3, int nnz_adj4, int *rowPtr_adj1, int *rowPtr_adj2, int *rowPtr_adj3,
    int *rowPtr_adj4, int *columnIndex_adj1, int *columnIndex_adj2, int *columnIndex_adj3, int *columnIndex_adj4,
    INTYPE *values_adj1, INTYPE *values_adj2, INTYPE *values_adj3, INTYPE *values_adj4)
{
    // ------------------------------------------------------------------------
    // Inter-stage buffers
    // With PIPO_BLOCKS >= 2 each buffer is a stream_of_blocks (ping-pong), which
    // allows producer and consumer to overlap. With PIPO_BLOCKS < 2 a plain
    // array is used and the two stages execute sequentially.
    // Partitioning: dim=2 is block-partitioned to expose parallel columns to
    // the compute units; dim=1 is cyclic-partitioned to allow SBLOCK rows to be
    // accessed per cycle.
    // ------------------------------------------------------------------------

    #if (PIPO_BLOCKS >= 2)
    // linear path result (FEA x W2), loop_fea -> loop_adj
    hls::stream_of_blocks<bufl, PIPO_BLOCKS> linear_pipo;
    #else
    bufl linear_pipo;
    #endif
    #pragma HLS array_partition variable=linear_pipo block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=linear_pipo cyclic factor= SBLOCK_LIN dim=1

    #if (PIPO_BLOCKS >= 2)
    // C = FEA x W, loop_fea -> loop_adj (only C_buffer11 is used in the 1-thread build)
    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer11;
    #else
    buf C_buffer11;
    #endif
    #pragma HLS array_partition variable=C_buffer11 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer11 cyclic factor= SBLOCK dim=1

    // C_buffer12 .. C_buffer44: extra buffers for the multi-thread builds
    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer12;
    #pragma HLS array_partition variable=C_buffer12 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer12 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer13;
    #pragma HLS array_partition variable=C_buffer13 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer13 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer14;
    #pragma HLS array_partition variable=C_buffer14 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer14 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer21;
    #pragma HLS array_partition variable=C_buffer21 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer21 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer22;
    #pragma HLS array_partition variable=C_buffer22 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer22 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer23;
    #pragma HLS array_partition variable=C_buffer23 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer23 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer24;
    #pragma HLS array_partition variable=C_buffer24 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer24 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer31;
    #pragma HLS array_partition variable=C_buffer31 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer31 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer32;
    #pragma HLS array_partition variable=C_buffer32 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer32 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer33;
    #pragma HLS array_partition variable=C_buffer33 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer33 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer34;
    #pragma HLS array_partition variable=C_buffer34 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer34 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer41;
    #pragma HLS array_partition variable=C_buffer41 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer41 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer42;
    #pragma HLS array_partition variable=C_buffer42 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer42 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer43;
    #pragma HLS array_partition variable=C_buffer43 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer43 cyclic factor= SBLOCK dim=1

    hls::stream_of_blocks<buf, PIPO_BLOCKS> C_buffer44;
    #pragma HLS array_partition variable=C_buffer44 block factor= BLOCK/2 dim=2
    #pragma HLS array_partition variable=C_buffer44 cyclic factor= SBLOCK dim=1

    // A_buffer*: attention operands for GAT layers (only dim=2 is partitioned,
    // as the attention stage accesses one row per cycle)
    #if (PIPO_BLOCKS >= 2)
    hls::stream_of_blocks<buf, PIPO_BLOCKS> A_buffer11;
    #else
    buf A_buffer11;
    #endif

    #pragma HLS array_partition variable=A_buffer11 block factor= BLOCK/2 dim=2

    hls::stream_of_blocks<buf, PIPO_BLOCKS> A_buffer21;
    #pragma HLS array_partition variable=A_buffer21 block factor= BLOCK/2 dim=2

    hls::stream_of_blocks<buf, PIPO_BLOCKS> A_buffer31;
    #pragma HLS array_partition variable=A_buffer31 block factor= BLOCK/2 dim=2

    hls::stream_of_blocks<buf, PIPO_BLOCKS> A_buffer41;
    #pragma HLS array_partition variable=A_buffer41 block factor= BLOCK/2 dim=2

    int B_WIDTH_INT, a_values; // reserved, currently unused

    // Enable task-level pipelining only when ping-pong buffers are available
    #if (PIPO_BLOCKS >= 2)
    #pragma HLS DATAFLOW
    #endif

    // stage 1: C = FEA x W for every layer
    loop_fea(load_weights, beta_qu, f_align, beta_qul, f_alignl, quantization_scale_fea, quantization_scale_w,
             quantization_scale_lin, model, scale_fea, max_fea, quantized_multiplier, quantized_multiplierl, nnz_fea1,
             nnz_fea2, nnz_fea3, nnz_fea4, rowPtr_fea1, rowPtr_fea2, rowPtr_fea3, rowPtr_fea4, columnIndex_fea1,
             columnIndex_fea2, columnIndex_fea3, columnIndex_fea4, values_fea1, values_fea2, values_fea3, values_fea4,
             rowPtr_feas1, rowPtr_feas2, rowPtr_feas3, rowPtr_feas4, columnIndex_feas1, columnIndex_feas2,
             columnIndex_feas3, columnIndex_feas4, values_feas1, values_feas2, values_feas3, values_feas4, B, B2, M_adj,
             M_fea, P_w, zero_point_lhs, zero_point_rhs, C_buffer11, C_buffer12, C_buffer13, C_buffer14, C_buffer21,
             C_buffer22, C_buffer23, C_buffer24, C_buffer31, C_buffer32, C_buffer33, C_buffer34, C_buffer41, C_buffer42,
             C_buffer43, C_buffer44, A_buffer11, A_buffer21, A_buffer31, A_buffer41, linear_pipo, layer_loop);

    std::cout << "Done loop fea" << std::endl; // C-simulation trace (ignored by synthesis)

    // stage 2: attention + OUT = ADJ x C for every layer
    loop_adj2(nnz_adj1, nnz_adj2, nnz_adj3, nnz_adj4, beta_qu, f_align, quantization_scale_adj, quantization_scale_w,
              deq_factor, model, srelu, rowPtr_adj1, rowPtr_adj2, rowPtr_adj3, rowPtr_adj4, columnIndex_adj1,
              columnIndex_adj2, columnIndex_adj3, columnIndex_adj4, values_adj1, values_adj2, values_adj3, values_adj4,
              N_adj, M_adj, P_w, zero_point_lhs, zero_point_rhs, ate_m, A_buffer11, A_buffer21, A_buffer31, A_buffer41,
              E1, S1, C_buffer11, C_buffer12, C_buffer13, C_buffer14, C_buffer21, C_buffer22, C_buffer23, C_buffer24,
              C_buffer31, C_buffer32, C_buffer33, C_buffer34, C_buffer41, C_buffer42, C_buffer43, C_buffer44,
              linear_pipo, layer_loop, D1, D2, D3, D4, DS1, DS1R, DS1C, DS2, DS3, DS4);
}


// Legacy type alias retained for compatibility with existing host code
typedef unsigned long u32;

/*
 The amount of data saved in the FPGA is B_HEIGHT*B_WIDTH_BLOCK+A_WIDTH+B_WIDTH_BLOCK which should be less than FPGA BRAM size
*/

// gemm_mode fea adj
// 0 0 0 dense dense not in used in graph layers
// 1 0 1 dense sparse normal mode for layer 2
// 2 1 0 sparse dense used in training
// 3 1 1 sparse sparse normal mode for layer 1
// ----------------------------------------------------------------------------
// HARDWARE TOP FUNCTION (all #pragma HLS INTERFACE ports are defined here).
// Copies the per-layer parameters (model, scales, P_w, ...) into local arrays,
// resets the profiling counters and calls mmult_wrapper.
// ----------------------------------------------------------------------------
/**
 * @brief  Synthesisable top-level function of the SGRACE IP core.
 *
 * @param load_weights            Reload weight matrices B/B2 into on-chip memory.
 * @param beta_qu, f_align        Requantisation range and alignment, GNN path.
 * @param beta_qul, f_alignl      Requantisation range and alignment, linear path.
 * @param quantization_scale_adj  Quantisation scale of the adjacency matrix.
 * @param quantization_scale_fea  Per-layer feature quantisation scales.
 * @param quantization_scale_w    Per-layer weight quantisation scales.
 * @param quantization_scale_lin  Per-layer linear-path quantisation scales.
 * @param deq_factor              Per-layer dequantisation factors.
 * @param model                   Per-layer 8-bit instruction word (see file header).
 * @param srelu                   Per-layer ReLU threshold.
 * @param scale_fea               Per-layer feature scaling factors.
 * @param max_fea                 [out] Maximum feature value observed.
 * @param layer_count             Number of layers to execute (maximum 5).
 * @param quantized_multiplier(l) Fixed-point requantisation multipliers.
 * @param shift, bias, bias_count Per-channel shift and bias tables.
 * @param profiling               [out] Profiling counter buffer.
 * @param zero_point_*            Zero points of LHS, RHS and destination tensors.
 * @param clamp_max, clamp_min    Output saturation limits.
 * @param N_adj, M_adj, M_fea     Adjacency rows, adjacency columns, feature columns.
 * @param P_w                     Per-layer output width (columns of W).
 * @param B, B2                   Weight matrices for the GNN and linear paths.
 * @param D1..D4, DS1..DS4        Output matrices (DDR) and output streams.
 * @param DS1R, DS1C              Auxiliary output streams associated with DS1.
 * @param E1, S1, ate_m           Attention-related buffers.
 * @param array_c_adjust          Leading-dimension adjustment of the output array.
 * @param *_fea*, *_adj*          CSR descriptors (row pointers, column indices,
 *                                values, non-zero counts) for features and
 *                                adjacency; the _feas variants are streamed.
 */
void mmult_top(bool load_weights, int beta_qu, int f_align, int beta_qul, int f_alignl, float quantization_scale_adj,
               float quantization_scale_fea[5], float quantization_scale_w[5], float quantization_scale_lin[5],
               float deq_factor[5], ap_uint<8> model[5], float srelu[5], STYPE scale_fea[5], ITYPE *max_fea,
               ap_int<32> layer_count, int quantized_multiplier, int quantized_multiplierl, ap_int<32> *shift,
               ap_int<32> *bias, ap_int<32> bias_count, ap_int<64> *profiling, ap_int<8> zero_point_lhs,
               ap_int<8> zero_point_rhs, ap_int<8> zero_point_dst, ap_int<8> clamp_max, ap_int<8> clamp_min, int N_adj,
               int M_adj, int M_fea, ap_uint<8> P_w[5], INTYPES *B, INTYPES *B2, OUTTYPE *D1, OUTTYPE *D2, OUTTYPE *D3,
               OUTTYPE *D4, hls::stream<ASTYPE> &DS1, hls::stream<ASTYPE> &DS1R, hls::stream<ASTYPE> &DS1C,
               hls::stream<ASTYPE> &DS2, hls::stream<ASTYPE> &DS3, hls::stream<ASTYPE> &DS4, OUTTYPE *E1, OUTTYPE *S1,
               INTYPE *ate_m, int array_c_adjust, int nnz_fea1, int nnz_fea2, int nnz_fea3, int nnz_fea4,
               int *rowPtr_fea1, int *rowPtr_fea2, int *rowPtr_fea3, int *rowPtr_fea4, int *columnIndex_fea1,
               int *columnIndex_fea2, int *columnIndex_fea3, int *columnIndex_fea4, INTYPE *values_fea1,
               INTYPE *values_fea2, INTYPE *values_fea3, INTYPE *values_fea4, hls::stream<ASTYPE> &rowPtr_feas1,
               hls::stream<ASTYPE> &rowPtr_feas2, hls::stream<ASTYPE> &rowPtr_feas3, hls::stream<ASTYPE> &rowPtr_feas4,
               hls::stream<ASTYPE> &columnIndex_feas1, hls::stream<ASTYPE> &columnIndex_feas2,
               hls::stream<ASTYPE> &columnIndex_feas3, hls::stream<ASTYPE> &columnIndex_feas4,
               hls::stream<ASTYPE> &values_feas1, hls::stream<ASTYPE> &values_feas2, hls::stream<ASTYPE> &values_feas3,
               hls::stream<ASTYPE> &values_feas4, int nnz_adj1, int nnz_adj2, int nnz_adj3, int nnz_adj4,
               int *rowPtr_adj1, int *rowPtr_adj2, int *rowPtr_adj3, int *rowPtr_adj4, int *columnIndex_adj1,
               int *columnIndex_adj2, int *columnIndex_adj3, int *columnIndex_adj4, INTYPE *values_adj1,
               INTYPE *values_adj2, INTYPE *values_adj3, INTYPE *values_adj4)
{
    // ---- hardware interface: scalars on AXI-Lite, matrices on AXI master (m_axi), streams on AXI-Stream ----
    #pragma HLS INTERFACE s_axilite port = return bundle = control
    #pragma HLS INTERFACE s_axilite port = load_weights bundle = control
    #pragma HLS INTERFACE s_axilite port = beta_qu bundle = control
    #pragma HLS INTERFACE s_axilite port = f_align bundle = control
    #pragma HLS INTERFACE s_axilite port = beta_qul bundle = control
    #pragma HLS INTERFACE s_axilite port = f_alignl bundle = control
    #pragma HLS INTERFACE s_axilite port = deq_factor bundle = control
    #pragma HLS INTERFACE s_axilite port = nnz_fea1 bundle = control
    #pragma HLS INTERFACE s_axilite port = nnz_fea2 bundle = control
    #pragma HLS INTERFACE s_axilite port = nnz_fea3 bundle = control
    #pragma HLS INTERFACE s_axilite port = nnz_fea4 bundle = control
    #pragma HLS INTERFACE s_axilite port = nnz_adj1 bundle = control
    #pragma HLS INTERFACE s_axilite port = nnz_adj2 bundle = control
    #pragma HLS INTERFACE s_axilite port = nnz_adj3 bundle = control
    #pragma HLS INTERFACE s_axilite port = nnz_adj4 bundle = control
    #pragma HLS INTERFACE s_axilite port = quantization_scale_adj bundle = control
    #pragma HLS INTERFACE s_axilite port = quantization_scale_fea bundle = control
    #pragma HLS INTERFACE s_axilite port = quantization_scale_w bundle = control
    #pragma HLS INTERFACE s_axilite port = quantization_scale_lin bundle = control
    #pragma HLS INTERFACE s_axilite port = bias_count bundle = control
    #pragma HLS INTERFACE s_axilite port = zero_point_lhs bundle = control
    #pragma HLS INTERFACE s_axilite port = zero_point_rhs bundle = control
    #pragma HLS INTERFACE s_axilite port = zero_point_dst bundle = control
    #pragma HLS INTERFACE s_axilite port = clamp_max bundle = control
    #pragma HLS INTERFACE s_axilite port = clamp_min bundle = control
    #pragma HLS INTERFACE s_axilite port = N_adj bundle = control
    #pragma HLS INTERFACE s_axilite port = M_adj bundle = control
    #pragma HLS INTERFACE s_axilite port = M_fea bundle = control
    #pragma HLS INTERFACE s_axilite port = P_w bundle = control
    #pragma HLS INTERFACE s_axilite port = array_c_adjust bundle = control
    #pragma HLS INTERFACE s_axilite port = model bundle = control

    #pragma HLS INTERFACE s_axilite port = layer_count bundle = control
    #pragma HLS INTERFACE s_axilite port = quantized_multiplier bundle = control
    #pragma HLS INTERFACE s_axilite port = quantized_multiplierl bundle = control

    // ---- AXI-Stream ports: output streams and streamed CSR feature inputs ----
    // depth values are used by C/RTL co-simulation only and do not affect hardware
    #pragma HLS INTERFACE axis port = DS1 depth=64000
    #pragma HLS INTERFACE axis port = DS1R depth=64000
    #pragma HLS INTERFACE axis port = DS1C depth=64000
    #pragma HLS INTERFACE axis port = DS2 depth=4096
    #pragma HLS INTERFACE axis port = DS3 depth=4096
    #pragma HLS INTERFACE axis port = DS4 depth=4096

    #pragma HLS INTERFACE axis port = columnIndex_feas1 depth=4096
    #pragma HLS INTERFACE axis port = columnIndex_feas2 depth=4096
    #pragma HLS INTERFACE axis port = columnIndex_feas3 depth=4096
    #pragma HLS INTERFACE axis port = columnIndex_feas4 depth=4096

    #pragma HLS INTERFACE axis port = rowPtr_feas1 depth=4096
    #pragma HLS INTERFACE axis port = rowPtr_feas2 depth=4096
    #pragma HLS INTERFACE axis port = rowPtr_feas3 depth=4096
    #pragma HLS INTERFACE axis port = rowPtr_feas4 depth=4096

    #pragma HLS INTERFACE axis port = values_feas1 depth=64000
    #pragma HLS INTERFACE axis port = values_feas2 depth=4096
    #pragma HLS INTERFACE axis port = values_feas3 depth=4096
    #pragma HLS INTERFACE axis port = values_feas4 depth=4096

    // ---- AXI4 master ports: each array is mapped to its own bundle so that ----
    // ---- independent memory channels can be accessed concurrently          ----
    #pragma HLS INTERFACE m_axi port = profiling depth=16 offset=slave bundle = profiling
    #pragma HLS INTERFACE m_axi port=rowPtr_fea1 depth=64000 offset=slave bundle = rowPtr_fea1
    #pragma HLS INTERFACE m_axi port=rowPtr_fea2 depth=4096 offset=slave bundle = rowPtr_fea2
    #pragma HLS INTERFACE m_axi port=rowPtr_fea3 depth=4096 offset=slave bundle = rowPtr_fea3
    #pragma HLS INTERFACE m_axi port=rowPtr_fea4 depth=4096 offset=slave bundle = rowPtr_fea4
    #pragma HLS INTERFACE m_axi port=columnIndex_fea1 depth=64000 offset=slave bundle = columnIndex_fea1
    #pragma HLS INTERFACE m_axi port=columnIndex_fea2 depth=4096 offset=slave bundle = columnIndex_fea2
    #pragma HLS INTERFACE m_axi port=columnIndex_fea3 depth=4096 offset=slave bundle = columnIndex_fea3
    #pragma HLS INTERFACE m_axi port=columnIndex_fea4 depth=4096 offset=slave bundle = columnIndex_fea4
    #pragma HLS INTERFACE m_axi port=values_fea1 depth=64000 offset=slave bundle = values_fea1
    #pragma HLS INTERFACE m_axi port=values_fea2 depth=4096 offset=slave bundle = values_fea2
    #pragma HLS INTERFACE m_axi port=values_fea3 depth=4096 offset=slave bundle = values_fea3
    #pragma HLS INTERFACE m_axi port=values_fea4 depth=4096 offset=slave bundle = values_fea4
    #pragma HLS INTERFACE m_axi port=rowPtr_adj1 depth=64000 offset=slave bundle = rowPtr_adj1
    #pragma HLS INTERFACE m_axi port=rowPtr_adj2 depth=4096 offset=slave bundle = rowPtr_adj2
    #pragma HLS INTERFACE m_axi port=rowPtr_adj3 depth=4096 offset=slave bundle = rowPtr_adj3
    #pragma HLS INTERFACE m_axi port=rowPtr_adj4 depth=4096 offset=slave bundle = rowPtr_adj4
    #pragma HLS INTERFACE m_axi port=columnIndex_adj1 depth=64000 offset=slave bundle = columnIndex_adj1
    #pragma HLS INTERFACE m_axi port=columnIndex_adj2 depth=4096 offset=slave bundle = columnIndex_adj2
    #pragma HLS INTERFACE m_axi port=columnIndex_adj3 depth=4096 offset=slave bundle = columnIndex_adj3
    #pragma HLS INTERFACE m_axi port=columnIndex_adj4 depth=4096 offset=slave bundle = columnIndex_adj4
    #pragma HLS INTERFACE m_axi port=values_adj1 depth=64000 offset=slave bundle = values_adj1
    #pragma HLS INTERFACE m_axi port=values_adj2 depth=4096 offset=slave bundle = values_adj2
    #pragma HLS INTERFACE m_axi port=values_adj3 depth=4096 offset=slave bundle = values_adj3
    #pragma HLS INTERFACE m_axi port=values_adj4 depth=4096 offset=slave bundle = values_adj4
    #pragma HLS INTERFACE m_axi port=B depth=32000 offset=slave bundle=B
    #pragma HLS INTERFACE m_axi port=B2 depth=32000 offset=slave bundle=B2
    #pragma HLS INTERFACE m_axi port=D1 depth=64000 offset=slave  bundle=D1
    #pragma HLS INTERFACE m_axi port=D2 depth=1000 offset=slave bundle=D2
    #pragma HLS INTERFACE m_axi port=D3 depth=1000 offset=slave bundle=D3
    #pragma HLS INTERFACE m_axi port=D4 depth=1000 offset=slave bundle=D4
    #pragma HLS INTERFACE m_axi port=E1 depth=64000 offset=slave bundle=E1
    #pragma HLS INTERFACE m_axi port=S1 depth=64000 offset=slave bundle=S1
    #pragma HLS INTERFACE m_axi port=ate_m depth=1000 offset=slave bundle=ate_m
    #pragma HLS INTERFACE m_axi port=shift offset=slave depth=1024 bundle=shift
    #pragma HLS INTERFACE m_axi port=bias offset=slave depth=1024 bundle=bias
    #pragma HLS INTERFACE m_axi port=model offset=slave depth=1024 bundle=model
    #pragma HLS INTERFACE m_axi port=quantization_scale_fea offset=slave bundle=quantization_scale_fea
    #pragma HLS INTERFACE m_axi port=quantization_scale_w offset=slave bundle=quantization_scale_w
    #pragma HLS INTERFACE m_axi port=quantization_scale_lin offset=slave bundle=quantization_scale_lin
    #pragma HLS INTERFACE m_axi port=deq_factor offset=slave bundle=deq_factor
    #pragma HLS INTERFACE m_axi port=scale_fea offset=slave bundle=scale_fea
    #pragma HLS INTERFACE m_axi port=P_w offset=slave bundle=P_w
    #pragma HLS INTERFACE m_axi port=srelu offset=slave bundle=srelu

    // ---- Base-address registers of the m_axi ports, exposed on AXI-Lite ----
    #pragma HLS INTERFACE s_axilite port=columnIndex_fea1 bundle = control
    #pragma HLS INTERFACE s_axilite port=columnIndex_fea2 bundle = control
    #pragma HLS INTERFACE s_axilite port=columnIndex_fea3 bundle = control
    #pragma HLS INTERFACE s_axilite port=columnIndex_fea4 bundle = control
    #pragma HLS INTERFACE s_axilite port=rowPtr_fea1 bundle = control
    #pragma HLS INTERFACE s_axilite port=rowPtr_fea2 bundle = control
    #pragma HLS INTERFACE s_axilite port=rowPtr_fea3 bundle = control
    #pragma HLS INTERFACE s_axilite port=rowPtr_fea4 bundle = control
    #pragma HLS INTERFACE s_axilite port=columnIndex_adj1 bundle = control
    #pragma HLS INTERFACE s_axilite port=columnIndex_adj2 bundle = control
    #pragma HLS INTERFACE s_axilite port=columnIndex_adj3 bundle = control
    #pragma HLS INTERFACE s_axilite port=columnIndex_adj4 bundle = control
    #pragma HLS INTERFACE s_axilite port=rowPtr_adj1 bundle = control
    #pragma HLS INTERFACE s_axilite port=rowPtr_adj2 bundle = control
    #pragma HLS INTERFACE s_axilite port=rowPtr_adj3 bundle = control
    #pragma HLS INTERFACE s_axilite port=rowPtr_adj4 bundle = control
    #pragma HLS INTERFACE s_axilite port=values_adj1  bundle = control
    #pragma HLS INTERFACE s_axilite port=values_adj2  bundle = control
    #pragma HLS INTERFACE s_axilite port=values_adj3  bundle = control
    #pragma HLS INTERFACE s_axilite port=values_adj4  bundle = control
    #pragma HLS INTERFACE s_axilite port=values_fea1  bundle = control
    #pragma HLS INTERFACE s_axilite port=values_fea2  bundle = control
    #pragma HLS INTERFACE s_axilite port=values_fea3  bundle = control
    #pragma HLS INTERFACE s_axilite port=values_fea4  bundle = control
    #pragma HLS INTERFACE s_axilite port=B  bundle = control
    #pragma HLS INTERFACE s_axilite port=B2  bundle = control
    #pragma HLS INTERFACE s_axilite port=D1  bundle = control
    #pragma HLS INTERFACE s_axilite port=D2  bundle = control
    #pragma HLS INTERFACE s_axilite port=D3  bundle = control
    #pragma HLS INTERFACE s_axilite port=D4  bundle = control
    #pragma HLS INTERFACE s_axilite port=E1  bundle = control
    #pragma HLS INTERFACE s_axilite port=S1  bundle = control
    #pragma HLS INTERFACE s_axilite port=profiling  bundle = control
    #pragma HLS INTERFACE s_axilite port=quantized_multiplier  bundle = control
    #pragma HLS INTERFACE s_axilite port=shift  bundle = control
    #pragma HLS INTERFACE s_axilite port=bias  bundle = control
    #pragma HLS INTERFACE s_axilite port=ate_m  bundle = control
    #pragma HLS INTERFACE s_axilite port=scale_fea  bundle = control
    #pragma HLS INTERFACE s_axilite port=max_fea  bundle = control
    #pragma HLS INTERFACE s_axilite port=srelu  bundle = control

    // local copies of the per-layer parameters
    // Complete partitioning maps the small per-layer tables to registers,
    // giving all downstream stages parallel, single-cycle access.
    ap_int<32> bias_data[1024];
    ap_int<32> shift_data[1024];

    float srelu_int[5];

    ap_uint<8> P_w_int[5];
    #pragma HLS ARRAY_PARTITION variable=P_w_int complete

    ap_uint<1> model_int[5][8];
    #pragma HLS ARRAY_PARTITION variable=model_int complete

    float quantization_scale_lin_int[5];
    #pragma HLS ARRAY_PARTITION variable=quantization_scale_lin_int complete

    float quantization_scale_w_int[5];
    #pragma HLS ARRAY_PARTITION variable=quantization_scale_w_int complete

    float quantization_scale_fea_int[5];
    #pragma HLS ARRAY_PARTITION variable=quantization_scale_fea_int complete

    float deq_factor_int[5];
    #pragma HLS ARRAY_PARTITION variable=deq_factor_int complete

    STYPE scale_fea_int[5];
    #pragma HLS ARRAY_PARTITION variable=scale_fea_int complete

    // load bias
    // preloading bias and param data seems to be a good idea but in practice performance is the same and we save preloading overhead
    // param data is loaded in demand in this case
    // preloading is important for certain matrix configurations with small A and large B so I am going to leave it

    {
        // reset the profiling counters
        fifo_empty_0 = 0;
        fifo_empty_1 = 0;
        fifo_empty_2 = 0;
        fifo_full_0 = 0;
        fifo_full_1 = 0;
        fifo_full_2 = 0;
        fifo_read_0 = 0;
        fifo_read_1 = 0;
        fifo_read_2 = 0;
        fifo_write_0 = 0;
        fifo_write_1 = 0;
        fifo_write_2 = 0;
        fifo_cycle_0 = 0;
        fifo_cycle_1 = 0;
        fifo_cycle_2 = 0;

        ap_int<32> layer_loop = layer_count; // number of active layers (must not exceed 5)

        // load model
        // copy model bits and scales of every layer into local registers
        for (int i = 0; i < layer_loop; i++)
        {
            // Unpack the 8-bit instruction word into individual control bits
            model_int[i][0] = model[i][0];
            model_int[i][1] = model[i][1];
            model_int[i][2] = model[i][2];
            model_int[i][3] = model[i][3];
            model_int[i][4] = model[i][4];
            model_int[i][5] = model[i][5];
            model_int[i][6] = model[i][6];
            model_int[i][7] = model[i][7];
            // Per-layer activation, quantisation and dimension parameters
            srelu_int[i] = srelu[i], quantization_scale_lin_int[i] = quantization_scale_lin[i];
            quantization_scale_w_int[i] = quantization_scale_w[i];
            quantization_scale_fea_int[i] = quantization_scale_fea[i];
            deq_factor_int[i] = deq_factor[i];
            scale_fea_int[i] = scale_fea[i];
            P_w_int[i] = P_w[i];

            // C-simulation trace of the decoded instruction (MSB first)
            std::cout << " Instruction is " << model_int[i][7] << model_int[i][6] << model_int[i][5] << model_int[i][4]
                      << model_int[i][3] << model_int[i][1] << model_int[i][1] << model_int[i][0] << std::endl;
        }

        /*simulation run short, remove in normal synthesis*/

        ITYPE max_fea_val = 0; // local accumulator, written back to max_fea after execution

        // Launch the dataflow region with the locally staged parameters
        mmult_wrapper(
            load_weights, beta_qu, f_align, beta_qul, f_alignl, quantization_scale_adj, quantization_scale_fea_int,
            quantization_scale_w_int, quantization_scale_lin_int, deq_factor_int, model_int, srelu_int, scale_fea_int,
            &max_fea_val, quantized_multiplier, quantized_multiplierl, shift_data, bias_data, bias_count,
            zero_point_lhs, zero_point_rhs, zero_point_dst, clamp_max, clamp_min, N_adj, M_adj, M_fea, P_w_int, B, B2,
            D1, D2, D3, D4, DS1, DS1R, DS1C, DS2, DS3, DS4, E1, S1, ate_m, array_c_adjust, layer_loop, nnz_fea1,
            nnz_fea2, nnz_fea3, nnz_fea4, rowPtr_fea1, rowPtr_fea2, rowPtr_fea3, rowPtr_fea4, columnIndex_fea1,
            columnIndex_fea2, columnIndex_fea3, columnIndex_fea4, values_fea1, values_fea2, values_fea3, values_fea4,
            rowPtr_feas1, rowPtr_feas2, rowPtr_feas3, rowPtr_feas4, columnIndex_feas1, columnIndex_feas2,
            columnIndex_feas3, columnIndex_feas4, values_feas1, values_feas2, values_feas3, values_feas4, nnz_adj1,
            nnz_adj2, nnz_adj3, nnz_adj4, rowPtr_adj1, rowPtr_adj2, rowPtr_adj3, rowPtr_adj4, columnIndex_adj1,
            columnIndex_adj2, columnIndex_adj3, columnIndex_adj4, values_adj1, values_adj2, values_adj3, values_adj4);

        *max_fea = max_fea_val; // return the observed maximum feature value to the host

        std::cout << "Done mmult wrapper" << std::endl;
    }
}


// ----------------------------------------------------------------------------
// Software wrapper around mmult_top (used from the host / testbench side).
// Sets defaults for the linear path (quantized_multiplierl = 8, beta_qul = 255,
// f_alignl = 0, srelu = 0) and prints some output values.
// ----------------------------------------------------------------------------
/**
 * @brief  Host-side convenience wrapper for single-configuration invocations.
 *
 * Accepts a scalar P_w and a reduced parameter set, fills in default values
 * for the linear path, calls mmult_top and prints a sample of the output
 * matrix D1 for quick inspection. Not intended for synthesis.
 *
 * @note Only element 0 of P_w_int and srelu is initialised here; the caller
 *       is therefore expected to use layer_count = 1 with this wrapper.
 */
void kernelmult1(bool load_weights, int beta_qu, int f_align, float quantization_scale_adj,
                 float quantization_scale_fea[5], float quantization_scale_w[5], float quantization_scale_lin[5],
                 float deq_factor[5], int layer_count, ap_uint<8> model[5], STYPE scale_fea[5], ITYPE *max_fea,
                 int quantized_multiplier, ap_int<32> *shift, ap_int<32> *bias, ap_int<32> bias_count,
                 ap_int<64> *profiling, ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ap_int<8> zero_point_dst,
                 ap_int<8> clamp_max, ap_int<8> clamp_min, INTYPES *array_b, INTYPES *array_b2, OUTTYPE *array_d1,
                 OUTTYPE *array_d2, OUTTYPE *array_d3, OUTTYPE *array_d4, hls::stream<ASTYPE> &stream_d1,
                 hls::stream<ASTYPE> &stream_d1r, hls::stream<ASTYPE> &stream_d1c, hls::stream<ASTYPE> &stream_d2,
                 hls::stream<ASTYPE> &stream_d3, hls::stream<ASTYPE> &stream_d4, OUTTYPE *array_e1, OUTTYPE *array_s1,
                 INTYPE *ate_m, INTYPE *values_fea1, INTYPE *values_fea2, INTYPE *values_fea3, INTYPE *values_fea4,
                 hls::stream<ASTYPE> &values_feas1, hls::stream<ASTYPE> &values_feas2,
                 hls::stream<ASTYPE> &values_feas3, hls::stream<ASTYPE> &values_feas4, int *colIndices_fea1,
                 int *colIndices_fea2, int *colIndices_fea3, int *colIndices_fea4,
                 hls::stream<ASTYPE> &columnIndex_feas1, hls::stream<ASTYPE> &columnIndex_feas2,
                 hls::stream<ASTYPE> &columnIndex_feas3, hls::stream<ASTYPE> &columnIndex_feas4, int nnz_fea1,
                 int nnz_fea2, int nnz_fea3, int nnz_fea4, int *rowPtr_fea1, int *rowPtr_fea2, int *rowPtr_fea3,
                 int *rowPtr_fea4, hls::stream<ASTYPE> &rowPtr_feas1, hls::stream<ASTYPE> &rowPtr_feas2,
                 hls::stream<ASTYPE> &rowPtr_feas3, hls::stream<ASTYPE> &rowPtr_feas4, INTYPE *values_adj1,
                 INTYPE *values_adj2, INTYPE *values_adj3, INTYPE *values_adj4, int *colIndices_adj1,
                 int *colIndices_adj2, int *colIndices_adj3, int *colIndices_adj4, int nnz_adj1, int nnz_adj2,
                 int nnz_adj3, int nnz_adj4, int *rowPtr_adj1, int *rowPtr_adj2, int *rowPtr_adj3, int *rowPtr_adj4,
                 int N_adj, int M_adj, int M_fea, int P_w)
{
    int array_c_adjust = N_adj; // output leading dimension equals the number of graph nodes
    ap_uint<8> P_w_int[5];

    P_w_int[0] = P_w;
    float srelu[5];
    srelu[0] = 0.0;

    std::cout << " kernel starting " << std::endl;

    // Default linear-path requantisation parameters
    int quantized_multiplierl = 8;
    int beta_qul = 255;
    int f_alignl = 0;

    mmult_top(load_weights, beta_qu, f_align, beta_qul, f_alignl, quantization_scale_adj, quantization_scale_fea,
              quantization_scale_w, quantization_scale_lin, deq_factor, model, srelu, scale_fea, max_fea, layer_count,
              quantized_multiplier, quantized_multiplierl, shift, bias, bias_count, profiling, zero_point_lhs,
              zero_point_rhs, zero_point_dst, clamp_max, clamp_min, N_adj, M_adj, M_fea, P_w_int, array_b, array_b2,
              array_d1, array_d2, array_d3, array_d4, stream_d1, stream_d1r, stream_d1c, stream_d2, stream_d3,
              stream_d4, array_e1, array_s1, ate_m, array_c_adjust, nnz_fea1, nnz_fea2, nnz_fea3, nnz_fea4, rowPtr_fea1,
              rowPtr_fea2, rowPtr_fea3, rowPtr_fea4, colIndices_fea1, colIndices_fea2, colIndices_fea3, colIndices_fea4,
              values_fea1, values_fea2, values_fea3, values_fea4, rowPtr_feas1, rowPtr_feas2, rowPtr_feas3,
              rowPtr_feas4, columnIndex_feas1, columnIndex_feas2, columnIndex_feas3, columnIndex_feas4, values_feas1,
              values_feas2, values_feas3, values_feas4, nnz_adj1, nnz_adj2, nnz_adj3, nnz_adj4, rowPtr_adj1,
              rowPtr_adj2, rowPtr_adj3, rowPtr_adj4, colIndices_adj1, colIndices_adj2, colIndices_adj3, colIndices_adj4,
              values_adj1, values_adj2, values_adj3, values_adj4);

    // Print a sample of output elements for a quick sanity check
    std::cout << " 0 output " << array_d1[0] << std::endl;

    std::cout << " 3 output " << array_d1[3] << std::endl;

    std::cout << " 7 output " << array_d1[7] << std::endl;

    std::cout << " 9 output " << array_d1[9] << std::endl;

    std::cout << " 13 output " << array_d1[13] << std::endl;

    std::cout << " 20 output " << array_d1[20] << std::endl;

    std::cout << " 33 output " << array_d1[33] << std::endl;

    std::cout << " kernel done " << std::endl;
}
