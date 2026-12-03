/*===============================================================================
* This file is part of the SGRACE GNN accelerator
* has been written at Linkoping/UPM University
* Author : Jose Nunez-Yanez
*Copyright (C) 2026 Jose Nunez-Yanez
*Licensed under the MIT license. See LICENSE file in the project root for details
===============================================================================
*/

// AGGREGATE stage: OUT = ADJ x C (with optional GAT attention) for every layer.
//
// This file holds everything that runs on the adjacency side of a layer:
//   Part 1  loop_adj2  : DATAFLOW region that runs loop_attention and loop_adj together.
//           loop_adj   : per-layer loop. Takes C from the collect stage
//                        (sgrace_collect.cpp), computes ADJ x C (compute2_1)
//                        and sends the result to the writers.
//   Part 2  loop_attention : per-layer adjacency read and attention.
//   Part 3  GAT attention kernels (mxv*, prepare_attentional_mechanism_*,
//           compute_attention2, ...).
//   Part 4  compute2_1 / _2 / _4 (+ legacy scale) : row sequencing and ReLU.
//   Part 5  dsp_kernel_wrapper_adj_* : multiply-accumulate of one adjacency row.
//   Part 6  dsp_kernel_*_adj_*       : multiply of one non-zero by one row of C.
//
// The adjacency readers (reada2_*, reada22_*, readptr_*, readval_*), the
// quantisers and the output writers (writec, writeout, writes, writesx4)
// are in sgrace_read_write.cpp. All functions are declared in sgrace_core.h.

/**
 * @file    sgrace_aggregate.cpp
 * @brief   Aggregation stage of the SGRACE accelerator: OUT = ADJ x C, with optional GAT attention.
 *
 * Call structure inside this file:
 *   loop_adj2 -> loop_attention -> reada2_* / reada22_*            (sgrace_read_write.cpp)
 *                               -> prepare_attentional_mechanism_input2 -> mxv
 *                               -> compute_attention2
 *                               -> writes                           (sgrace_read_write.cpp)
 *             -> loop_adj       -> compute2_1 -> dsp_kernel_wrapper_adj_1 -> dsp_kernel_int_adj_1
 *                               -> writec / writeout                (sgrace_read_write.cpp)
 */

#include "sgrace_core.h"


// ============================================================================
// Part 1: aggregation stage loops (loop_adj, loop_adj2)
// (formerly loop_adj.cpp)
// ============================================================================


// Adjacency stage: ADJ x C for every layer, and output writing.
//
//   loop_adj : for every layer takes C (from loop_fea) and the adjacency stream
//              (from loop_attention), computes ADJ x C (compute2_1) and writes the
//              result with writec + writeout.
//   loop_adj2: runs loop_attention and loop_adj together in one DATAFLOW region,
//              connected by the rnnz_att / values_att / columnIndex_att FIFOs.


// ----------------------------------------------------------------------------
// Adjacency stage, one iteration per layer (see the Part 1 intro above).
// ----------------------------------------------------------------------------
void loop_adj(float deq_factor[5], ap_uint<1> model[5][8], float srelu[5], hls::stream<ITYPE> &A_fifo_adj1,
              hls::stream<int> &col_indices_fifo_adj1, hls::stream<int> &rnnz_fifo_adj1,
              hls::stream<TTYPE> &A_fifo_adj2, hls::stream<int> &col_indices_fifo_adj2,
              hls::stream<int> &rnnz_fifo_adj2, hls::stream<TTYPE> &A_fifo_adj3,
              hls::stream<int> &col_indices_fifo_adj3, hls::stream<int> &rnnz_fifo_adj3,
              hls::stream<TTYPE> &A_fifo_adj4, hls::stream<int> &col_indices_fifo_adj4,
              hls::stream<int> &rnnz_fifo_adj4, int N_adj, int M_adj, ap_uint<8> P_w[5], ap_int<8> zero_point_lhs,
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
              hls::stream_of_blocks<bufl> &linear_pipo,
              #else
              bufl linear_pipo,
              #endif
              int layer_loop, OUTTYPE *D1, OUTTYPE *D2, OUTTYPE *D3, OUTTYPE *D4, hls::stream<ASTYPE> &DS1,
              hls::stream<ASTYPE> &DS1R, hls::stream<ASTYPE> &DS1C, hls::stream<ASTYPE> &DS2, hls::stream<ASTYPE> &DS3,
              hls::stream<ASTYPE> &DS4)
{
    hls::stream<ITYPE> D_fifo1[B_WIDTH_BLOCK];
    #pragma HLS STREAM variable=D_fifo1 depth=FIFO_DEPTH
    hls::stream<ITYPE> D_fifo2[B_WIDTH_BLOCK];
    #pragma HLS STREAM variable=D_fifo2 depth=FIFO_DEPTH
    hls::stream<ITYPE> D_fifo3[B_WIDTH_BLOCK];
    #pragma HLS STREAM variable=D_fifo3 depth=FIFO_DEPTH
    hls::stream<ITYPE> D_fifo4[B_WIDTH_BLOCK];
    #pragma HLS STREAM variable=D_fifo4 depth=FIFO_DEPTH

    hls::stream<OUTTYPE> out_fifo1;
    #pragma HLS STREAM variable=out_fifo1 depth=FIFO_DEPTH

    hls::stream<ITYPE> write_fifo1[B_WIDTH_BLOCK];
    #pragma HLS STREAM variable=write_fifo1 depth=FIFO_DEPTH
    hls::stream<ITYPE> write_fifo2[B_WIDTH_BLOCK];
    #pragma HLS STREAM variable=write_fifo2 depth=FIFO_DEPTH
    hls::stream<ITYPE> write_fifo3[B_WIDTH_BLOCK];
    #pragma HLS STREAM variable=write_fifo3 depth=FIFO_DEPTH
    hls::stream<ITYPE> write_fifo4[B_WIDTH_BLOCK];
    #pragma HLS STREAM variable=write_fifo4 depth=FIFO_DEPTH

    #if (PIPO_BLOCKS >= 2)

    LOOP_ADJ: for (int B_index = 0; B_index < layer_loop; B_index++)
    {
    #else

    int B_index = 0;

        #endif

        #pragma HLS DATAFLOW

        std::cout << "adj layer " << B_index << std::endl;

        // ================ single thread (default build) ================
        #if ADJ_THREADS == 1

        #if (PIPO_BLOCKS >= 2)
        // wait for loop_fea to finish C = FEA x W of this layer
        hls::read_lock<buf> C_adj11(C_buffer11);
        #if (LINEAR_ENABLE == 1)
        hls::read_lock<bufl> linear_adj(linear_pipo);
        #else
        QLTYPE linear_adj[B_HEIGHT][B_WIDTH_BLOCK];
        #endif
        #endif
        #if FEA_THREADS == 2
        hls::read_lock<buf> C_adj21(C_buffer21);
        #endif

        int first_row1;
        int row_count1;

        int N_adj_block = N_adj / ADJ_THREADS;
        int N_adj_block_compute =
            N_adj / FEA_THREADS; // in compute2 each block only contains  N_adj/FEA_THREADS elements
        row_count1 = N_adj_block;
        first_row1 = 0;

        #if FEA_THREADS == 1
        #if (PIPO_BLOCKS >= 2)

        // OUT = ADJ x C (+ ReLU) -> D_fifo1
        compute2_1(model, srelu, N_adj_block, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_adj1,
                   col_indices_fifo_adj1, rnnz_fifo_adj1, C_adj11, D_fifo1, B_index);

        #else

        compute2_1(relu, N_adj_block, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_adj1,
                   col_indices_fifo_adj1, rnnz_fifo_adj1, C_buffer11, D_fifo1);
        #endif
        #endif
        #if FEA_THREADS == 2
        compute2_2(N_adj_block_compute, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_adj1,
                   col_indices_fifo_adj1, rnnz_fifo_adj1, C_adj11, C_adj21, D_fifo1);

        #endif

        // write write _fifo into D

        #if (PIPO_BLOCKS >= 2)
        writec(deq_factor, model, first_row1, row_count1, N_adj, P_w, D_fifo1, linear_adj, out_fifo1, B_index,
               layer_loop);
        #else
        writec(deq_factor, model, first_row1, row_count1, N_adj, P_w, D_fifo1, linear_pipo, D1, DS1, B_index,
               layer_loop);
        #endif

        // to DDR (D1) or to the AXI streams (DS1, DS1R, DS1C)
        writeout(model, first_row1, row_count1, N_adj, P_w, out_fifo1, D1, DS1, DS1R, DS1C, B_index, layer_loop);

        #endif

        // ================ 2 / 4 threads (old code) ================
        // note: ADJ_THREADS = 4 does not compile in the original code either
        // (gemm_mode, relu and stream_mode are not declared here)
        #if ADJ_THREADS == 2

        hls::read_lock<buf> C_adj11(C_buffer11);
        hls::read_lock<buf> C_adj12(C_buffer12);
        hls::read_lock<buf> C_adj21(C_buffer21);
        hls::read_lock<buf> C_adj22(C_buffer22);

        #if FEA_THREADS == 4
        hls::read_lock<buf> C_adj31(C_buffer31);
        hls::read_lock<buf> C_adj32(C_buffer32);
        hls::read_lock<buf> C_adj41(C_buffer41);
        hls::read_lock<buf> C_adj42(C_buffer42);
        #endif

        int first_row1, first_row2;
        int row_count1, row_count2;

        int N_adj_block = N_adj / ADJ_THREADS;
        int N_adj_rest = N_adj % ADJ_THREADS;
        int N_adj_block_compute =
            N_adj / FEA_THREADS; // in compute2 each block only contains  N_adj/FEA_THREADS elements
        row_count1 = N_adj_block;
        row_count2 = N_adj_block + N_adj_rest;
        ;
        first_row1 = 0;
        first_row2 = N_adj_block;

        std::cout << "Thread adj 1" << std::endl;
        reada2(first_row1, row_count1, B_index_loop, tail, A_fifo_adj1, col_indices_fifo_adj1, rnnz_fifo_adj1,
               rowPtr_adj1, columnIndex_adj1, values_adj1);
        std::cout << "Thread adj 2" << std::endl;
        reada2(first_row2, row_count2, B_index_loop, tail, A_fifo_adj2, col_indices_fifo_adj2, rnnz_fifo_adj2,
               rowPtr_adj2, columnIndex_adj2, values_adj2);

        #if FEA_THREADS == 2

        compute2_2(N_adj_block_compute, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_adj1,
                   col_indices_fifo_adj1, rnnz_fifo_adj1, C_adj11, C_adj21, D_fifo1, B_index, B_index_loop, tail);

        compute2_2(N_adj_block_compute, zero_point_lhs, zero_point_rhs, first_row2, row_count2, A_fifo_adj2,
                   col_indices_fifo_adj2, rnnz_fifo_adj2, C_adj12, C_adj22, D_fifo2, B_index, B_index_loop, tail);

        #endif

        #if FEA_THREADS == 4

        compute2_4(N_adj_block_compute, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_adj1,
                   col_indices_fifo_adj1, rnnz_fifo_adj1, C_adj11, C_adj21, C_adj31, C_adj41, D_fifo1, B_index,
                   B_index_loop, tail);

        compute2_4(N_adj_block_compute, zero_point_lhs, zero_point_rhs, first_row2, row_count2, A_fifo_adj2,
                   col_indices_fifo_adj2, rnnz_fifo_adj2, C_adj12, C_adj22, C_adj32, C_adj42, D_fifo2, B_index,
                   B_index_loop, tail);

        #endif

        writec(first_row1, row_count1, P_w, D_fifo1, D1, B_index, B_index_loop, tail);
        writec(first_row2, row_count2, P_w, D_fifo2, D2, B_index, B_index_loop, tail);

        #endif

        #if ADJ_THREADS == 4

        hls::read_lock<buf> C_adj11(C_buffer11);
        hls::read_lock<buf> C_adj12(C_buffer12);
        hls::read_lock<buf> C_adj13(C_buffer13);
        hls::read_lock<buf> C_adj14(C_buffer14);
        hls::read_lock<buf> C_adj21(C_buffer21);
        hls::read_lock<buf> C_adj22(C_buffer22);
        hls::read_lock<buf> C_adj23(C_buffer23);
        hls::read_lock<buf> C_adj24(C_buffer24);
        hls::read_lock<buf> C_adj31(C_buffer31);
        hls::read_lock<buf> C_adj32(C_buffer32);
        hls::read_lock<buf> C_adj33(C_buffer33);
        hls::read_lock<buf> C_adj34(C_buffer34);
        hls::read_lock<buf> C_adj41(C_buffer41);
        hls::read_lock<buf> C_adj42(C_buffer42);
        hls::read_lock<buf> C_adj43(C_buffer43);
        hls::read_lock<buf> C_adj44(C_buffer44);

        int first_row1, first_row2, first_row3, first_row4;
        int row_count1, row_count2, row_count3, row_count4;

        int N_adj_block = N_adj / 4;
        int N_adj_rest = N_adj % 4;
        row_count1 = N_adj_block;
        row_count2 = N_adj_block;
        row_count3 = N_adj_block;
        row_count4 = N_adj_block + N_adj_rest;
        first_row1 = 0;
        first_row2 = N_adj_block;
        first_row3 = 2 * N_adj_block;
        first_row4 = 3 * N_adj_block;

        compute2_4(relu, N_adj_block, zero_point_lhs, zero_point_rhs, first_row1, row_count1, A_fifo_adj1,
                   col_indices_fifo_adj1, rnnz_fifo_adj1, C_adj11, C_adj21, C_adj31, C_adj41, D_fifo1);
        compute2_4(relu, N_adj_block, zero_point_lhs, zero_point_rhs, first_row2, row_count2, A_fifo_adj2,
                   col_indices_fifo_adj2, rnnz_fifo_adj2, C_adj12, C_adj22, C_adj32, C_adj42, D_fifo2);
        compute2_4(relu, N_adj_block, zero_point_lhs, zero_point_rhs, first_row3, row_count3, A_fifo_adj3,
                   col_indices_fifo_adj3, rnnz_fifo_adj3, C_adj13, C_adj23, C_adj33, C_adj43, D_fifo3);
        compute2_4(relu, N_adj_block, zero_point_lhs, zero_point_rhs, first_row4, row_count4, A_fifo_adj4,
                   col_indices_fifo_adj4, rnnz_fifo_adj4, C_adj14, C_adj24, C_adj34, C_adj44, D_fifo4);

        writec(deq_factor, stream_mode, first_row1, row_count1, N_adj, P_w, D_fifo1, D1, DS1, B_index);
        writec(deq_factor, stream_mode, first_row2, row_count2, N_adj, P_w, D_fifo2, D2, DS2, B_index);
        writec(deq_factor, stream_mode, first_row3, row_count3, N_adj, P_w, D_fifo3, D3, DS3, B_index);
        writec(deq_factor, stream_mode, first_row4, row_count4, N_adj, P_w, D_fifo4, D4, DS4, B_index);

        #endif

        #if (PIPO_BLOCKS >= 2)
    }

    #endif
}

// ----------------------------------------------------------------------------
// Runs loop_attention and loop_adj in parallel (DATAFLOW) for all layers.
// ----------------------------------------------------------------------------
void loop_adj2(int nnz_adj1, int nnz_adj2, int nnz_adj3, int nnz_adj4, int beta_qu, int f_align,
               float quantization_scale_adj, float quantization_scale_w[5], float deq_factor[5], ap_uint<1> model[5][8],
               float srelu[5], int *rowPtr_adj1, int *rowPtr_adj2, int *rowPtr_adj3, int *rowPtr_adj4,
               int *columnIndex_adj1, int *columnIndex_adj2, int *columnIndex_adj3, int *columnIndex_adj4,
               INTYPE *values_adj1, INTYPE *values_adj2, INTYPE *values_adj3, INTYPE *values_adj4, int N_adj, int M_adj,
               ap_uint<8> P_w[5], ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, INTYPE *A,
               #if (PIPO_BLOCKS >= 2)
               hls::stream_of_blocks<buf> &A_buffer11, hls::stream_of_blocks<buf> &A_buffer21,
               #else
               buf A_buffer11, hls::stream_of_blocks<buf> &A_buffer21,
               #endif
               hls::stream_of_blocks<buf> &A_buffer31, hls::stream_of_blocks<buf> &A_buffer41, OUTTYPE *E1, OUTTYPE *S1,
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
               hls::stream_of_blocks<bufl> &linear_pipo,
               #else
               bufl linear_pipo,
               #endif
               int layer_loop, OUTTYPE *D1, OUTTYPE *D2, OUTTYPE *D3, OUTTYPE *D4, hls::stream<ASTYPE> &DS1,
               hls::stream<ASTYPE> &DS1R, hls::stream<ASTYPE> &DS1C, hls::stream<ASTYPE> &DS2, hls::stream<ASTYPE> &DS3,
               hls::stream<ASTYPE> &DS4)
{
    // FIFOs from loop_attention to loop_adj: rnnz, value and column of each adjacency non-zero
    hls::stream<int> rnnz_att1("rnnz_att1 stream");
    #pragma HLS STREAM variable= rnnz_att1 depth=FIFO_DEPTH
    hls::stream<ITYPE> values_att1("values_att1 stream");
    #pragma HLS STREAM variable= values_att1 depth=FIFO_DEPTH
    hls::stream<int> columnIndex_att1("columnIndex_att1 stream");
    #pragma HLS STREAM variable= columnIndex_att1 depth=FIFO_DEPTH

    hls::stream<int> rnnz_att2;
    #pragma HLS STREAM variable= rnnz_att2 depth=FIFO_DEPTH
    hls::stream<ITYPE> values_att2;
    #pragma HLS STREAM variable= values_att2 depth=FIFO_DEPTH
    hls::stream<int> columnIndex_att2;
    #pragma HLS STREAM variable= columnIndex_att2 depth=FIFO_DEPTH

    hls::stream<int> rnnz_att3;
    #pragma HLS STREAM variable= rnnz_att3 depth=FIFO_DEPTH
    hls::stream<ITYPE> values_att3;
    #pragma HLS STREAM variable= values_att3 depth=FIFO_DEPTH
    hls::stream<int> columnIndex_att3;
    #pragma HLS STREAM variable= columnIndex_att3 depth=FIFO_DEPTH

    hls::stream<int> rnnz_att4;
    #pragma HLS STREAM variable= rnnz_att4 depth=FIFO_DEPTH
    hls::stream<ITYPE> values_att4;
    #pragma HLS STREAM variable= values_att4 depth=FIFO_DEPTH
    hls::stream<int> columnIndex_att4;
    #pragma HLS STREAM variable= columnIndex_att4 depth=FIFO_DEPTH

    #pragma HLS DATAFLOW

    loop_attention(deq_factor, beta_qu, f_align, quantization_scale_adj, quantization_scale_w, model, nnz_adj1,
                   nnz_adj2, nnz_adj3, nnz_adj4, rowPtr_adj1, rowPtr_adj2, rowPtr_adj3, rowPtr_adj4, columnIndex_adj1,
                   columnIndex_adj2, columnIndex_adj3, columnIndex_adj4, values_adj1, values_adj2, values_adj3,
                   values_adj4, N_adj, M_adj, P_w, A, A_buffer11, A_buffer21, A_buffer31, A_buffer41, E1, S1, rnnz_att1,
                   columnIndex_att1, values_att1, rnnz_att2, columnIndex_att2, values_att2, rnnz_att3, columnIndex_att3,
                   values_att3, rnnz_att4, columnIndex_att4, values_att4, layer_loop);

    std::cout << "Done loop attention" << std::endl;

    loop_adj(deq_factor, model, srelu, values_att1, columnIndex_att1, rnnz_att1, values_att2, columnIndex_att2,
             rnnz_att2, values_att3, columnIndex_att3, rnnz_att3, values_att4, columnIndex_att4, rnnz_att4, N_adj,
             M_adj, P_w, zero_point_lhs, zero_point_rhs, C_buffer11, C_buffer12, C_buffer13, C_buffer14, C_buffer21,
             C_buffer22, C_buffer23, C_buffer24, C_buffer31, C_buffer32, C_buffer33, C_buffer34, C_buffer41, C_buffer42,
             C_buffer43, C_buffer44, linear_pipo, layer_loop, D1, D2, D3, D4, DS1, DS1R, DS1C, DS2, DS3, DS4);

    std::cout << "Done loop adj" << std::endl;
}


// ============================================================================
// Part 2: adjacency read + attention, per layer (loop_attention)
// (formerly loop_attention.cpp)
// ============================================================================


// loop_attention: adjacency read + attention stage, repeated for every layer.
//
// For every layer (B_index) it:
//   1. loads and quantizes the attention vector a (array A from DDR)
//   2. reads the adjacency matrix (reada2_* if GAT is enabled, reada22_* if not)
//   3. if GAT: computes e = LeakyReLU(Wh1 + Wh2), writes e to E1,
//      computes softmax attention, writes it to S1
//   4. sends (value, column, rnnz) of the - possibly attention-weighted -
//      adjacency to loop_adj through val_att_fifo / col_att_fifo / rnnz_att_fifo


// ----------------------------------------------------------------------------
// Adjacency read + attention, for every layer (see the Part 2 intro above).
// ----------------------------------------------------------------------------
void loop_attention(float deq_factor[5], int beta_qu, int f_align, float quantization_scale_adj,
                    float quantization_scale_w[5], ap_uint<1> model[5][8], int nnz_adj1, int nnz_adj2, int nnz_adj3,
                    int nnz_adj4, int *rowPtr_adj1, int *rowPtr_adj2, int *rowPtr_adj3, int *rowPtr_adj4,
                    int *columnIndex_adj1, int *columnIndex_adj2, int *columnIndex_adj3, int *columnIndex_adj4,
                    INTYPE *values_adj1, INTYPE *values_adj2, INTYPE *values_adj3, INTYPE *values_adj4, int N_adj,
                    int M_adj, ap_uint<8> P_w[5], INTYPE *A,
                    #if (PIPO_BLOCKS >= 2)
                    hls::stream_of_blocks<buf> &A_buffer11, hls::stream_of_blocks<buf> &A_buffer21,
                    #else
                    buf A_buffer11, hls::stream_of_blocks<buf> &A_buffer21,
                    #endif
                    hls::stream_of_blocks<buf> &A_buffer31, hls::stream_of_blocks<buf> &A_buffer41, OUTTYPE *E1,
                    OUTTYPE *S1, hls::stream<int> &rnnz_att_fifo1, hls::stream<int> &col_att_fifo1,
                    hls::stream<TTYPE> &val_att_fifo1, hls::stream<int> &rnnz_att_fifo2,
                    hls::stream<int> &col_att_fifo2, hls::stream<TTYPE> &val_att_fifo2,
                    hls::stream<int> &rnnz_att_fifo3, hls::stream<int> &col_att_fifo3,
                    hls::stream<TTYPE> &val_att_fifo3, hls::stream<int> &rnnz_att_fifo4,
                    hls::stream<int> &col_att_fifo4, hls::stream<TTYPE> &val_att_fifo4, int layer_loop)

{
    hls::stream<TTYPE> EO_fifo1("EO fifo1");
    #pragma HLS STREAM variable=EO_fifo1 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = EO_fifo1 type=FIFO impl=URAM
    hls::stream<int> EO_rnnz_fifo1("EO rnnz fifo1");
    ;
    #pragma HLS STREAM variable=EO_rnnz_fifo1 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = EO_rnnz_fifo1 type=FIFO impl=URAM
    hls::stream<TTYPE> SO_fifo1("SO fifo1");
    #pragma HLS STREAM variable=SO_fifo1 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = SO_fifo1 type=FIFO impl=URAM
    hls::stream<int> SO_rnnz_fifo1("SO rnnz fifo1");
    ;
    #pragma HLS STREAM variable=SO_rnnz_fifo1 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = SO_rnnz_fifo1 type=FIFO impl=URAM

    hls::stream<TTYPE> EO_fifo2("EO fifo2");
    #pragma HLS STREAM variable=EO_fifo2 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = EO_fifo2 type=FIFO impl=URAM
    hls::stream<int> EO_rnnz_fifo2("EO rnnz fifo2");
    ;
    #pragma HLS STREAM variable=EO_rnnz_fifo2 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = EO_rnnz_fifo2 type=FIFO impl=URAM
    hls::stream<TTYPE> SO_fifo2("SO fifo2");
    #pragma HLS STREAM variable=SO_fifo2 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = SO_fifo2 type=FIFO impl=URAM
    hls::stream<int> SO_rnnz_fifo2("SO rnnz fifo2");
    ;
    #pragma HLS STREAM variable=SO_rnnz_fifo2 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = SO_rnnz_fifo2 type=FIFO impl=URAM

    hls::stream<TTYPE> EO_fifo3("EO fifo3");
    #pragma HLS STREAM variable=EO_fifo3 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = EO_fifo3 type=FIFO impl=URAM
    hls::stream<int> EO_rnnz_fifo3("EO rnnz fifo3");
    ;
    #pragma HLS STREAM variable=EO_rnnz_fifo3 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = EO_rnnz_fifo3 type=FIFO impl=URAM
    hls::stream<TTYPE> SO_fifo3("SO fifo3");
    #pragma HLS STREAM variable=SO_fifo3 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = SO_fifo3 type=FIFO impl=URAM
    hls::stream<int> SO_rnnz_fifo3("SO rnnz fifo3");
    ;
    #pragma HLS STREAM variable=SO_rnnz_fifo3 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = SO_rnnz_fifo3 type=FIFO impl=URAM

    hls::stream<TTYPE> EO_fifo4("EO fifo4");
    #pragma HLS STREAM variable=EO_fifo4 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = EO_fifo4 type=FIFO impl=URAM
    hls::stream<int> EO_rnnz_fifo4("EO rnnz fifo4");
    ;
    #pragma HLS STREAM variable=EO_rnnz_fifo4 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = EO_rnnz_fifo4 type=FIFO impl=URAM
    hls::stream<TTYPE> SO_fifo4("SO fifo4");
    #pragma HLS STREAM variable=SO_fifo4 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = SO_fifo4 type=FIFO impl=URAM
    hls::stream<int> SO_rnnz_fifo4("SO rnnz fifo4");
    ;
    #pragma HLS STREAM variable=SO_rnnz_fifo4 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = SO_rnnz_fifo4 type=FIFO impl=URAM

    hls::stream<TTYPE> max_fifo1("max_fifo1");
    #pragma HLS STREAM variable=max_fifo1 depth=FIFO_DEPTH
    hls::stream<TTYPE> E_fifo1("E fifo1");
    #pragma HLS STREAM variable=E_fifo1 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = E_fifo1 type=FIFO impl=URAM
    hls::stream<ATYPE> A_fifo1("A fifo1");
// This seems the adj size which is problematic to store
    #pragma HLS STREAM variable=A_fifo1 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = A_fifo1 type=FIFO impl=URAM
    hls::stream<int> E_col_indices_fifo1("E col fifo1");
    #pragma HLS STREAM variable=E_col_indices_fifo1 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = E_col_indices_fifo1 type=FIFO impl=URAM
    hls::stream<int> E_rnnz_fifo1;
    #pragma HLS STREAM variable=E_rnnz_fifo1 depth=FIFO_DEPTH

    hls::stream<TTYPE> max_fifo2("max_fifo2");
    #pragma HLS STREAM variable=max_fifo2 depth=FIFO_DEPTH
    hls::stream<TTYPE> E_fifo2("E fifo2");
    #pragma HLS STREAM variable=E_fifo2 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = E_fifo2 type=FIFO impl=URAM
    hls::stream<ATYPE> A_fifo2("A fifo2");
// This seems the adj size which is problematic to store
    #pragma HLS STREAM variable=A_fifo2 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = A_fifo2 type=FIFO impl=URAM
    hls::stream<int> E_col_indices_fifo2("E col fifo2");
    #pragma HLS STREAM variable=E_col_indices_fifo2 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = E_col_indices_fifo2 type=FIFO impl=URAM
    hls::stream<int> E_rnnz_fifo2;
    #pragma HLS STREAM variable=E_rnnz_fifo2 depth=FIFO_DEPTH

    hls::stream<TTYPE> max_fifo3("max_fifo3");
    #pragma HLS STREAM variable=max_fifo3 depth=FIFO_DEPTH
    hls::stream<TTYPE> E_fifo3("E fifo3");
    #pragma HLS STREAM variable=E_fifo3 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = E_fifo3 type=FIFO impl=URAM
    hls::stream<ATYPE> A_fifo3("A fifo3");
// This seems the adj size which is problematic to store
    #pragma HLS STREAM variable=A_fifo3 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = A_fifo3 type=FIFO impl=URAM
    hls::stream<int> E_col_indices_fifo3("E col fifo3");
    #pragma HLS STREAM variable=E_col_indices_fifo3 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = E_col_indices_fifo3 type=FIFO impl=URAM
    hls::stream<int> E_rnnz_fifo3;
    #pragma HLS STREAM variable=E_rnnz_fifo3 depth=FIFO_DEPTH

    hls::stream<TTYPE> max_fifo4("max_fifo4");
    #pragma HLS STREAM variable=max_fifo4 depth=FIFO_DEPTH
    hls::stream<TTYPE> E_fifo4("E fifo4");
    #pragma HLS STREAM variable=E_fifo4 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = E_fifo4 type=FIFO impl=URAM
    hls::stream<ATYPE> A_fifo4("A fifo4");
// This seems the adj size which is problematic to store
    #pragma HLS STREAM variable=A_fifo4 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = A_fifo4 type=FIFO impl=URAM
    hls::stream<int> E_col_indices_fifo4("E col fifo4");
    #pragma HLS STREAM variable=E_col_indices_fifo4 depth=FIFO_DEPTH_ATTN
    #pragma HLS bind_storage variable = E_col_indices_fifo4 type=FIFO impl=URAM
    hls::stream<int> E_rnnz_fifo4;
    #pragma HLS STREAM variable=E_rnnz_fifo4 depth=FIFO_DEPTH

    hls::stream<int> rnnz_fifo_adj1;
    #pragma HLS STREAM variable=rnnz_fifo_adj1 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_adj1_total_e;
    #pragma HLS STREAM variable=rnnz_fifo_adj1_total_e depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_adj1_total_s;
    #pragma HLS STREAM variable=rnnz_fifo_adj1_total_s depth=FIFO_DEPTH
    hls::stream<ATYPE> A_fifo_adj1("A fifo adj1");
    #pragma HLS STREAM variable=A_fifo_adj1 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_adj1("col fifo1");
    #pragma HLS STREAM variable=col_indices_fifo_adj1 depth=FIFO_DEPTH

    hls::stream<int> rnnz_fifo_adj2;
    #pragma HLS STREAM variable=rnnz_fifo_adj2 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_adj2_total_e;
    #pragma HLS STREAM variable=rnnz_fifo_adj2_total_e depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_adj2_total_s;
    #pragma HLS STREAM variable=rnnz_fifo_adj2_total_s depth=FIFO_DEPTH
    hls::stream<ATYPE> A_fifo_adj2("A fifo adj2");
    #pragma HLS STREAM variable=A_fifo_adj2 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_adj2("col fifo2");
    #pragma HLS STREAM variable=col_indices_fifo_adj2 depth=FIFO_DEPTH

    hls::stream<int> rnnz_fifo_adj3;
    #pragma HLS STREAM variable=rnnz_fifo_adj3 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_adj3_total_e;
    #pragma HLS STREAM variable=rnnz_fifo_adj3_total_e depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_adj3_total_s;
    #pragma HLS STREAM variable=rnnz_fifo_adj3_total_s depth=FIFO_DEPTH
    hls::stream<ATYPE> A_fifo_adj3("A fifo adj3");
    #pragma HLS STREAM variable=A_fifo_adj3 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_adj3("col fifo3");
    #pragma HLS STREAM variable=col_indices_fifo_adj3 depth=FIFO_DEPTH

    hls::stream<int> rnnz_fifo_adj4;
    #pragma HLS STREAM variable=rnnz_fifo_adj4 depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_adj4_total_e;
    #pragma HLS STREAM variable=rnnz_fifo_adj4_total_e depth=FIFO_DEPTH
    hls::stream<int> rnnz_fifo_adj4_total_s;
    #pragma HLS STREAM variable=rnnz_fifo_adj4_total_s depth=FIFO_DEPTH
    hls::stream<ATYPE> A_fifo_adj4("A fifo adj4");
    #pragma HLS STREAM variable=A_fifo_adj4 depth=FIFO_DEPTH
    hls::stream<int> col_indices_fifo_adj4("col fifo4");
    #pragma HLS STREAM variable=col_indices_fifo_adj4 depth=FIFO_DEPTH

    // attention vector a (2 x B_WIDTH_BLOCK values)
    BTYPE ate_m1[2 * C_WIDTH];

    #if (PIPO_BLOCKS >= 2)

    LOOP_ATTN: for (int B_index = 0; B_index < layer_loop; B_index++)
    {
    #else
    int B_index = 0;
        #endif

        std::cout << "attention layer " << B_index << std::endl;

        #pragma HLS DATAFLOW

        // ================ single thread (default build) ================
        #if ADJ_THREADS == 1

        // load A (trained parameters in pygat)

        for (int j = 0; j < 2 * B_WIDTH_BLOCK; j++)
        {
            #pragma HLS PIPELINE
            BTYPE ate_temp;
            INTYPE AF = A[j];
            #if (INT_QUANT_W == 1)
            quantw(ate_temp, AF, quantization_scale_w, f_align, beta_qu, B_index);
            #else
            ate_temp = AF;
            #endif
            ate_m1[j] = ate_temp;
        }

        // stream adj

        int first_row1;
        int row_count1;

        int N_adj_block = N_adj / ADJ_THREADS;
        int N_adj_block_compute =
            N_adj / FEA_THREADS; // in compute2 each block only contains  N_adj/FEA_THREADS elements
        row_count1 = N_adj_block;
        first_row1 = 0;

        // GAT build: read ADJ, compute e and the softmax attention
        #if GAT_ENABLE == 1
        std::cout << "Read ADJ data" << std::endl;

        #if (COO_MODE == 0)
        reada2_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row1, row_count1, A_fifo_adj1,
                   col_indices_fifo_adj1, rnnz_fifo_adj1_total_e, rnnz_fifo_adj1_total_s, rnnz_fifo_adj1, rowPtr_adj1,
                   columnIndex_adj1, values_adj1);
        #else
        reada2_coo(nnz_adj1, beta_qu, f_align, quantization_scale_adj, model, M_adj, first_row1, row_count1,
                   A_fifo_adj1, col_indices_fifo_adj1, rnnz_fifo_adj1_total_e, rnnz_fifo_adj1_total_s, rnnz_fifo_adj1,
                   rowPtr_adj1, columnIndex_adj1, values_adj1, B_index);
        #endif

        // generate stream with attention

        #if (FAST_ATTENTION == 1)

        std::cout << "prepare fast attention mechanism" << std::endl;

        prepare_attentional_mechanism_input2(model, row_count1, P_w, A_buffer11, A_fifo_adj1, col_indices_fifo_adj1,
                                             rnnz_fifo_adj1, E_col_indices_fifo1, E_rnnz_fifo1, A_fifo1, E_fifo1,
                                             max_fifo1, ate_m1, EO_fifo1, EO_rnnz_fifo1, B_index);

        std::cout << "write e out" << std::endl;
        // write e out

        writes(deq_factor, model, first_row1, row_count1, N_adj, P_w, EO_fifo1, rnnz_fifo_adj1_total_e, E1, B_index);

        // compute attention

        std::cout << "compute fast attention" << std::endl;

        compute_attention2(model, row_count1, A_fifo1, E_col_indices_fifo1, E_rnnz_fifo1, E_fifo1, max_fifo1,
                           val_att_fifo1, col_att_fifo1, rnnz_att_fifo1, SO_fifo1, SO_rnnz_fifo1, B_index);

        std::cout << "done fast attention" << std::endl;

        // write s out
        std::cout << "write s out" << std::endl;
        float deq_dummy[5] = {1.0};
        writes(deq_dummy, model, first_row1, row_count1, N_adj, P_w, SO_fifo1, rnnz_fifo_adj1_total_s, S1, B_index);

        #else

        prepare_attentional_mechanism_input(N_adj, P_w, C_buffer, E_fifo, ate_m);

        // compute attention

        std::cout << "compute attention" << std::endl;

        compute_attention(N_adj, A_fifo_adj, col_indices_fifo_adj, rnnz_fifo_adj, E_fifo, val_att_fifo, col_att_fifo,
                          rnnz_att_fifo);

        std::cout << "done attention" << std::endl;

        #endif

        // no GAT: read ADJ and send it straight to loop_adj
        #else // GAT DISABLE
        std::cout << "Read ADJ data" << std::endl;
        hls::stream<ATYPE> val_att_fifo1_int;
        #if (COO_MODE == 0)
        reada22_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row1, row_count1, val_att_fifo1,
                    col_att_fifo1, rnnz_att_fifo1, rowPtr_adj1, columnIndex_adj1, values_adj1);
        #else
        reada22_coo(nnz_adj1, beta_qu, f_align, quantization_scale_adj, model, M_adj, first_row1, row_count1,
                    val_att_fifo1, col_att_fifo1, rnnz_att_fifo1, rowPtr_adj1, columnIndex_adj1, values_adj1, B_index);
        #endif

        #endif

        #endif

        // ================ 4 threads (ADJ_THREADS == 4) ================
        #if ADJ_THREADS == 4

        for (int j = 0; j < 2 * B_WIDTH_BLOCK; j++)
        {
            #pragma HLS PIPELINE
            ate_m1[j] = A[j];
        }

        // stream adj

        int first_row1, first_row2, first_row3, first_row4;
        int row_count1, row_count2, row_count3, row_count4;

        int N_adj_block = N_adj / ADJ_THREADS;
        int N_adj_block_compute =
            N_adj / FEA_THREADS; // in compute2 each block only contains  N_adj/FEA_THREADS elements
        int N_adj_rest = N_adj % 4;
        row_count1 = N_adj_block;
        row_count2 = N_adj_block;
        row_count3 = N_adj_block;
        row_count4 = N_adj_block + N_adj_rest;
        first_row1 = 0;
        first_row2 = N_adj_block;
        first_row3 = 2 * N_adj_block;
        first_row4 = 3 * N_adj_block;

        #if GAT_ENABLE == 1
        std::cout << "Read ADJ data" << std::endl;

        #if (COO_MODE == 0)
        reada2_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row1, row_count1, A_fifo_adj1,
                   col_indices_fifo_adj1, rnnz_fifo_adj1_total_e, rnnz_fifo_adj1_total_s, rnnz_fifo_adj1, rowPtr_adj1,
                   columnIndex_adj1, values_adj1);
        reada2_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row2, row_count2, A_fifo_adj2,
                   col_indices_fifo_adj2, rnnz_fifo_adj2_total_e, rnnz_fifo_adj2_total_s, rnnz_fifo_adj2, rowPtr_adj2,
                   columnIndex_adj2, values_adj2);
        reada2_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row3, row_count3, A_fifo_adj3,
                   col_indices_fifo_adj3, rnnz_fifo_adj3_total_e, rnnz_fifo_adj3_total_s, rnnz_fifo_adj3, rowPtr_adj3,
                   columnIndex_adj3, values_adj3);
        reada2_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row4, row_count4, A_fifo_adj4,
                   col_indices_fifo_adj4, rnnz_fifo_adj4_total_e, rnnz_fifo_adj4_total_s, rnnz_fifo_adj4, rowPtr_adj4,
                   columnIndex_adj4, values_adj4);
        #else
        reada2_coo(nnz_adj1, beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row1, row_count1,
                   A_fifo_adj1, col_indices_fifo_adj1, rnnz_fifo_adj1_total_e, rnnz_fifo_adj1_total_s, rnnz_fifo_adj1,
                   rowPtr_adj1, columnIndex_adj1, values_adj1);
        reada2_coo(nnz_adj2, beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row2, row_count2,
                   A_fifo_adj2, col_indices_fifo_adj2, rnnz_fifo_adj2_total_e, rnnz_fifo_adj2_total_s, rnnz_fifo_adj2,
                   rowPtr_adj2, columnIndex_adj2, values_adj2);
        reada2_coo(nnz_adj3, beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row3, row_count3,
                   A_fifo_adj3, col_indices_fifo_adj3, rnnz_fifo_adj3_total_e, rnnz_fifo_adj3_total_s, rnnz_fifo_adj3,
                   rowPtr_adj3, columnIndex_adj3, values_adj3);
        reada2_coo(nnz_adj4, beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row4, row_count4,
                   A_fifo_adj4, col_indices_fifo_adj4, rnnz_fifo_adj4_total_e, rnnz_fifo_adj4_total_s, rnnz_fifo_adj4,
                   rowPtr_adj4, columnIndex_adj4, values_adj4);
        #endif

        // generate stream with attention

        #if (FAST_ATTENTION == 1)

        std::cout << "prepare fast attention mechanism" << std::endl;

        prepare_attentional_mechanism_inputx4(
            gat_mode, row_count1, row_count2, row_count3, row_count4, P_w, A_buffer11, A_buffer21, A_buffer31,
            A_buffer41, A_fifo_adj1, A_fifo_adj2, A_fifo_adj3, A_fifo_adj4, col_indices_fifo_adj1,
            col_indices_fifo_adj2, col_indices_fifo_adj3, col_indices_fifo_adj4, rnnz_fifo_adj1, rnnz_fifo_adj2,
            rnnz_fifo_adj3, rnnz_fifo_adj4, E_col_indices_fifo1, E_col_indices_fifo2, E_col_indices_fifo3,
            E_col_indices_fifo4, E_rnnz_fifo1, E_rnnz_fifo2, E_rnnz_fifo3, E_rnnz_fifo4, A_fifo1, A_fifo2, A_fifo3,
            A_fifo4, E_fifo1, E_fifo2, E_fifo3, E_fifo4, max_fifo1, max_fifo2, max_fifo3, max_fifo4, ate_m1, EO_fifo1,
            EO_fifo2, EO_fifo3, EO_fifo4, EO_rnnz_fifo1, EO_rnnz_fifo2, EO_rnnz_fifo3, EO_rnnz_fifo4);

        writesx4(deq_factor, gat_mode, row_count1, row_count2, row_count3, row_count4, EO_fifo1, EO_fifo2, EO_fifo3,
                 EO_fifo4, rnnz_fifo_adj1_total_e, rnnz_fifo_adj2_total_e, rnnz_fifo_adj3_total_e,
                 rnnz_fifo_adj4_total_e, E1, B_index);

        // compute attention

        std::cout << "compute fast attention" << std::endl;

        compute_attention2(gat_mode, row_count1, A_fifo1, E_col_indices_fifo1, E_rnnz_fifo1, E_fifo1, max_fifo1,
                           val_att_fifo1, col_att_fifo1, rnnz_att_fifo1, SO_fifo1, SO_rnnz_fifo1);
        compute_attention2(gat_mode, row_count2, A_fifo2, E_col_indices_fifo2, E_rnnz_fifo2, E_fifo2, max_fifo2,
                           val_att_fifo2, col_att_fifo2, rnnz_att_fifo2, SO_fifo2, SO_rnnz_fifo2);
        compute_attention2(gat_mode, row_count3, A_fifo3, E_col_indices_fifo3, E_rnnz_fifo3, E_fifo3, max_fifo3,
                           val_att_fifo3, col_att_fifo3, rnnz_att_fifo3, SO_fifo3, SO_rnnz_fifo3);
        compute_attention2(gat_mode, row_count4, A_fifo4, E_col_indices_fifo4, E_rnnz_fifo4, E_fifo4, max_fifo4,
                           val_att_fifo4, col_att_fifo4, rnnz_att_fifo4, SO_fifo4, SO_rnnz_fifo4);

        float deq_dummy = 1.0;
        writesx4(deq_dummy, gat_mode, row_count1, row_count2, row_count3, row_count4, SO_fifo1, SO_fifo2, SO_fifo3,
                 SO_fifo4, rnnz_fifo_adj1_total_s, rnnz_fifo_adj2_total_s, rnnz_fifo_adj3_total_s,
                 rnnz_fifo_adj4_total_s, S1, B_index);

        std::cout << "done fast attention" << std::endl;

        #else

        prepare_attentional_mechanism_input(N_adj, P_w, C_buffer, E_fifo, ate_m);

        // compute attention

        std::cout << "compute attention" << std::endl;

        compute_attention(N_adj, A_fifo_adj, col_indices_fifo_adj, rnnz_fifo_adj, E_fifo, val_att_fifo, col_att_fifo,
                          rnnz_att_fifo);

        std::cout << "done attention" << std::endl;

        #endif

        #else // GAT DISABLE
        std::cout << "Read ADJ data" << std::endl;
        #if (COO_MODE == 0)
        reada22_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row1, row_count1, val_att_fifo1,
                    col_att_fifo1, rnnz_att_fifo1, rowPtr_adj1, columnIndex_adj1, values_adj1);
        reada22_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row2, row_count2, val_att_fifo2,
                    col_att_fifo2, rnnz_att_fifo2, rowPtr_adj2, columnIndex_adj2, values_adj2);
        reada22_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row3, row_count3, val_att_fifo3,
                    col_att_fifo3, rnnz_att_fifo3, rowPtr_adj3, columnIndex_adj3, values_adj3);
        reada22_csr(beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row4, row_count4, val_att_fifo4,
                    col_att_fifo4, rnnz_att_fifo4, rowPtr_adj4, columnIndex_adj4, values_adj4);
        #else
        reada22_coo(nnz_adj1, beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row1, row_count1,
                    val_att_fifo1, col_att_fifo1, rnnz_att_fifo1, rowPtr_adj1, columnIndex_adj1, values_adj1);
        reada22_coo(nnz_adj2, beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row2, row_count2,
                    val_att_fifo2, col_att_fifo2, rnnz_att_fifo2, rowPtr_adj2, columnIndex_adj2, values_adj2);
        reada22_coo(nnz_adj3, beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row3, row_count3,
                    val_att_fifo3, col_att_fifo3, rnnz_att_fifo3, rowPtr_adj3, columnIndex_adj3, values_adj3);
        reada22_coo(nnz_adj4, beta_qu, f_align, quantization_scale_adj, gemm_mode, M_adj, first_row4, row_count4,
                    val_att_fifo4, col_att_fifo4, rnnz_att_fifo4, rowPtr_adj4, columnIndex_adj4, values_adj4);
        #endif

        #endif
        #endif

        #if (PIPO_BLOCKS >= 2)
    }
    #endif
}


// ============================================================================
// Part 3: GAT attention kernels
// (formerly attention.cpp)
// ============================================================================


// GAT attention.
//
// For a GAT layer the adjacency values are replaced by attention weights:
//   1. mxv      : Wh1[i] = C[i,:] . a[0:P],   Wh2[i] = C[i,:] . a[P:2P]
//                 (C = FEA x W from compute1, a = trained attention vector)
//   2. prepare_attentional_mechanism_input2 :
//                 e(i,j) = LeakyReLU(Wh1[i] + Wh2[j]) for every edge (i,j) of ADJ
//                 and the maximum of each row (for a stable softmax)
//   3. compute_attention2 :
//                 softmax over each row: att(i,j) = exp(e - max) / sum
//                 The sum also includes the non-edges of the row (as in pyGAT,
//                 where non-edges are filled with a very negative number):
//                 they are added as (N - rnnz) * exp(fixed_val - max).
// The attention values then replace the adjacency values in ADJ x C.
// When gat_mode = 0 the adjacency values just pass through unchanged.
//
//   *x4 / mxv1 / mxv4 / generate_attention_candidates : 4-thread versions
//   func_* : sub-functions only used by the "func_loops" version of
//            compute_attention2, which is disabled (func_loops is never defined)

/*
 * Graph-attention (GAT / GATv2) compute kernels of the SGRACE accelerator.
 *
 * Function overview:
 *   - mxv                                   : node projections Wh1, Wh2 (single thread)
 *   - mxv1, mxv4                            : node projections for the 4-thread build
 *   - prepare_attentional_mechanism_input2  : edge scores e(i,j) and row maxima
 *   - generate_attention_candidates,
 *     prepare_attentional_mechanism_inputx4 : edge scores for the 4-thread build
 *   - compute_attention2                    : row-wise softmax and output
 *   - func_rnnz, func_exp, func_fixed,
 *     func_div                              : stages of the disabled func_loops variant
 *
 * Build-time configuration (see sgrace_main.h):
 *   - GATV2       : 1 = GATv2 (LeakyReLU applied to Wh1/Wh2), 0 = standard GAT
 *                   (LeakyReLU applied to Wh1[i] + Wh2[j]).
 *   - FIXEDPOINT  : selects hls::exp (fixed point) or hls::half_exp (half precision).
 *   - ATEN_BLOCK  : number of rows processed together in the softmax.
 *   - PIPO_BLOCKS : >= 2 reads the C matrix through a ping-pong read lock.
 *
 * The LeakyReLU negative slope is 0.2 throughout, as in pyGAT.
 */


// ----------------------------------------------------------------------------
// Wh1[i] = C[i,:] . a[0:B_WIDTH_BLOCK]   and   Wh2[i] = C[i,:] . a[B_WIDTH_BLOCK:2*B_WIDTH_BLOCK]
// for every node i. Two columns are processed per loop iteration.
// ----------------------------------------------------------------------------
/**
 * @brief  Project every node onto the two halves of the attention vector.
 *
 * @param M      Number of nodes (rows of C_mxv) to process.
 * @param P_w    Number of output features of the layer (not used; the full
 *               B_WIDTH_BLOCK width is always processed).
 * @param C_mxv  Transformed features Wh = FEA x W, indexed [node][feature].
 * @param A      Attention vector a, length 2 * B_WIDTH_BLOCK.
 * @param WH1    [out] Wh1[i] = Wh[i,:] . a[0:B_WIDTH_BLOCK] (source-node term).
 * @param WH2    [out] Wh2[i] = Wh[i,:] . a[B_WIDTH_BLOCK:2*B_WIDTH_BLOCK] (neighbour term).
 *
 * @note Features beyond P_w are expected to be zero in C_mxv, so they do not
 *       contribute to the dot products.
 */
void mxv(int M, int P_w, QTYPE C_mxv[B_HEIGHT][B_WIDTH_BLOCK], BTYPE *A, TTYPE *WH1, TTYPE *WH2)
{
    ITYPE acc1, acc2; // final dot products for the current node
    BTYPE ate_m_int[B_WIDTH_BLOCK * 2];
    #pragma HLS array_partition variable=ate_m_int type=complete

    // copy the attention vector a into registers
    PRELOAD: for (int i = 0; i < B_WIDTH_BLOCK * 2; i++)
    {
        #pragma HLS PIPELINE
        ate_m_int[i] = A[i];
    }

    LOOP_MXV3: for (int i = 0; i < M; i++)
    {
        // Separate accumulators for even and odd columns remove the loop-carried
        // dependency on a single adder, allowing two columns per cycle at II=1
        ITYPE acc11 = 0;
        ITYPE acc21 = 0;
        ITYPE acc12 = 0;
        ITYPE acc22 = 0;

        LOOP_MXV4: for (int j = 0; j < B_WIDTH_BLOCK; j += 2)
        {
            #pragma HLS PIPELINE II=1
            acc11 += C_mxv[i][j] * ate_m_int[j];
            acc21 += C_mxv[i][j] * ate_m_int[j + B_WIDTH_BLOCK];
            acc12 += C_mxv[i][j + 1] * ate_m_int[j + 1];
            acc22 += C_mxv[i][j + 1] * ate_m_int[j + 1 + B_WIDTH_BLOCK];
        }
        acc1 = acc11 + acc12;
        acc2 = acc21 + acc22;
// gatv2
        #if GATV2 == 1
        if (acc1 > 0)
            WH1[i] = acc1;
        else
            WH1[i] = acc1 * ITYPE(0.2); // leaky relu
        if (acc2 > 0)
            WH2[i] = acc2;
        else
            WH2[i] = acc2 * ITYPE(0.2); // leaky relu
// standard gat
        #else
        WH1[i] = acc1;
        WH2[i] = acc2;
        #endif
    }
}

// ----------------------------------------------------------------------------
// Same as mxv for one thread; Wh2 is copied to 4 arrays (one per thread).
// ----------------------------------------------------------------------------
/**
 * @brief  Node projections for one row segment of the 4-thread build.
 *
 * @param M          Number of nodes in this segment.
 * @param P_w        Number of output features of the layer (not used).
 * @param C_mxv      Transformed features of this segment, indexed [node][feature].
 * @param ate_m_int  Attention vector a, already copied to registers by mxv4.
 * @param WH1        [out] Source-node term Wh1 for this segment.
 * @param WH21..WH24 [out] Four identical copies of the neighbour term Wh2,
 *                   one per thread, so that each thread has a private,
 *                   independently accessible memory for its random column reads.
 */
void mxv1(int M, int P_w, QTYPE C_mxv[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK], BTYPE ate_m_int[B_WIDTH_BLOCK * 2],
          TTYPE *WH1, TTYPE *WH21, TTYPE *WH22, TTYPE *WH23, TTYPE *WH24)
{
    ITYPE acc1 = 0;
    ITYPE acc2 = 0;

    LOOP_MXV1: for (int i = 0; i < M; i++)
    {
        ITYPE acc11 = 0;
        ITYPE acc21 = 0;
        ITYPE acc12 = 0;
        ITYPE acc22 = 0;
        LOOP_MXV5: for (int j = 0; j < B_WIDTH_BLOCK; j += 2)
        {
            #pragma HLS PIPELINE
            acc11 += C_mxv[i][j] * ate_m_int[j];
            acc21 += C_mxv[i][j] * ate_m_int[j + B_WIDTH_BLOCK];
            acc12 += C_mxv[i][j + 1] * ate_m_int[j + 1];
            acc22 += C_mxv[i][j + 1] * ate_m_int[j + 1 + B_WIDTH_BLOCK];
        }
        acc1 = acc11 + acc12;
        acc2 = acc21 + acc22;

// gatv2
        #if GATV2 == 1
        if (acc1 > 0)
            WH1[i] = acc1;
        else
            WH1[i] = acc1 * ITYPE(0.2); // leaky relu
        if (acc2 > 0)
        {
            WH21[i] = acc2;
            WH22[i] = acc2;
            WH23[i] = acc2;
            WH24[i] = acc2;
        }
        else
        {
            WH21[i] = acc2 * ITYPE(0.2); // leaky relu
            WH22[i] = acc2 * ITYPE(0.2); // leaky relu
            WH23[i] = acc2 * ITYPE(0.2); // leaky relu
            WH24[i] = acc2 * ITYPE(0.2); // leaky relu
        }
// standard gat
        #else
        WH1[i] = acc1;
        WH21[i] = acc2;
        WH22[i] = acc2;
        WH23[i] = acc2;
        WH24[i] = acc2;
        #endif
    }
}

// ----------------------------------------------------------------------------
// Runs mxv1 for the 4 thread buffers.
// ----------------------------------------------------------------------------
/**
 * @brief  Node projections for all four row segments of the 4-thread build.
 *
 * Naming of the outputs: WH1k is the Wh1 term of segment k; WH2kt is the copy
 * of the Wh2 term of segment k intended for thread t.
 *
 * @param M1..M4         Number of nodes in each segment.
 * @param P_w            Number of output features of the layer (not used).
 * @param C_mxv1..C_mxv4 Transformed features of each segment.
 * @param A              Attention vector a, length 2 * B_WIDTH_BLOCK.
 */
void mxv4(int M1, int M2, int M3, int M4, int P_w, QTYPE C_mxv1[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK],
          QTYPE C_mxv2[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK], QTYPE C_mxv3[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK],
          QTYPE C_mxv4[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK], BTYPE *A, TTYPE *WH11, TTYPE *WH211, TTYPE *WH212,
          TTYPE *WH213, TTYPE *WH214, TTYPE *WH12, TTYPE *WH221, TTYPE *WH222, TTYPE *WH223, TTYPE *WH224, TTYPE *WH13,
          TTYPE *WH231, TTYPE *WH232, TTYPE *WH233, TTYPE *WH234, TTYPE *WH14, TTYPE *WH241, TTYPE *WH242, TTYPE *WH243,
          TTYPE *WH244)
{
    BTYPE ate_m_int[B_WIDTH_BLOCK * 2];
    #pragma HLS array_partition variable=ate_m_int type=complete

    // Copy the attention vector a into registers once, shared by all segments
    PRELOAD: for (int i = 0; i < B_WIDTH_BLOCK * 2; i++)
    {
        #pragma HLS PIPELINE
        ate_m_int[i] = A[i];
    }

    mxv1(M1, P_w, C_mxv1, ate_m_int, WH11, WH211, WH212, WH213, WH214);
    // note: the next two calls are joined with a comma (,) instead of a semicolon; it works the same
    mxv1(M2, P_w, C_mxv2, ate_m_int, WH12, WH221, WH222, WH223, WH224),
        mxv1(M3, P_w, C_mxv3, ate_m_int, WH13, WH231, WH232, WH233, WH234);
    mxv1(M4, P_w, C_mxv4, ate_m_int, WH14, WH241, WH242, WH243, WH244);
}

// ----------------------------------------------------------------------------
// Attention scores for every edge of ADJ (single thread):
//   e(i,j) = LeakyReLU(Wh1[i] + Wh2[j])   (plain sum for GATv2)
// Also finds the max e of every row (max_fifo), and passes the adjacency
// values/columns/rnnz on to compute_attention2. e is also sent to EO_fifo (DDR).
// ----------------------------------------------------------------------------
/**
 * @brief  Compute the attention score of every edge and the maximum score of every row.
 *
 * @param model               Per-layer instruction bits (bit 5 = gat_mode,
 *                            bit 6 = linear_mode, bit 7 = sage_mode).
 * @param N_adj               Number of adjacency rows (nodes) to process.
 * @param P_w                 Per-layer number of output features.
 * @param A_buffer11          Transformed features Wh = FEA x W from loop_fea.
 * @param A_fifo_adj          Adjacency values, in row order.
 * @param col_indices_fifo_adj Column index of each adjacency value.
 * @param rnnz_fifo_adj       Number of non-zeros in each adjacency row.
 * @param E_col_indices_fifo  [out] Column indices, forwarded to compute_attention2.
 * @param E_rnnz_fifo         [out] Row lengths, forwarded to compute_attention2.
 * @param A_fifo              [out] Adjacency values, forwarded to compute_attention2.
 * @param E_fifo              [out] Edge scores e(i,j), to compute_attention2.
 * @param max_fifo            [out] Maximum edge score of each row.
 * @param ate_m               Attention vector a.
 * @param EO_fifo             [out] Edge scores e(i,j), written to DDR (E1).
 * @param EO_rnnz_fifo        Row lengths for the E1 writer (not written here).
 * @param B_index             Index of the layer being processed.
 *
 * @note For layers that do not use the GNN path (pure linear layers) nothing is
 *       read or written. For non-GAT GNN layers the adjacency is forwarded
 *       unchanged and no scores are produced.
 */
void prepare_attentional_mechanism_input2(ap_uint<1> model[5][8], int N_adj, ap_uint<8> P_w[5],
                                          #if (PIPO_BLOCKS >= 2)
                                          hls::stream_of_blocks<buf> &A_buffer11,
                                          #else
                                          buf A_buffer11,
                                          #endif
                                          hls::stream<ATYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                                          hls::stream<int> &rnnz_fifo_adj, hls::stream<int> &E_col_indices_fifo,
                                          hls::stream<int> &E_rnnz_fifo, hls::stream<ATYPE> &A_fifo,
                                          hls::stream<TTYPE> &E_fifo, hls::stream<TTYPE> &max_fifo,
                                          BTYPE ate_m[2 * C_WIDTH], hls::stream<TTYPE> &EO_fifo,
                                          hls::stream<int> &EO_rnnz_fifo, int B_index)
{
    // Wh.shape (N, out_feature)
    // self.a.shape (2 * out_feature, 1)
    // Wh1&2.shape (N, 1)
    // e.shape (N, N)

    // Wh1 / Wh2: one value per node
    TTYPE WH1[A_HEIGHT] = {0};
    TTYPE WH2[A_HEIGHT] = {0};
    TTYPE relu_out, relu_in; // edge score after and before the activation
    TTYPE max_val, A_val;    // running row maximum and current adjacency value
    int rnnz, col;           // current row length and column index

    // Decode the layer instruction
    ap_uint<8> P_w_attention = P_w[B_index];
    bool gat_mode = model[B_index][5];
    bool linear_mode = model[B_index][6];

    bool sage_mode = model[B_index][7];

    bool gcn_path = !(sage_mode ^ linear_mode);

    std::cout << "gat mode is " << gat_mode << std::endl;

    // Compute the node projections Wh1 and Wh2 (GAT layers only)
    #if (PIPO_BLOCKS >= 2)

    // The read lock is always acquired so that the ping-pong buffer is released
    // for every layer, including layers that do not use attention
    hls::read_lock<buf> C_mxv(A_buffer11);

    if (gat_mode == 1 & gcn_path == 1)
        mxv(N_adj, P_w_attention, C_mxv, ate_m, WH1, WH2);

    #else

    if (gat_mode == 1 & gcn_path == 1)
        mxv(N_adj, P_w_attention, A_buffer11, ate_m, WH1, WH2);
    #endif

    // broadcast add

    if (gcn_path == 1)
    {
        std::cout << "generating attention candidates " << N_adj << std::endl;
        // for every row i and every edge (i, col): score = Wh1[i] + Wh2[col]
        LOOP_WH1: for (int i = 0; i < N_adj; i++)
        {
            rnnz = rnnz_fifo_adj.read();
            E_rnnz_fifo << rnnz;

            max_val = 0.0; // row maximum starts at 0 (as in the 4-thread version)

            int rnnz_loop = rnnz;

            LOOP_WH2: for (int j = 0; j < rnnz_loop; j++)
            {
                #pragma HLS PIPELINE
                // Forward the edge to compute_attention2 in all cases
                col = col_indices_fifo_adj.read();
                E_col_indices_fifo << col;
                A_val = A_fifo_adj.read();
                A_fifo << A_val;

                // Score the edge (GAT layers only)
                if (gat_mode == 1)
                {
                    relu_in = WH1[i] + WH2[col];
                    #if GATV2 == 1
                    // gatv2
                    relu_out = relu_in;
                    #else
                    // standard gat
                    if (relu_in >= 0)
                        relu_out = relu_in;
                    else
                        relu_out = relu_in * ITYPE(0.2); // leaky relu
                    #endif
                    if (relu_out > max_val)
                        max_val = relu_out;
                    E_fifo << relu_out;
                    EO_fifo << relu_out; // output to extenal memory
                }

            } // j
            if (gat_mode == 1)
                max_fifo << max_val;
        } // i
    } // linear mode

    // return self.leakyrelu(e)
}

// ----------------------------------------------------------------------------
// 4-thread version of the edge score loop of prepare_attentional_mechanism_input2.
// ----------------------------------------------------------------------------
/**
 * @brief  Edge scores and row maxima for one thread of the 4-thread build.
 *
 * @param gat_mode    1 = compute attention scores, 0 = forward the adjacency only.
 * @param N_adj       Number of rows handled by this thread.
 * @param N_block     Number of nodes per segment, used to locate column col
 *                    in the segmented Wh2 arrays.
 * @param WH1         Source-node term Wh1 of this thread's rows.
 * @param WH21..WH24  Neighbour term Wh2 of segments 1..4 (copies owned by this thread).
 *
 * The remaining stream arguments have the same meaning as in
 * prepare_attentional_mechanism_input2.
 */
void generate_attention_candidates(bool gat_mode, int N_adj, int N_block, hls::stream<ATYPE> &A_fifo_adj,
                                   hls::stream<int> &col_indices_fifo_adj, hls::stream<int> rnnz_fifo_adj[SPMM_BLOCK],
                                   hls::stream<int> &E_col_indices_fifo, hls::stream<int> E_rnnz_fifo[SPMM_BLOCK],
                                   hls::stream<ATYPE> &A_fifo, hls::stream<TTYPE> &E_fifo, hls::stream<TTYPE> &max_fifo,
                                   hls::stream<TTYPE> &EO_fifo, hls::stream<int> &EO_rnnz_fifo, TTYPE *WH1, TTYPE *WH21,
                                   TTYPE *WH22, TTYPE *WH23, TTYPE *WH24)
{
    TTYPE WH2_col; // Wh2 value of the neighbour node of the current edge

    LOOP_WH11: for (int i = 0; i < N_adj; i++)
    {
        int rnnz = rnnz_fifo_adj[0].read();
        E_rnnz_fifo[0] << rnnz;

        TTYPE max_val = 0.0;

        int rnnz_loop = rnnz;
        TTYPE relu_out, relu_in;

        LOOP_WH21: for (int j = 0; j < rnnz_loop; j++)
        {
            #pragma HLS PIPELINE
            int col = col_indices_fifo_adj.read();
            E_col_indices_fifo << col;
            TTYPE A_val = A_fifo_adj.read();
            A_fifo << A_val;

            // adjust index col to right segment

            if (col < N_block)
                WH2_col = WH21[col];
            else if (col < N_block * 2)
                WH2_col = WH22[col - N_block];
            else if (col < N_block * 3)
                WH2_col = WH23[col - 2 * N_block];
            else
                WH2_col = WH24[col - 3 * N_block];

            if (gat_mode == 1)
            {
                relu_in = WH1[i] + WH2_col;
                #if GATV2 == 1
                // gatv2
                relu_out = relu_in;
                #else
                // standard gat
                if (relu_in >= 0)
                    relu_out = relu_in;
                else
                    relu_out = relu_in * ITYPE(0.2); // leaky relu
                #endif
                if (relu_out > max_val)
                    max_val = relu_out;
                E_fifo << relu_out;
                EO_fifo << relu_out; // output to extenal memory
            }

        } // j
        if (gat_mode == 1)
            max_fifo << max_val;
    } // i
}

// ----------------------------------------------------------------------------
// 4-thread version of prepare_attentional_mechanism_input2.
// ----------------------------------------------------------------------------
/**
 * @brief  Edge scores and row maxima for all four threads of the 4-thread build.
 *
 * The adjacency rows are split into four segments. Each segment has its own
 * input FIFOs (suffix 1..4), A_buffer (Wh of that segment) and output FIFOs.
 * All four Wh2 segments are needed by every thread, because an edge may
 * point to any node of the graph.
 *
 * @param gat_mode  1 = compute attention scores, 0 = forward the adjacency only.
 * @param N_adj1..4 Number of rows in each segment.
 * @param P_w       Number of output features of the layer.
 * @param ate_m     Attention vector a.
 */
void prepare_attentional_mechanism_inputx4(
    bool gat_mode, int N_adj1, int N_adj2, int N_adj3, int N_adj4, int P_w, hls::stream_of_blocks<buf> &A_buffer11,
    hls::stream_of_blocks<buf> &A_buffer21, hls::stream_of_blocks<buf> &A_buffer31,
    hls::stream_of_blocks<buf> &A_buffer41, hls::stream<ATYPE> &A_fifo_adj1, hls::stream<ATYPE> &A_fifo_adj2,
    hls::stream<ATYPE> &A_fifo_adj3, hls::stream<ATYPE> &A_fifo_adj4, hls::stream<int> &col_indices_fifo_adj1,
    hls::stream<int> &col_indices_fifo_adj2, hls::stream<int> &col_indices_fifo_adj3,
    hls::stream<int> &col_indices_fifo_adj4, hls::stream<int> rnnz_fifo_adj1[SPMM_BLOCK],
    hls::stream<int> rnnz_fifo_adj2[SPMM_BLOCK], hls::stream<int> rnnz_fifo_adj3[SPMM_BLOCK],
    hls::stream<int> rnnz_fifo_adj4[SPMM_BLOCK], hls::stream<int> &E_col_indices_fifo1,
    hls::stream<int> &E_col_indices_fifo2, hls::stream<int> &E_col_indices_fifo3, hls::stream<int> &E_col_indices_fifo4,
    hls::stream<int> E_rnnz_fifo1[SPMM_BLOCK], hls::stream<int> E_rnnz_fifo2[SPMM_BLOCK],
    hls::stream<int> E_rnnz_fifo3[SPMM_BLOCK], hls::stream<int> E_rnnz_fifo4[SPMM_BLOCK], hls::stream<ATYPE> &A_fifo1,
    hls::stream<ATYPE> &A_fifo2, hls::stream<ATYPE> &A_fifo3, hls::stream<ATYPE> &A_fifo4, hls::stream<TTYPE> &E_fifo1,
    hls::stream<TTYPE> &E_fifo2, hls::stream<TTYPE> &E_fifo3, hls::stream<TTYPE> &E_fifo4,
    hls::stream<TTYPE> &max_fifo1, hls::stream<TTYPE> &max_fifo2, hls::stream<TTYPE> &max_fifo3,
    hls::stream<TTYPE> &max_fifo4, BTYPE ate_m[2 * C_WIDTH], hls::stream<TTYPE> &EO_fifo1, hls::stream<TTYPE> &EO_fifo2,
    hls::stream<TTYPE> &EO_fifo3, hls::stream<TTYPE> &EO_fifo4, hls::stream<int> &EO_rnnz_fifo1,
    hls::stream<int> &EO_rnnz_fifo2, hls::stream<int> &EO_rnnz_fifo3, hls::stream<int> &EO_rnnz_fifo4)
{
    // Wh.shape (N, out_feature)
    // self.a.shape (2 * out_feature, 1)
    // Wh1&2.shape (N, 1)
    // e.shape (N, N)

    // Projection buffers (see mxv4 for the naming convention)
    TTYPE WH11[A_HEIGHT / FEA_THREADS];
    TTYPE WH211[A_HEIGHT / FEA_THREADS];
    TTYPE WH221[A_HEIGHT / FEA_THREADS];
    TTYPE WH231[A_HEIGHT / FEA_THREADS];
    TTYPE WH241[A_HEIGHT / FEA_THREADS];
    TTYPE WH12[A_HEIGHT / FEA_THREADS];
    TTYPE WH212[A_HEIGHT / FEA_THREADS];
    TTYPE WH222[A_HEIGHT / FEA_THREADS];
    TTYPE WH232[A_HEIGHT / FEA_THREADS];
    TTYPE WH242[A_HEIGHT / FEA_THREADS];
    TTYPE WH13[A_HEIGHT / FEA_THREADS];
    TTYPE WH213[A_HEIGHT / FEA_THREADS];
    TTYPE WH223[A_HEIGHT / FEA_THREADS];
    TTYPE WH233[A_HEIGHT / FEA_THREADS];
    TTYPE WH243[A_HEIGHT / FEA_THREADS];
    TTYPE WH14[A_HEIGHT / FEA_THREADS];
    TTYPE WH214[A_HEIGHT / FEA_THREADS];
    TTYPE WH224[A_HEIGHT / FEA_THREADS];
    TTYPE WH234[A_HEIGHT / FEA_THREADS];
    TTYPE WH244[A_HEIGHT / FEA_THREADS];

    // Wait for loop_fea to provide Wh for all four segments
    hls::read_lock<buf> C_mxv1(A_buffer11);
    hls::read_lock<buf> C_mxv2(A_buffer21);
    hls::read_lock<buf> C_mxv3(A_buffer31);
    hls::read_lock<buf> C_mxv4(A_buffer41);

    if (gat_mode == 1)
        mxv4(N_adj1, N_adj2, N_adj3, N_adj4, P_w, C_mxv1, C_mxv2, C_mxv3, C_mxv4, ate_m, WH11, WH211, WH212, WH213,
             WH214, WH12, WH221, WH222, WH223, WH224, WH13, WH231, WH232, WH233, WH234, WH14, WH241, WH242, WH243,
             WH244);

    // broadcast add

    std::cout << "generating attention candidates " << N_adj1 << std::endl;

    // One edge-scoring process per thread; N_adj1 is used as the segment size
    generate_attention_candidates(gat_mode, N_adj1, N_adj1, A_fifo_adj1, col_indices_fifo_adj1, rnnz_fifo_adj1,
                                  E_col_indices_fifo1, E_rnnz_fifo1, A_fifo1, E_fifo1, max_fifo1, EO_fifo1,
                                  EO_rnnz_fifo1, WH11, WH211, WH231, WH231, WH241);
    generate_attention_candidates(gat_mode, N_adj2, N_adj1, A_fifo_adj2, col_indices_fifo_adj2, rnnz_fifo_adj2,
                                  E_col_indices_fifo2, E_rnnz_fifo2, A_fifo2, E_fifo2, max_fifo2, EO_fifo2,
                                  EO_rnnz_fifo2, WH12, WH212, WH232, WH232, WH242);
    generate_attention_candidates(gat_mode, N_adj3, N_adj1, A_fifo_adj3, col_indices_fifo_adj3, rnnz_fifo_adj3,
                                  E_col_indices_fifo3, E_rnnz_fifo3, A_fifo3, E_fifo3, max_fifo3, EO_fifo3,
                                  EO_rnnz_fifo3, WH13, WH213, WH233, WH233, WH243);
    generate_attention_candidates(gat_mode, N_adj4, N_adj1, A_fifo_adj4, col_indices_fifo_adj4, rnnz_fifo_adj4,
                                  E_col_indices_fifo4, E_rnnz_fifo4, A_fifo4, E_fifo4, max_fifo4, EO_fifo4,
                                  EO_rnnz_fifo4, WH14, WH214, WH234, WH234, WH244);

    // return self.leakyrelu(e)
}

// ----------------------------------------------------------------------------
// Part of the disabled func_loops version of compute_attention2.
// ----------------------------------------------------------------------------
/**
 * @brief  Stage 1 of the func_loops softmax: read row lengths and row maxima.
 *
 * Reads the information of up to ATEN_BLOCK rows starting at row i. Slots beyond
 * the last row (i + z >= N_adj) are padded with the previous values so that
 * downstream stages always receive ATEN_BLOCK entries.
 */
void func_rnnz(int i, int N_adj, hls::stream<ATYPE> &max_fifo, hls::stream<int> rnnz_fifo[SPMM_BLOCK],
               hls::stream<int> rnnz_f[ATEN_BLOCK], hls::stream<ATYPE> val_f[ATEN_BLOCK])
{
    int rnnz_old = 0;
    int rnnz_val = 0;
    ATYPE max_val;

    LOOP_RNNZ: for (int z = 0; z < ATEN_BLOCK; z++)
    {
        #pragma  HLS PIPELINE II=1

        if ((i + z) < N_adj)
        {
            rnnz_val = rnnz_fifo[0].read();
            rnnz_f[z] << rnnz_val;
            max_val = max_fifo.read();
            val_f[z] << max_val;

            std::cout << "rnnz val 1 " << rnnz_val << std::endl;
        }
        else
        {
            std::cout << "rnnz val 2 " << rnnz_val << std::endl;
            rnnz_f[z] << rnnz_val;
            val_f[z] << max_val;
        }
    }
}

// ----------------------------------------------------------------------------
// Part of the disabled func_loops version of compute_attention2.
// ----------------------------------------------------------------------------
/**
 * @brief  Stage 2 of the func_loops softmax: exponentials and per-row sums.
 *
 * Computes support = exp(e - max) for every edge of the block, accumulates
 * the sum of each row and streams the support values to func_div.
 * Row boundaries are held as cumulative non-zero counts (val_rnnz).
 */
void func_exp(hls::stream<int> rnnz_f[ATEN_BLOCK], hls::stream<ATYPE> val_f[ATEN_BLOCK], hls::stream<FTYPE> &E_fifo,
              hls::stream<ATYPE> sum_f[ATEN_BLOCK], hls::stream<ATYPE> val_f2[ATEN_BLOCK],
              hls::stream<int> rnnz_f2[ATEN_BLOCK], hls::stream<ATYPE> &support_f)
{
    std::cout << "loop 2 " << std::endl;
    int val_rnnz[ATEN_BLOCK + 1];
    ATYPE val_max[ATEN_BLOCK];
    ATYPE support;
    ATYPE attention_candidate;
    ATYPE sum[ATEN_BLOCK];

    val_rnnz[0] = 0;
    LOOP_1: for (int z = 0; z < ATEN_BLOCK; z++)
    {
        #pragma HLS UNROLL
        val_rnnz[z + 1] = rnnz_f[z].read();
        val_max[z] = val_f[z].read();
        sum[z] = 0;
    }

    LOOP_SOFTMAX2: for (int j = 0; j < val_rnnz[ATEN_BLOCK]; j++)
    {
        int row_index1;
        #pragma HLS PIPELINE II=1
        attention_candidate = E_fifo.read();
        for (int k = 0; k < ATEN_BLOCK; k++)
            if ((j >= val_rnnz[k]) && (j < val_rnnz[k + 1]))
                row_index1 = k;
        #ifdef FIXEDPOINT
        support = hls::exp(attention_candidate - val_max[row_index1]);
        #else
        support = hls::half_exp(attention_candidate - val_max[row_index1]);
        #endif
        sum[row_index1] += support;
        support_f << support;
    }

    LOOP_2: for (int z = 0; z < ATEN_BLOCK; z++)
    {
        #pragma HLS UNROLL
        sum_f[z] << sum[z];
        val_f2[z] << val_max[z];
        rnnz_f2[z] << val_rnnz[z + 1];
    }
}

// ----------------------------------------------------------------------------
// Part of the disabled func_loops version of compute_attention2.
// ----------------------------------------------------------------------------
/**
 * @brief  Stage 3 of the func_loops softmax: add the contribution of the non-edges.
 *
 * Each row has N_adj - rnnz non-edges, all with the score fixed_val (-9e3);
 * their total contribution (N_adj - rnnz) * exp(fixed_val - max) is added to
 * the row sum, reproducing the masked softmax of pyGAT.
 */
void func_fixed(int N_adj, hls::stream<ATYPE> sum_f[ATEN_BLOCK], hls::stream<ATYPE> val_f2[ATEN_BLOCK],
                hls::stream<int> rnnz_f2[ATEN_BLOCK], hls::stream<ATYPE> sum_f2[ATEN_BLOCK],
                hls::stream<int> rnnz_f3[ATEN_BLOCK])
{
    std::cout << "loop 3 " << std::endl;
    int val_rnnz2[ATEN_BLOCK + 1];
    ATYPE val_max2[ATEN_BLOCK];
    ATYPE val_sum[ATEN_BLOCK];
    ATYPE fixed_val = ATYPE(-9e3);
    ATYPE fixed_support;

    val_rnnz2[0] = 0;
    LOOP_3: for (int z = 0; z < ATEN_BLOCK; z++)
    {
        #pragma HLS UNROLL
        val_rnnz2[z + 1] = rnnz_f2[z].read();
        val_max2[z] = val_f2[z].read();
        val_sum[z] = sum_f[z].read();
    }

    LOOP_FIXED: for (int z = 0; z < ATEN_BLOCK; z++)
    {
        #pragma HLS PIPELINE II=1
        ATYPE sum_local;
        #ifdef FIXEDPOINT
        fixed_support = hls::exp(fixed_val - val_max2[z]);
        #else
        fixed_support = hls::half_exp(fixed_val - val_max2[z]);
        #endif
        fixed_support = (N_adj - val_rnnz2[z + 1] + val_rnnz2[z]) * fixed_support;
        sum_local = val_sum[z] + fixed_support;
        sum_f2[z] << sum_local;
    }
    LOOP_4: for (int z = 0; z < ATEN_BLOCK; z++)
    {
        #pragma HLS UNROLL
        rnnz_f3[z] << val_rnnz2[z + 1];
    }
}

// ----------------------------------------------------------------------------
// Part of the disabled func_loops version of compute_attention2.
// ----------------------------------------------------------------------------
/**
 * @brief  Stage 4 of the func_loops softmax: normalise and output.
 *
 * Divides every support value by the sum of its row and forwards the
 * attention coefficient, its column index and the per-row non-zero count
 * to loop_adj.
 */
void func_div(hls::stream<int> rnnz_att_fifo[SPMM_BLOCK], hls::stream<ATYPE> &A_fifo, hls::stream<ATYPE> &support_f,
              hls::stream<int> &col_indices_fifo, hls::stream<ATYPE> sum_f2[ATEN_BLOCK],
              hls::stream<int> rnnz_f3[ATEN_BLOCK], hls::stream<ATYPE> &val_att_fifo, hls::stream<int> &col_att_fifo)
{
    int col;
    ATYPE val;
    int rnnz_old = 0;
    int rnnz_val = 0;

    std::cout << "loop 4 " << std::endl;
    int val_rnnz3[ATEN_BLOCK + 1];
    ATYPE val_sum2[ATEN_BLOCK];

    val_rnnz3[0] = 0;
    LOOP_5: for (int z = 0; z < ATEN_BLOCK; z++)
    {
        #pragma HLS UNROLL
        rnnz_val = rnnz_f3[z].read();
        val_rnnz3[z + 1] = rnnz_val;
        val_sum2[z] = sum_f2[z].read();
        rnnz_att_fifo[0] << rnnz_val - rnnz_old;
        rnnz_old = rnnz_val;
    }

    LOOP_SOFTMAX4: for (int j = 0; j < val_rnnz3[ATEN_BLOCK]; j++)
    {
        int row_index2;
        #pragma HLS PIPELINE II=1
        for (int k = 0; k < ATEN_BLOCK; k++)
            if ((j >= val_rnnz3[k]) && (j < val_rnnz3[k + 1]))
                row_index2 = k;

        val = A_fifo.read();
        col = col_indices_fifo.read();
        col_att_fifo << col;

        ATYPE out_val = support_f.read() / val_sum2[row_index2];

        val_att_fifo << out_val;
    }
}

#ifdef func_loops

// ----------------------------------------------------------------------------
// Disabled version (func_loops is never defined). Note: this code is missing the
// opening '{' of the function, so it would not compile if func_loops were enabled.
// ----------------------------------------------------------------------------
void compute_attention2(bool gat_mode, int N_adj, hls::stream<ATYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                        hls::stream<int> rnnz_fifo[SPMM_BLOCK], hls::stream<ATYPE> &E_fifo,
                        hls::stream<ATYPE> &max_fifo, hls::stream<ATYPE> &val_att_fifo, hls::stream<int> &col_att_fifo,
                        hls::stream<int> rnnz_att_fifo[SPMM_BLOCK])

    hls::stream<int> rnnz_f[ATEN_BLOCK];
#pragma HLS STREAM variable= rnnz_f depth=FIFO_DEPTH dim=1

hls::stream<int> rnnz_f2[ATEN_BLOCK];
#pragma HLS STREAM variable= rnnz_f2 depth=FIFO_DEPTH dim=1

hls::stream<int> rnnz_f3[ATEN_BLOCK];
#pragma HLS STREAM variable= rnnz_f3 depth=FIFO_DEPTH dim=1

hls::stream<ATYPE> val_f[ATEN_BLOCK];
#pragma HLS STREAM variable= val_f depth=FIFO_DEPTH dim=1

hls::stream<ATYPE> val_f2[ATEN_BLOCK];
#pragma HLS STREAM variable= val_f2 depth=FIFO_DEPTH dim=1

hls::stream<ATYPE> sum_f[ATEN_BLOCK];
#pragma HLS STREAM variable= sum_f depth=FIFO_DEPTH dim=1

hls::stream<ATYPE> sum_f2[ATEN_BLOCK];
#pragma HLS STREAM variable= sum_f2 depth=FIFO_DEPTH dim=1

hls::stream<ATYPE> support_f;
#pragma HLS STREAM variable= support_f depth=FIFO_DEPTH_ATTN2 dim=1

if (gat_mode == 1)
{
    ATEN_LOOP: for (int i = 0; i < N_adj; i += ATEN_BLOCK)
    {
        #pragma HLS DATAFLOW
        func_rnnz(i, N_adj, max_fifo, rnnz_fifo, rnnz_f, val_f);

        func_exp(rnnz_f, val_f, E_fifo, sum_f, val_f2, rnnz_f2, support_f);

        func_fixed(N_adj, sum_f, val_f2, rnnz_f2, sum_f2, rnnz_f3);

        func_div(rnnz_att_fifo, A_fifo, support_f, col_indices_fifo, sum_f2, rnnz_f3, val_att_fifo, col_att_fifo);
    }
}
else
{
    int col;
    ATYPE val;

    LOOP_GCN: for (int i = 0; i < N_adj; i += ATEN_BLOCK)
    {
        #pragma HLS DATAFLOW
        int rnnz_old = 0;
        int rnnz_val;
        LOOP_RNNZ2: for (int z = 0; z < ATEN_BLOCK; z++)
        {
            #pragma HLS PIPELINE II=1
            if ((i + z) < N_adj)
            {
                rnnz_val = rnnz_fifo[0].read();
                ATYPE max_val = max_fifo.read();
                rnnz_att_fifo[0] << rnnz_val - rnnz_old;
                rnnz_old = rnnz_val;
            }
        }
        LOOP_SOFTMAX5: for (int j = 0; j < rnnz_old; j++)
        {
            #pragma HLS PIPELINE II=1
            val = A_fifo.read();
            col = col_indices_fifo.read();
            col_att_fifo << col;
            val_att_fifo << val;
        }
    }
}
}

#endif

#ifndef func_loops

// good 218K cycles with ATEN BLOCK 1

// ----------------------------------------------------------------------------
// Softmax of the attention scores, row by row (ATEN_BLOCK rows at a time).
// gat_mode = 1:
//   sum   = sum over edges of exp(e - max) + (N - rnnz) * exp(fixed_val - max)
//   att   = exp(e - max) / sum        -> val_att_fifo (to loop_adj) and SO_fifo (DDR)
// gat_mode = 0: adjacency values pass through unchanged.
// ----------------------------------------------------------------------------
/**
 * @brief  Row-wise masked softmax of the edge scores (active implementation).
 *
 * @param model            Per-layer instruction bits (bit 5 = gat_mode,
 *                         bit 6 = linear_mode, bit 7 = sage_mode).
 * @param N_adj            Number of adjacency rows; also the number of
 *                         columns used for the non-edge correction.
 * @param A_fifo           Adjacency values from prepare_attentional_mechanism_input2.
 * @param col_indices_fifo Column index of each edge.
 * @param rnnz_fifo        Row length information of each row.
 * @param E_fifo           Edge scores e(i,j).
 * @param max_fifo         Maximum edge score of each row.
 * @param val_att_fifo     [out] Attention coefficients (or adjacency values) to loop_adj.
 * @param col_att_fifo     [out] Column indices to loop_adj.
 * @param rnnz_att_fifo    [out] Non-zeros per row to loop_adj.
 * @param SO_fifo          [out] Attention coefficients, written to DDR (S1).
 * @param SO_rnnz_fifo     Row lengths for the S1 writer (not written here).
 * @param B_index          Index of the layer being processed.
 *
 * The GAT path is organised as four steps separated by internal FIFOs so that
 * each step can be pipelined at II=1 inside a DATAFLOW region:
 *   1. read row information, 2. exponentials and row sums,
 *   3. non-edge correction, 4. normalisation and output.
 *
 * @note The row-selection logic and the val_rnnz / val_rnnz3 arrays are sized
 *       for at most 4 rows per block (ATEN_BLOCK <= 4).
 */
void compute_attention2(ap_uint<1> model[5][8], int N_adj, hls::stream<ATYPE> &A_fifo,
                        hls::stream<int> &col_indices_fifo, hls::stream<int> &rnnz_fifo, hls::stream<TTYPE> &E_fifo,
                        hls::stream<TTYPE> &max_fifo, hls::stream<TTYPE> &val_att_fifo, hls::stream<int> &col_att_fifo,
                        hls::stream<int> &rnnz_att_fifo, hls::stream<TTYPE> &SO_fifo, hls::stream<int> &SO_rnnz_fifo,
                        int B_index)
{
    int col;
    TTYPE val, attention_candidate;
    TTYPE fixed_val = TTYPE(-9e3); // score assigned to non-edges (pyGAT masking value)
    TTYPE sum[ATEN_BLOCK];         // per-row softmax denominators
    TTYPE support;                 // exp(e - max) of the current edge
    TTYPE fixed_support;           // total contribution of the non-edges of a row
    TTYPE div_val;                 // reserved, currently unused
    TTYPE const_one = TTYPE(1);    // reserved, currently unused

    // ------------------------------------------------------------------------
    // Internal FIFOs between the softmax steps (one entry per row of the block)
    //   support_f        : exp(e - max) of every edge, held until its row sum is known;
    //                      deep (FIFO_DEPTH_ATTN2) and mapped to UltraRAM
    //   rnnz_f, rnnz_f2,
    //   rnnz_f3          : row boundaries passed from step 1 to steps 2, 3 and 4
    //   val_f, val_f2    : row maxima passed from step 1 to steps 2 and 3
    //   sum_f, sum_f2    : row sums before and after the non-edge correction
    // ------------------------------------------------------------------------
    hls::stream<TTYPE> support_f;
    #pragma HLS STREAM variable= support_f depth= FIFO_DEPTH_ATTN2
    #pragma HLS bind_storage variable = support_f type=FIFO impl=URAM

    hls::stream<int> rnnz_f[ATEN_BLOCK];
    #pragma HLS STREAM variable= rnnz_f depth=FIFO_DEPTH

    hls::stream<int> rnnz_f2[ATEN_BLOCK];
    #pragma HLS STREAM variable= rnnz_f2 depth=FIFO_DEPTH

    hls::stream<int> rnnz_f3[ATEN_BLOCK];
    #pragma HLS STREAM variable= rnnz_f3 depth=FIFO_DEPTH

    hls::stream<TTYPE> val_f[ATEN_BLOCK];
    #pragma HLS STREAM variable= val_f depth=FIFO_DEPTH

    hls::stream<TTYPE> val_f2[ATEN_BLOCK];
    #pragma HLS STREAM variable= val_f2 depth=FIFO_DEPTH

    hls::stream<TTYPE> sum_f[ATEN_BLOCK];
    #pragma HLS STREAM variable= sum_f depth=FIFO_DEPTH

    hls::stream<TTYPE> sum_f2[ATEN_BLOCK];
    #pragma HLS STREAM variable= sum_f2 depth=FIFO_DEPTH

    // Decode the layer instruction
    bool gat_mode = model[B_index][5];

    bool linear_mode = model[B_index][6];
    bool sage_mode = model[B_index][7];
    bool gcn_path = !(linear_mode ^ sage_mode);

    // Pure linear layers do not use the adjacency matrix: nothing to process
    if (gcn_path == 1)
    {
        if (gat_mode == 1)
        {
            // ---- GAT layer: softmax per row ----
            ATEN_LOOP: for (int i = 0; i < N_adj; i += ATEN_BLOCK)
            {
                #pragma HLS DATAFLOW
                int rnnz_old = 0;
                ITYPE max_old = 0;
                // step 1: read rnnz and the row max for ATEN_BLOCK rows
                LOOP_RNNZ: for (int z = 0; z < ATEN_BLOCK; z++)
                {
                    #pragma  HLS PIPELINE II=1
                    int rnnz_val;
                    ITYPE max_val;
                    if ((i + z) < N_adj)
                    {
                        rnnz_val = rnnz_fifo.read();
                        rnnz_f[z] << rnnz_val;
                        max_val = max_fifo.read();
                        val_f[z] << max_val;
                        rnnz_att_fifo << rnnz_val - rnnz_old;
                        rnnz_old = rnnz_val;
                        max_old = max_val;
                    }
                    else
                    {
                        // Pad slots past the last row with the previous values (empty rows)
                        rnnz_f[z] << rnnz_old;
                        val_f[z] << max_old;
                    }
                }

                // Copy the row boundaries and maxima of the block into registers
                int val_rnnz[4];
                ATYPE val_max[4];
                LOOP_1: for (int z = 0; z < ATEN_BLOCK; z++)
                {
                    #pragma HLS UNROLL
                    val_rnnz[z] = rnnz_f[z].read();
                    val_max[z] = val_f[z].read();
                    sum[z] = 0;
                }

                // step 2: support = exp(e - max), sum per row
                LOOP_SOFTMAX2: for (int j = 0; j < val_rnnz[ATEN_BLOCK - 1]; j++)
                {
                    int row_index1;
                    #pragma HLS PIPELINE II=1
                    attention_candidate = E_fifo.read();
                    // Identify the row of edge j from the cumulative row boundaries
                    if (j < val_rnnz[0])
                        row_index1 = 0;
                    else if (j < val_rnnz[1])
                        row_index1 = 1;
                    else if (j < val_rnnz[2])
                        row_index1 = 2;
                    else
                        row_index1 = 3;
                    #ifdef FIXEDPOINT
                    support = hls::exp(attention_candidate - val_max[row_index1]);
                    #else
                    support = hls::half_exp(attention_candidate - val_max[row_index1]);
                    #endif
                    sum[row_index1] += support;
                    support_f << support;
                }

                // Hand the per-row results of step 2 over to step 3
                LOOP_2: for (int z = 0; z < ATEN_BLOCK; z++)
                {
                    #pragma HLS UNROLL
                    sum_f[z] << sum[z];
                    val_f2[z] << val_max[z];
                    rnnz_f2[z] << val_rnnz[z];
                }

                // val_rnnz2[0] = 0 so that val_rnnz2[z+1] - val_rnnz2[z] is the length of row z
                int val_rnnz2[ATEN_BLOCK + 1];
                TTYPE val_max2[ATEN_BLOCK];
                TTYPE val_sum[ATEN_BLOCK];

                val_rnnz2[0] = 0;
                LOOP_3: for (int z = 0; z < ATEN_BLOCK; z++)
                {
                    #pragma HLS UNROLL
                    val_rnnz2[z + 1] = rnnz_f2[z].read();
                    val_max2[z] = val_f2[z].read();
                    val_sum[z] = sum_f[z].read();
                }

                // step 3: add the non-edges of the row: (N - rnnz) * exp(fixed_val - max)
                LOOP_FIXED: for (int z = 0; z < ATEN_BLOCK; z++)
                {
                    TTYPE sum_local;
                    #pragma HLS PIPELINE II=1
                    #ifdef FIXEDPOINT
                    fixed_support = hls::exp(fixed_val - val_max2[z]);
                    #else
                    fixed_support = hls::half_exp(fixed_val - val_max2[z]);
                    #endif
                    fixed_support = (N_adj - val_rnnz2[z + 1] + val_rnnz2[z]) * fixed_support;
                    sum_local = val_sum[z] + fixed_support;
                    sum_f2[z] << sum_local;
                }
                LOOP_4: for (int z = 0; z < ATEN_BLOCK; z++)
                {
                    #pragma HLS UNROLL
                    rnnz_f3[z] << val_rnnz2[z + 1];
                }

                // Copy the corrected row sums and row boundaries into registers
                int val_rnnz3[4];
                TTYPE val_sum2[4];
                LOOP_5: for (int z = 0; z < ATEN_BLOCK; z++)
                {
                    #pragma HLS UNROLL
                    val_rnnz3[z] = rnnz_f3[z].read();
                    val_sum2[z] = sum_f2[z].read();
                }

                // step 4: attention = support / sum, sent to loop_adj and to DDR (S)
                LOOP_SOFTMAX4: for (int j = 0; j < val_rnnz3[ATEN_BLOCK - 1]; j++)
                {
                    int row_index2;
                    #pragma HLS PIPELINE II=1
                    if (j < val_rnnz3[0])
                        row_index2 = 0;
                    else if (j < val_rnnz3[1])
                        row_index2 = 1;
                    else if (j < val_rnnz3[2])
                        row_index2 = 2;
                    else
                        row_index2 = 3;
                    // The original adjacency value is consumed but replaced by the attention coefficient
                    val = (ATYPE)(A_fifo.read());
                    col = col_indices_fifo.read();
                    col_att_fifo << col;

                    TTYPE out_val = support_f.read() / val_sum2[row_index2];
                    val_att_fifo << out_val; // NO CASTING KEEP PRECISON FOR ATTENTION
                    SO_fifo << out_val;
                }
            }
        }
        else

        {
            // ---- not a GAT layer: pass the adjacency values through ----
            LOOP_GCN: for (int i = 0; i < N_adj; i += ATEN_BLOCK)
            {
                #pragma HLS DATAFLOW
                int rnnz[ATEN_BLOCK + 1]; // cumulative row boundaries of the block
                rnnz[0] = 0;
                int crows = 0;            // number of valid rows in the block (not used further)
                LOOP_RNNZ2: for (int z = 0; z < ATEN_BLOCK; z++)
                {
                    #pragma HLS PIPELINE II=1
                    rnnz[z + 1] = rnnz_fifo.read();
                    rnnz_att_fifo << rnnz[z + 1] - rnnz[z];
                    if ((z + i) < N_adj)
                        crows++;
                }
                LOOP_SOFTMAX5: for (int j = 0; j < rnnz[ATEN_BLOCK]; j++)
                {
                    #pragma HLS PIPELINE II=1
                    val = A_fifo.read();
                    col = col_indices_fifo.read();
                    col_att_fifo << col;
                    val_att_fifo << (TTYPE)(val); // adjacency value forwarded unchanged
                }
            }
        }

    } // linear mode
}
#endif


// ============================================================================
// Part 4: compute units of the aggregation stage (compute2_1 / _2 / _4, scale)
// (formerly compute.cpp)
// ============================================================================


// Compute units of the aggregate stage.
//
//   compute2_1              : OUT = ADJ x C with optional thresholded ReLU
//                             (values below srelu become 0), default build.
//   compute2_2 / compute2_4 : multi-thread versions of compute2.
//   scale                   : old output scaling helper, not called anywhere at the moment.
//
// The inner multiply-accumulate loops are the dsp_kernel_wrapper_adj_*
// functions (Part 5 of this file). This part handles row sequencing,
// accumulator initialisation and the activation.
//
// Path selection per layer: gcn_path = !(linear_mode XOR sage_mode).
// Pure linear layers (linear=1, sage=0) do not use this stage.


// ----------------------------------------------------------------------------
// Old output scaling (bias, zero point, clamp). Not called anywhere at the moment.
// ----------------------------------------------------------------------------
/**
 * @brief  Legacy output stage: bias addition, requantisation and clamping.
 *
 * Floating-point builds (FLOAT / HALF) add the bias and destination zero point
 * and clamp the result. Fixed-point builds apply a per-row integer multiplier
 * and right shift with rounding (TFLite-style requantisation), clamp to
 * 8 bits and pack four 8-bit results into one 32-bit word.
 * Without ENABLE_SCALING the values are passed through unchanged.
 *
 * @param N, M, P       Matrix dimensions (only N is used).
 * @param B_index       Current column block; B_index_loop is the number of
 *                      blocks and tail is the width of the last one.
 */
void scale(ap_int<32> *quantized_multiplier, ap_int<32> *shift, ap_int<32> *bias, ap_int<8> zero_point_dst,
           ap_int<8> clamp_max, ap_int<8> clamp_min, int N, int M, int P, hls::stream<ITYPE> C_fifo[B_WIDTH_BLOCK],
           int B_index, int B_index_loop, int tail, hls::stream<ITYPE> write_fifo[B_WIDTH_BLOCK])
{
    // Active width of the current column block (the last block may be partial)
    int B_WIDTH_INT;
    if (B_index < (B_index_loop - 1))
        B_WIDTH_INT = B_WIDTH_BLOCK;
    else
        B_WIDTH_INT = tail;

    // ---- floating-point build ----
    #if defined FLOAT || defined HALF
    LOOP_CH1f: for (int i = 0; i < N; i++)
    {
        LOOP_CW1f: for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS PIPELINE II=1
            if (j < B_WIDTH_INT)
            {
                #ifdef ENABLE_SCALING
                int bias_int = bias[i];
                FTYPE bias_val_float = *(FTYPE *)&(bias_int);
                DTYPE C_fifo_int = C_fifo[j].read();
                FTYPE C_fifo_float = *(FTYPE *)&C_fifo_int;
                FTYPE zero_point_dst_float = (FTYPE)zero_point_dst; // simply cast to float
                FTYPE clamp_min_float = (FTYPE)clamp_min; // simply cast to float
                FTYPE clamp_max_float = (FTYPE)clamp_max; // simply cast to float
                FTYPE C_temp_float = C_fifo_float + bias_val_float + zero_point_dst_float;
                if (C_temp_float < clamp_min_float)
                    C_temp_float = clamp_min_float;
                if (C_temp_float > clamp_max_float)
                    C_temp_float = clamp_max_float;
                DTYPE C_out = *(int *)&C_temp_float;
                write_fifo[j] << C_out;
                #else
                DTYPE C_fifo_int = C_fifo[j].read();
                write_fifo[j] << C_fifo_int;
                #endif
            }
        }
    }
    #endif

    // ---- fixed-point build: four rows per iteration, packed into one 32-bit word ----
    #if defined FIXEDPOINT
    LOOP_CH1: for (int i = 0; i < N; i += 4)
    {
        // Per-row requantisation parameters of the four rows
        ap_int<32> bias_val[4];
        ap_int<32> shift_val[4];
        ap_int<32> mult_val[4];
        bias_val[0] = bias[i];
        bias_val[1] = bias[i + 1];
        bias_val[2] = bias[i + 2];
        bias_val[3] = bias[i + 3];
        shift_val[0] = shift[i];
        shift_val[1] = shift[i + 1];
        shift_val[2] = shift[i + 2];
        shift_val[3] = shift[i + 3];
        mult_val[0] = quantized_multiplier[i];
        mult_val[1] = quantized_multiplier[i + 1];
        mult_val[2] = quantized_multiplier[i + 2];
        mult_val[3] = quantized_multiplier[i + 3];
        LOOP_CW1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS PIPELINE II=4
            DTYPE C_out;
            LOOP_CH3: for (int z = 0; z < 4; z++)
            {
                #pragma HLS loop_tripcount min=1 max=1 avg=1
                if (j < B_WIDTH_INT)
                {
                    #ifdef ENABLE_SCALING
                    // out = clamp(((acc + bias) * mult + round) >> (31 - shift) + zero_point)
                    ap_int<64> C_temp1;
                    C_temp1 = C_fifo[j].read() + bias_val[z];
                    ap_int<32> total_shift1 = 31 - shift_val[z];
                    ap_int<64> round1 = (ap_int<64>)1 << (total_shift1 - 1);
                    C_temp1 = C_temp1 * mult_val[z] + round1;
                    C_temp1 = (C_temp1 >> total_shift1) + zero_point_dst;
                    ap_int<8> C_temp5 = C_temp1;
                    if (C_temp1 < clamp_min)
                        C_temp5 = clamp_min;
                    if (C_temp1 > clamp_max)
                        C_temp5 = clamp_max;
                    C_out = ((C_out >> 8) | ((int)C_temp5 << 24)); // shift the new byte into the packed word

                    if (z == 3)
                    {
                        write_fifo[j].write(C_out);
                    }
                    #else
                    C_out = C_fifo[j].read();
                    write_fifo[j].write(C_out);
                    #endif
                }
            }
        }
    }
    #endif
}

// ----------------------------------------------------------------------------
// ADJ x C for 4-thread builds (C split in 4 blocks), with optional ReLU.
// ----------------------------------------------------------------------------
/**
 * @brief  Aggregation OUT = ADJ x C for one thread of the 4-thread build.
 *
 * @param relu             1 = apply the thresholded ReLU.
 * @param relu_t           ReLU threshold: outputs below relu_t are set to zero.
 * @param block_size       Number of C rows held by each B_accel segment.
 * @param zero_point_lhs   Zero point of the adjacency values.
 * @param zero_point_rhs   Zero point of the C values.
 * @param first_row        First adjacency row of this thread (not used).
 * @param row_count        Number of adjacency rows processed by this thread.
 * @param A_fifo, col_indices_fifo, rnnz_fifo  Sparse adjacency stream.
 * @param B_accel1..4      The four segments of the C matrix.
 * @param C_fifo           [out] One output stream per column.
 */
void compute2_4(bool relu, float relu_t, int block_size, ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs,
                int first_row, int row_count, hls::stream<ITYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                hls::stream<int> &rnnz_fifo, QTYPE B_accel1[B_HEIGHT / 2][B_WIDTH_BLOCK],
                QTYPE B_accel2[B_HEIGHT / 2][B_WIDTH_BLOCK], QTYPE B_accel3[B_HEIGHT / 4][B_WIDTH_BLOCK],
                QTYPE B_accel4[B_HEIGHT / 4][B_WIDTH_BLOCK], hls::stream<ITYPE> C_fifo[B_WIDTH_BLOCK])
{
    ITYPE acc[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc complete

    ITYPE acc2[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc2 complete dim=0

    int B_WIDTH_INT;
    ITYPE C_fifo_val;

    B_WIDTH_INT = B_WIDTH_BLOCK;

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

        dsp_kernel_wrapper_adj_4(block_size, rnnz, A_fifo, col_indices_fifo, B_accel1, B_accel2, B_accel3, B_accel4,
                                 zero_point_lhs, zero_point_rhs, acc2);

        // Thresholded ReLU (if enabled) and one output value per column
        LOOP_C_BUF1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS UNROLL
            if (j < B_WIDTH_INT)
            {
                if (relu == 0)
                    C_fifo_val = acc2[j];
                else if (acc2[j] < (ITYPE)relu_t)
                    C_fifo_val = 0.0;
                else
                    C_fifo_val = acc2[j];

                C_fifo[j].write(C_fifo_val);
            }
        }

    } // A_index loop
}

// ----------------------------------------------------------------------------
// ADJ x C for 2-thread builds, SPMM_BLOCK rows at a time.
// ----------------------------------------------------------------------------
/**
 * @brief  Aggregation OUT = ADJ x C for one thread of the 2-thread build.
 *
 * Processes SPMM_BLOCK adjacency rows per iteration to increase parallelism.
 * No activation is applied in this variant.
 *
 * @param block_size     Number of C rows held by each B_accel segment.
 * @param row_count      Number of adjacency rows processed by this thread.
 * @param rnnz_fifo      Row-length streams, one per row of the SPMM block.
 * @param B_accel1, B_accel2  The two segments of the C matrix.
 * @param C_fifo         [out] Output streams, indexed [column][row in block].
 * @param B_index, B_index_loop, tail  Column-block index, number of blocks
 *                       and width of the last block.
 */
void compute2_2(int block_size, ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, int first_row, int row_count,
                hls::stream<ITYPE> &A_fifo, hls::stream<int> &col_indices_fifo, hls::stream<int> rnnz_fifo[SPMM_BLOCK],
                QTYPE B_accel1[B_HEIGHT / 2][B_WIDTH_BLOCK], QTYPE B_accel2[B_HEIGHT / 2][B_WIDTH_BLOCK],
                hls::stream<ITYPE> C_fifo[B_WIDTH_BLOCK][SPMM_BLOCK], int B_index, int B_index_loop, int tail)
{
    ITYPE acc[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc complete

    ITYPE acc2[B_WIDTH_BLOCK][SPMM_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc2 complete dim=0

    int B_WIDTH_INT;

    if (B_index < (B_index_loop - 1))
        B_WIDTH_INT = B_WIDTH_BLOCK;
    else
        B_WIDTH_INT = tail;

    for (int A_index = 0; A_index < row_count; A_index += SPMM_BLOCK)
    {
        // computing

        LOOP_ACC21: for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS UNROLL
            LOOP_ACC22: for (int i = 0; i < SPMM_BLOCK; i++)
            {
                #pragma HLS UNROLL
                acc2[j][i] = 0;
            }
        }

        // Read the row lengths and count the valid rows of this block
        // (the last block may contain fewer than SPMM_BLOCK rows)
        int rnnz[SPMM_BLOCK];
        int crows = 0;
        LOOP_RNNZ: for (int i = 0; i < SPMM_BLOCK; i++)
        {
            #pragma HLS UNROLL
            rnnz[i] = rnnz_fifo[i].read();
            if ((A_index + i) < row_count)
                crows++;
        }

        dsp_kernel_wrapper_adj_2(block_size, rnnz, A_fifo, col_indices_fifo, B_accel1, B_accel2, zero_point_lhs,
                                 zero_point_rhs, acc2);

        // Write the valid rows of the block to the output streams
        LOOP_C_BUF1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS UNROLL
            if (j < B_WIDTH_INT)
            {
                // Range tracking for quantisation analysis (C simulation only)
                #ifdef simulation
                if (acc2[j] < acc2_adj_min)
                    acc2_adj_min = acc2[j];
                else if (acc2[j] > acc2_adj_max)
                    acc2_adj_max = acc2[j];
                #endif
                LOOP_C_BUF2: for (int i = 0; i < SPMM_BLOCK; i++)
                {
                    #pragma HLS UNROLL
                    if (i < crows)
                        C_fifo[j][i].write(acc2[j][i]);
                }
            }
        }

    } // A_index loop
}

// ----------------------------------------------------------------------------
// compute2 (default build): OUT = ADJ x C for row_count rows.
// For each row: read rnnz, accumulate the row with dsp_kernel_wrapper_adj_1,
// apply ReLU (values below srelu[B_index] become 0) and push one value per
// column j into C_fifo[j].
// ----------------------------------------------------------------------------
/**
 * @brief  Aggregation OUT = ADJ x C with optional thresholded ReLU (default build).
 *
 * @param model            Per-layer instruction bits (bit 4 = relu,
 *                         bit 6 = linear_mode, bit 7 = sage_mode).
 * @param srelu            Per-layer ReLU threshold.
 * @param block_size       Number of rows of C (passed to the DSP kernel).
 * @param zero_point_lhs   Zero point of the adjacency values.
 * @param zero_point_rhs   Zero point of the C values.
 * @param first_row        First adjacency row (not used).
 * @param row_count        Number of adjacency rows to process.
 * @param A_fifo           Adjacency (or attention) values, in row order.
 * @param col_indices_fifo Column index of each value.
 * @param rnnz_fifo        Number of non-zeros in each row.
 * @param B_accel1         C = FEA x W from loop_fea.
 * @param C_fifo           [out] One output stream per column, to writec.
 * @param B_index          Index of the layer being processed.
 *
 * @note Pure linear layers do not use the GNN path: no data is consumed or produced.
 */
void compute2_1(ap_uint<1> model[5][8], float srelu[5], int block_size, ap_int<8> zero_point_lhs,
                ap_int<8> zero_point_rhs, int first_row, int row_count, hls::stream<TTYPE> &A_fifo,
                hls::stream<int> &col_indices_fifo, hls::stream<int> &rnnz_fifo,
                QTYPE B_accel1[B_HEIGHT / 2][B_WIDTH_BLOCK], hls::stream<ITYPE> C_fifo[B_WIDTH_BLOCK], int B_index)
{
    ITYPE acc[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc complete

    ITYPE acc2[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc2 complete dim=0

    int B_WIDTH_INT;
    ITYPE C_fifo_val;

    B_WIDTH_INT = B_WIDTH_BLOCK;

    // Decode the layer instruction
    bool relu;

    relu = model[B_index][4];

    float relu_t = srelu[B_index];

    bool linear_mode;

    linear_mode = model[B_index][6];

    bool sage_mode;

    sage_mode = model[B_index][7];

    bool gcn_path = !(linear_mode ^ sage_mode);

    if (gcn_path == 1)
    {
        // one output row per iteration
        for (int A_index = 0; A_index < row_count; A_index++)
        {
            LOOP_ACC21: for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                #pragma HLS UNROLL
                acc2[j] = 0;
            }

            int rnnz;
            rnnz = rnnz_fifo.read();

            // acc2 = sum of all non-zeros of this ADJ row times the matching rows of C
            dsp_kernel_wrapper_adj_1(block_size, rnnz, A_fifo, col_indices_fifo, B_accel1, zero_point_lhs,
                                     zero_point_rhs, acc2);

            // ReLU (if enabled) and send one value per output column
            LOOP_C_BUF1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                #pragma HLS UNROLL
                if (j < B_WIDTH_INT)
                {
                    if (relu == 0)
                        C_fifo_val = acc2[j];
                    else if (acc2[j] < (ITYPE)relu_t)
                        C_fifo_val = 0.0;
                    else
                        C_fifo_val = acc2[j];

                    C_fifo[j].write(C_fifo_val);
                }
            }

        } // A_index loop
    }
}


// ============================================================================
// Part 5: row-level wrappers of the aggregation stage (dsp_kernel_wrapper_adj_*)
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
// One output row of ADJ x C for 4-thread builds (C split in 4 blocks).
// ----------------------------------------------------------------------------
/**
 * @brief  Accumulate one output row of ADJ x C (4-thread build).
 *
 * @param block_size       Number of C rows held by each segment b_block1..4.
 * @param M                Number of non-zeros in the adjacency row.
 * @param A_fifo           Adjacency values of the row.
 * @param col_indices_fifo Column index of each value (selects the row of C).
 * @param b_block1..4      The four segments of the C matrix.
 * @param zero_point_lhs   Zero point of the adjacency values.
 * @param zero_point_rhs   Zero point of the C values.
 * @param acc2             [in,out] Row accumulator, one element per column.
 */
void dsp_kernel_wrapper_adj_4(int block_size, int M, hls::stream<ITYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                              QTYPE b_block1[B_HEIGHT / 4][B_WIDTH_BLOCK], QTYPE b_block2[B_HEIGHT / 4][B_WIDTH_BLOCK],
                              QTYPE b_block3[B_HEIGHT / 4][B_WIDTH_BLOCK], QTYPE b_block4[B_HEIGHT / 4][B_WIDTH_BLOCK],
                              ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK])
{
    // ---- FLOAT / HALF build ----
    #if defined FLOAT || defined HALF

    // One partial accumulator per adder pipeline stage: consecutive non-zeros
    // update different accumulators, hiding the floating-point adder latency
    FTYPE acc_part[FADD_LATENCY_ADJ][B_WIDTH_BLOCK][SPMM_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_part complete

    // Output of the DSP kernel for the current non-zero
    FTYPE acc_float[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_float complete

    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL

        acc_float[j] = 0;
    }

    RESET_ACC_LOOP_SPMM: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int l = 0; l < FADD_LATENCY_ADJ; l++)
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
    DSP_LOOP_SPMM: for (int k = 0; k < BM; k += FADD_LATENCY_ADJ)
    {
        #pragma HLS PIPELINE II=FADD_LATENCY_ADJ rewind

        DSP_LOOP_SPMM2: for (int i = 0; i < FADD_LATENCY_ADJ; i++)
        {
            DTYPE v;
            int ci;
            if ((k + i) < BM) // avoid trying to read empty FIFO that only contains M elements
            {
                v = A_fifo.read();
                ci = col_indices_fifo.read();
            }
            else
            {
                v = 0;
                ci = 0;
            }

            dsp_kernel_float_adj_4(block_size, v, b_block1, b_block2, b_block3, b_block4, ci, zero_point_lhs,
                                   zero_point_rhs, acc_float);

            // Add the product to the partial accumulator of the row it belongs to
            for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                for (int z = 0; z < SPMM_BLOCK; z++)
                {
                    #pragma HLS UNROLL
                    if ((k + i) >= M_aux[z] && (k + i) < M_aux[z + 1])
                        acc_part[i][j][z] += acc_float[j];
                }
                // Range tracking for quantisation analysis (C simulation only)
                #ifdef simulation
                if (acc_part[i][j] > max_adj)
                    max_adj = acc_part[i][j];
                if (acc_part[i][j] < min_adj)
                    min_adj = acc_part[i][j];
                #endif
            }

        } // i loop

    } // k loop

    // Reduce the partial accumulators into acc_part[0]
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int l = 1; l < FADD_LATENCY_ADJ; l++)
        {
            for (int z = 0; z < SPMM_BLOCK; z++)
            {
                acc_part[0][j][z] += acc_part[l][j][z];
            }
        }
    }

    // Write the final sums to the output accumulators
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int z = 0; z < SPMM_BLOCK; z++)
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

    // One non-zero per clock: multiply with row ci of C and accumulate
    DSP_LOOP_SPMM: for (int i = 0; i < M; i++)
    {
        #pragma HLS PIPELINE
        DTYPE v = A_fifo.read();

        int ci = col_indices_fifo.read();

        dsp_kernel_int_adj_4(block_size, v, b_block1, b_block2, b_block3, b_block4, ci, zero_point_lhs, zero_point_rhs,
                             acc);

        for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            #pragma HLS UNROLL
            acc2[j] += acc[j];
        } // j loop

    } // i loop

    #endif
}

// ----------------------------------------------------------------------------
// SPMM_BLOCK output rows of ADJ x C for 2-thread builds (C split in 2 blocks).
// ----------------------------------------------------------------------------
/**
 * @brief  Accumulate SPMM_BLOCK output rows of ADJ x C (2-thread build).
 *
 * @param block_size       Number of C rows held by each segment b_block1..2.
 * @param M                Cumulative non-zero counts of the SPMM_BLOCK rows.
 * @param A_fifo           Adjacency values of the block, in row order.
 * @param col_indices_fifo Column index of each value (selects the row of C).
 * @param b_block1, b_block2  The two segments of the C matrix.
 * @param zero_point_lhs   Zero point of the adjacency values.
 * @param zero_point_rhs   Zero point of the C values.
 * @param acc2             [in,out] Accumulators, indexed [column][row in block].
 */
void dsp_kernel_wrapper_adj_2(int block_size, int M[SPMM_BLOCK], hls::stream<ITYPE> &A_fifo,
                              hls::stream<int> &col_indices_fifo, QTYPE b_block1[B_HEIGHT / 4][B_WIDTH_BLOCK],
                              QTYPE b_block2[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<8> zero_point_lhs,
                              ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK][SPMM_BLOCK])
{
    // ---- FLOAT / HALF build ----
    #if defined FLOAT || defined HALF

    // One partial accumulator per adder pipeline stage: consecutive non-zeros
    // update different accumulators, hiding the floating-point adder latency
    FTYPE acc_part[FADD_LATENCY_ADJ][B_WIDTH_BLOCK][SPMM_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_part complete

    // Output of the DSP kernel for the current non-zero
    FTYPE acc_float[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_float complete

    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL

        acc_float[j] = 0;
    }

    RESET_ACC_LOOP_SPMM: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int l = 0; l < FADD_LATENCY_ADJ; l++)
        {
            #pragma HLS UNROLL
            for (int z = 0; z < SPMM_BLOCK; z++)
            {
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
    DSP_LOOP_SPMM: for (int k = 0; k < BM; k += FADD_LATENCY_ADJ)
    {
        #pragma HLS PIPELINE II=FADD_LATENCY_ADJ rewind

        DSP_LOOP_SPMM2: for (int i = 0; i < FADD_LATENCY_ADJ; i++)
        {
            DTYPE v;
            int ci;
            if ((k + i) < BM) // avoid trying to read empty FIFO that only contains M elements
            {
                v = A_fifo.read();
                ci = col_indices_fifo.read();
            }
            else
            {
                v = 0;
                ci = 0;
            }

            dsp_kernel_float_adj_2(block_size, v, b_block1, b_block2, ci, zero_point_lhs, zero_point_rhs, acc_float);

            // Add the product to the partial accumulator of the row it belongs to
            for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                for (int z = 0; z < SPMM_BLOCK; z++)
                {
                    #pragma HLS UNROLL
                    if ((k + i) >= M_aux[z] && (k + i) < M_aux[z + 1])
                        acc_part[i][j][z] += acc_float[j];
                }
                // Range tracking for quantisation analysis (C simulation only)
                #ifdef simulation
                if (acc_part[i][j] > max_adj)
                    max_adj = acc_part[i][j];
                if (acc_part[i][j] < min_adj)
                    min_adj = acc_part[i][j];
                #endif
            }

        } // i loop

    } // k loop

    // Reduce the partial accumulators into acc_part[0]
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int l = 1; l < FADD_LATENCY_ADJ; l++)
        {
            #pragma HLS unroll
            for (int z = 0; z < SPMM_BLOCK; z++)
            {
                acc_part[0][j][z] += acc_part[l][j][z];
            }
        }
    }

    // Write the final sums to the output accumulators
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int z = 0; z < SPMM_BLOCK; z++)
        {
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

    // BM = total non-zeros of the block; M_aux = row boundaries, with M_aux[0] = 0
    int BM = M[SPMM_BLOCK - 1];

    int M_aux[SPMM_BLOCK + 1];
    M_aux[0] = 0;
    for (int j = 1; j < SPMM_BLOCK + 1; j++)
    {
        #pragma HLS UNROLL
        M_aux[j] = M[j - 1];
    }

    // One non-zero per clock; the product is added to the row z it belongs to
    DSP_LOOP_SPMM: for (int i = 0; i < BM; i += 1)
    {
        #pragma HLS PIPELINE
        DTYPE v = A_fifo.read();

        int ci = col_indices_fifo.read();

        dsp_kernel_int_adj_2(block_size, v, b_block1, b_block2, ci, zero_point_lhs, zero_point_rhs, acc);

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
// One output row of ADJ x C (single thread, default build).
// M = number of non-zeros in this row.
// ----------------------------------------------------------------------------
/**
 * @brief  Accumulate one output row of ADJ x C (single thread, default build).
 *
 * @param block_size       Number of rows of C (passed to the DSP kernel).
 * @param M                Number of non-zeros in the adjacency row.
 * @param A_fifo           Adjacency (or attention) values of the row.
 * @param col_indices_fifo Column index of each value (selects the row of C).
 * @param b_block1         C = FEA x W.
 * @param zero_point_lhs   Zero point of the adjacency values.
 * @param zero_point_rhs   Zero point of the C values.
 * @param acc2             [in,out] Row accumulator, one element per column.
 */
void dsp_kernel_wrapper_adj_1(int block_size, int M, hls::stream<TTYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                              QTYPE b_block1[B_HEIGHT][B_WIDTH_BLOCK], ap_int<8> zero_point_lhs,
                              ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK])
{
    // ---- FLOAT / HALF build ----
    #if defined FLOAT || defined HALF

    // One partial accumulator per adder pipeline stage: consecutive non-zeros
    // update different accumulators, hiding the floating-point adder latency
    FTYPE acc_part[FADD_LATENCY_ADJ][B_WIDTH_BLOCK][SPMM_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_part complete dim=0 // partition all dimensions

    // Output of the DSP kernel for the current non-zero
    FTYPE acc_float[B_WIDTH_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=acc_float complete

    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL

        acc_float[j] = 0;
    }

    RESET_ACC_LOOP_SPMM: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        for (int l = 0; l < FADD_LATENCY_ADJ; l++)
        {
            #pragma HLS UNROLL
            for (int z = 0; z < SPMM_BLOCK; z++)
            {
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
    DSP_LOOP_SPMM: for (int k = 0; k < BM; k += FADD_LATENCY_ADJ)
    {
        #pragma HLS PIPELINE II=FADD_LATENCY_ADJ rewind

        DSP_LOOP_SPMM2: for (int i = 0; i < FADD_LATENCY_ADJ; i++)
        {
            DTYPE v;
            int ci;
            if ((k + i) < BM) // avoid trying to read empty FIFO that only contains M elements
            {
                v = A_fifo.read();
                ci = col_indices_fifo.read();
            }
            else
            {
                v = 0;
                ci = 0;
            }

            dsp_kernel_float_adj_1(v, b_block1, ci, zero_point_lhs, zero_point_rhs, acc_float);

            // Add the product to the partial accumulator of the row it belongs to
            for (int j = 0; j < B_WIDTH_BLOCK; j++)
            {
                for (int z = 0; z < SPMM_BLOCK; z++)
                {
                    #pragma HLS UNROLL
                    if ((k + i) >= M_aux[z] && (k + i) < M_aux[z + 1])
                        acc_part[i][j][z] += acc_float[j];
                }
                // Range tracking for quantisation analysis (C simulation only)
                #ifdef simulation
                if (acc_part[i][j] > max_adj)
                    max_adj = acc_part[i][j];
                if (acc_part[i][j] < min_adj)
                    min_adj = acc_part[i][j];
                #endif
            }

        } // i loop

    } // k loop

    // Reduce the partial accumulators into acc_part[0]
    ACC_PART1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        ACC_PART2: for (int z = 0; z < SPMM_BLOCK; z++)
        {
            #pragma HLS UNROLL
            ACC_PART3: for (int l = 1; l < FADD_LATENCY_ADJ; l++)
            {
                #pragma HLS PIPELINE=1
                acc_part[0][j][z] += acc_part[l][j][z];
            }
        }
    }

    // Write the final sums to the output accumulators
    FLOAT_PART1: for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL
        FLOAT_PART2: for (int z = 0; z < SPMM_BLOCK; z++)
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

    // one non-zero per clock: read value + column, multiply with row C[ci], accumulate
    DSP_LOOP_SPMM: for (int i = 0; i < M; i++)
    {
        #pragma HLS PIPELINE
        TTYPE v = A_fifo.read();

        int ci = col_indices_fifo.read();

        dsp_kernel_int_adj_1(block_size, v, b_block1, ci, zero_point_lhs, zero_point_rhs, acc);

        for (int j = 0; j < B_WIDTH_BLOCK; j++)
        {
            acc2[j] += acc[j];
        } // j loop

    } // i loop

    #endif
}


// ============================================================================
// Part 6: DSP multiply kernels of the aggregation stage (dsp_kernel_*_adj_*)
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
// FLOAT build: acc[j] = a_value * B[b_row][j].
// ----------------------------------------------------------------------------
/**
 * @brief  Floating-point product of one adjacency value with one row of C.
 */
void dsp_kernel_float_adj_1(ATYPE a_value, BTYPE b_block[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row,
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
// FLOAT build: same as _adj_1, B split in 2 blocks (block_size rows each).
// ----------------------------------------------------------------------------
/**
 * @brief  Floating-point product with C distributed over two blocks.
 */
void dsp_kernel_float_adj_2(int block_size, ATYPE a_value, BTYPE b_block1[B_HEIGHT][B_WIDTH_BLOCK],
                            BTYPE b_block2[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row, ap_int<8> zero_point_lhs,
                            ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK])
{
    // Inline into the calling wrapper so the products are scheduled within its pipeline
    #pragma HLS INLINE

    // One product per column of the dense operand
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        ATYPE a_val = a_value;
        BTYPE b_val;

        // Locate b_row: block index (sel_block) and row inside that block (b_row_block)
        int sel_block;
        int b_row_block;

        if (b_row < block_size)
        {
            b_row_block = b_row;
            sel_block = 0;
        }
        if (b_row > (block_size - 1))
        {
            b_row_block = b_row - block_size;
            sel_block = 1;
        }

        // Read the candidate value from every block in parallel; the switch below selects one
        BTYPE b_val1 = b_block1[b_row_block][j];
        BTYPE b_val2 = b_block2[b_row_block][j];

        switch (sel_block)
        {
            case 0:
                b_val = b_val1; // only one value of B in each row. This is the result of the first matrix mult.
                break;
            case 1:
                b_val = b_val2;
                break;
        }
        acc[j] = (ITYPE)a_val * (ITYPE)b_val;

    } // j loop
}

// ----------------------------------------------------------------------------
// FLOAT build: same as _adj_1, B split in 4 blocks (block_size rows each).
// ----------------------------------------------------------------------------
/**
 * @brief  Floating-point product with C distributed over four blocks.
 */
void dsp_kernel_float_adj_4(int block_size, ATYPE a_value, BTYPE b_block1[B_HEIGHT][B_WIDTH_BLOCK],
                            BTYPE b_block2[B_HEIGHT][B_WIDTH_BLOCK], BTYPE b_block3[B_HEIGHT][B_WIDTH_BLOCK],
                            BTYPE b_block4[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row, ap_int<8> zero_point_lhs,
                            ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK])
{
    // Inline into the calling wrapper so the products are scheduled within its pipeline
    #pragma HLS INLINE

    // One product per column of the dense operand
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        ATYPE a_val = a_value;
        BTYPE b_val;

        // Locate b_row: block index (sel_block) and row inside that block (b_row_block)
        int sel_block;
        int b_row_block;

        if (b_row < block_size)
        {
            b_row_block = b_row;
            sel_block = 0;
        }
        if (b_row > (block_size - 1))
        {
            b_row_block = b_row - block_size;
            sel_block = 1;
        }

        if (b_row > (2 * block_size - 1) && b_row < 3 * block_size)
        {
            b_row_block = b_row - 2 * block_size;
            sel_block = 2;
        }
        if (b_row > 3 * block_size - 1)
        {
            b_row_block = b_row - 3 * block_size;
            sel_block = 3;
        }

        // Read the candidate value from every block in parallel; the switch below selects one
        BTYPE b_val1 = b_block1[b_row_block][j];
        BTYPE b_val2 = b_block2[b_row_block][j];
        BTYPE b_val3 = b_block3[b_row_block][j];
        BTYPE b_val4 = b_block4[b_row_block][j];

        switch (sel_block)
        {
            case 0:
                b_val = b_val1; // only one value of B in each row. This is the result of the first matrix mult.
                break;
            case 1:
                b_val = b_val2;
                break;
            case 2:
                b_val = b_val3;
                break;
            case 3:
                b_val = b_val4;
                break;
        }
        acc[j] = (ITYPE)a_val * (ITYPE)b_val;

    } // j loop
}


// ----------------------------------------------------------------------------
// FIXEDPOINT: acc[j] = a_value * C[b_row][j]  (one non-zero of ADJ times one row of C).
// ----------------------------------------------------------------------------
/**
 * @brief  Fixed-point product of one adjacency (or attention) value with one row of C (default build).
 */
void dsp_kernel_int_adj_1(int block_size, TTYPE a_value, QTYPE b_block1[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row,
                          ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK])
{
    // One product per column of the dense operand
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        TTYPE a_val = a_value;
        QTYPE b_val;

        // Locate b_row: block index (sel_block) and row inside that block (b_row_block)
        int sel_block;
        int b_row_block;

        if (b_row < block_size)
        {
            b_row_block = b_row;
            sel_block = 0;
        }

        // Single block: the value is always taken from b_block1
        QTYPE b_val1 = b_block1[b_row_block][j];

        switch (sel_block)
        {
            case 0:
                b_val = b_val1; // only one value of B in each row. This is the result of the first matrix mult.
                break;
        }

        // Widen both operands to the accumulator type before multiplying
        ITYPE a_val_i = (ITYPE)a_val;

        ITYPE b_val_i;

        // 1-bit mode: decode the stored bit into the value +0.5 or -0.5
        #if (qbits == 1)
        if (b_val == 0)
            b_val_i = (ITYPE)(0.5);
        else
            b_val_i = (ITYPE)(-0.5);
        #else

        b_val_i = (ITYPE)b_val;

        #endif

        ITYPE acc_i = a_val_i * b_val_i;

        acc[j] = acc_i;
    } // j loop
}

// ----------------------------------------------------------------------------
// FIXEDPOINT, 2 threads: C is split in 2 blocks, sel_block picks the block that holds b_row.
// ----------------------------------------------------------------------------
/**
 * @brief  Fixed-point product with C distributed over two blocks (2-thread build).
 */
void dsp_kernel_int_adj_2(int block_size, ITYPE a_value, QTYPE b_block1[B_HEIGHT / 2][B_WIDTH_BLOCK],
                          QTYPE b_block2[B_HEIGHT / 2][B_WIDTH_BLOCK], ap_int<32> b_row, ap_int<8> zero_point_lhs,
                          ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK])
{
    // Clear the output products
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL

        acc[j] = 0;
    }

    // One product per column of the dense operand
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        ATYPE a_val = a_value;
        BTYPE b_val;

        // Locate b_row: block index (sel_block) and row inside that block (b_row_block)
        int sel_block;
        int b_row_block;

        if (b_row < block_size)
        {
            b_row_block = b_row;
            sel_block = 0;
        }
        if (b_row > (block_size - 1))
        {
            b_row_block = b_row - block_size;
            sel_block = 1;
        }

        // Read the candidate value from every block in parallel; the switch below selects one
        BTYPE b_val1 = b_block1[b_row_block][j];
        BTYPE b_val2 = b_block2[b_row_block][j];

        switch (sel_block)
        {
            case 0:
                b_val = b_val1; // only one value of B in each row. This is the result of the first matrix mult.
                break;
            case 1:
                b_val = b_val2;
                break;
        }

        // Widen both operands to the accumulator type before multiplying
        ITYPE a_val_i = (ITYPE)a_val;
        ITYPE b_val_i = (ITYPE)b_val;

        ITYPE acc_i = a_val_i * b_val_i;
        acc[j] += acc_i;
    } // j loop
}

// ----------------------------------------------------------------------------
// FIXEDPOINT, 4 threads: C is split in 4 blocks, sel_block picks the block that holds b_row.
// Note: this one ADDS into acc (+=), the other kernels overwrite acc (=).
// ----------------------------------------------------------------------------
/**
 * @brief  Fixed-point product with C distributed over four blocks (4-thread build).
 */
void dsp_kernel_int_adj_4(int block_size, TTYPE a_value, QTYPE b_block1[B_HEIGHT / 4][B_WIDTH_BLOCK],
                          QTYPE b_block2[B_HEIGHT / 4][B_WIDTH_BLOCK], QTYPE b_block3[B_HEIGHT / 4][B_WIDTH_BLOCK],
                          QTYPE b_block4[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<32> b_row, ap_int<8> zero_point_lhs,
                          ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK])
{
    // Clear the output products
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        #pragma HLS UNROLL

        acc[j] = 0;
    }

    // One product per column of the dense operand
    for (int j = 0; j < B_WIDTH_BLOCK; j++)
    {
        TTYPE a_val = a_value;
        QTYPE b_val;

        // Locate b_row: block index (sel_block) and row inside that block (b_row_block)
        int sel_block;
        int b_row_block;

        if (b_row < block_size)
        {
            b_row_block = b_row;
            sel_block = 0;
        }
        if (b_row > (block_size - 1) && b_row < 2 * block_size)
        {
            b_row_block = b_row - block_size;
            sel_block = 1;
        }
        if (b_row > (2 * block_size - 1) && b_row < 3 * block_size)
        {
            b_row_block = b_row - 2 * block_size;
            sel_block = 2;
        }
        if (b_row > 3 * block_size - 1)
        {
            b_row_block = b_row - 3 * block_size;
            sel_block = 3;
        }

        // Read the candidate value from every block in parallel; the switch below selects one
        QTYPE b_val1 = b_block1[b_row_block][j];
        QTYPE b_val2 = b_block2[b_row_block][j];
        QTYPE b_val3 = b_block3[b_row_block][j];
        QTYPE b_val4 = b_block4[b_row_block][j];

        switch (sel_block)
        {
            case 0:
                b_val = b_val1; // only one value of B in each row. This is the result of the first matrix mult.
                break;
            case 1:
                b_val = b_val2;
                break;
            case 2:
                b_val = b_val3;
                break;
            case 3:
                b_val = b_val4;
                break;
        }

        // Widen both operands to the accumulator type before multiplying
        ITYPE a_val_i = (ITYPE)a_val;
        ITYPE b_val_i = (ITYPE)b_val;

        ITYPE acc_i = a_val_i * b_val_i;
        acc[j] += acc_i;
    } // j loop
}
