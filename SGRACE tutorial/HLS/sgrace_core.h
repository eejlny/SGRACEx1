/*
====================================================================================
* This file is part of the SGRACE GNN accelerator
* has been written at Linköping/UPM University
* Author : Jose Nunez-Yanez
* Copyright (C) 2026 Jose Nunez-Yanez
* Licensed under the MIT license. See LICENSE file in the project root for details
====================================================================================
====================================================================================
*/


/*
sgrace_core.h: shared includes, constants, buffer types and the declaration of
EVERY kernel function. Every .cpp file starts with #include "sgrace_core.h",
so a function in one file can call a function in any other file.

Source files:
    sgrace_main.h          configuration switches and data types
    sgrace_core.h          this file
    sgrace_main.cpp        top level: mmult_top (hardware top), mmult_wrapper, kernelmult1
    sgrace_collect.cpp     collect stage   : FEA x W           (loop_fea, compute1_*, ...)
    sgrace_aggregate.cpp   aggregate stage : attention, ADJ x C (loop_adj2, loop_attention, loop_adj, compute2_*, ...)
    sgrace_read_write.cpp  matrix readers, quantisers and output writers

Order of the stages:
    loop_fea (FEA x W) -> loop_attention (ADJ + GAT softmax) -> loop_adj (ADJ x C) -> writers
*/
#ifndef __SGRACE_CORE_H__
#define __SGRACE_CORE_H__

#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <hls_math.h>

#include <string>
#include <fstream>
#include <sstream>

#include "ap_axi_sdata.h"
#include "hls_stream.h"
#include "ap_int.h"

#include "sgrace_main.h"
#include "hls_streamofblocks.h"


// buf : one on-chip buffer that holds C = FEA x W for all nodes of a layer
// bufl: the same for the linear path (FEA x W2)
typedef QTYPE buf[F_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK];
typedef QLTYPE bufl[F_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK];

const int BLOCK = B_WIDTH_BLOCK; // BLOCK should be less than B_WIDTH_BLOCK
const int SBLOCK = SPMM_BLOCK; 
const int SBLOCK_LIN = 1; 

const int PARALLEL_ROW = B_BLOCK_PARALLEL;
// depth of the normal FIFOs between the stages
const int FIFO_DEPTH = MAX_FIFO;

const int LINEAR_DEPTH = B_WIDTH_BLOCK * B_HEIGHT;

// OPT_ATTN control how much sparsity expected in adj (e.g. OPT_ATTN worse case with fully dense adjacency)
// depth of the attention FIFOs (they must hold a full row of edges)
const int FIFO_DEPTH_ATTN = A_HEIGHT / OPT_ATTN;
const int FIFO_DEPTH_ATTN2 = A_HEIGHT * ATEN_BLOCK / OPT_ATTN;

// adder latency, only used in the FLOAT / HALF builds
const int FADD_LATENCY_ADJ = FTYPE_LATENCY_ADJ;
const int FADD_LATENCY_FEA = FTYPE_LATENCY_FEA;


// min/max trackers, only in a simulation build (defined in the testbench)
#ifdef simulation
extern float max_adj;
extern float min_adj;
extern float max_fea;
extern float min_fea;
extern float acc2_fea_min;
extern float acc2_fea_max;
extern float acc2_adj_min;
extern float acc2_adj_max;
#endif


// ============================================================================
// Function declarations (grouped by topic; the file that holds each group is named)
// ============================================================================

// ---- quantisers (sgrace_read_write.cpp, Part 4) ----
void quanta(ATYPE &BW, float B, float quantization_scale, int f_align, int beta_qu);
void quantf(FTYPE &BW, float B, float quantization_scale[5], int f_align, int beta_qu, int B_index);
void quantl(LTYPE &BW, float B, float quantization_scale[5], int f_align, int beta_qu, int B_index);
void quantw(BTYPE &BW, float B, float quantization_scale[5], int f_align, int beta_qu, int B_index);
void quantwl(BLTYPE &BW, float B, float quantization_scale[5], int f_align, int beta_qu, int B_index);

// ---- DSP multiply kernels: *_adj_* in sgrace_aggregate.cpp (Part 6),
//      *_fea / *_lin in sgrace_collect.cpp (Part 4) ----
void dsp_kernel_float_adj_1(ATYPE a_value, BTYPE b_block[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row,
                            ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);
void dsp_kernel_float_adj_2(int block_size, ATYPE a_value, BTYPE b_block1[B_HEIGHT][B_WIDTH_BLOCK],
                            BTYPE b_block2[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row, ap_int<8> zero_point_lhs,
                            ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);
void dsp_kernel_float_adj_4(int block_size, ATYPE a_value, BTYPE b_block1[B_HEIGHT][B_WIDTH_BLOCK],
                            BTYPE b_block2[B_HEIGHT][B_WIDTH_BLOCK], BTYPE b_block3[B_HEIGHT][B_WIDTH_BLOCK],
                            BTYPE b_block4[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row, ap_int<8> zero_point_lhs,
                            ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);
void dsp_kernel_float_fea(ATYPE a_value, BTYPE b_block[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row,
                          ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);
void dsp_kernel_int_adj_1(int block_size, TTYPE a_value, QTYPE b_block1[B_HEIGHT][B_WIDTH_BLOCK], ap_int<32> b_row,
                          ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);
void dsp_kernel_int_adj_2(int block_size, ITYPE a_value, QTYPE b_block1[B_HEIGHT / 2][B_WIDTH_BLOCK],
                          QTYPE b_block2[B_HEIGHT / 2][B_WIDTH_BLOCK], ap_int<32> b_row, ap_int<8> zero_point_lhs,
                          ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);
void dsp_kernel_int_adj_4(int block_size, TTYPE a_value, QTYPE b_block1[B_HEIGHT / 4][B_WIDTH_BLOCK],
                          QTYPE b_block2[B_HEIGHT / 4][B_WIDTH_BLOCK], QTYPE b_block3[B_HEIGHT / 4][B_WIDTH_BLOCK],
                          QTYPE b_block4[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<32> b_row, ap_int<8> zero_point_lhs,
                          ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);
void dsp_kernel_int_fea(FTYPE a_value, BTYPE b_block[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<32> b_row,
                        ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);
void dsp_kernel_int_lin(LTYPE a_value, BLTYPE b_block[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<32> b_row,
                        ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc[B_WIDTH_BLOCK]);

// ---- output writers (sgrace_read_write.cpp, Part 5) ----
void writec(float deq_factor[5], ap_uint<1> model[5][8], int first_row, int row_count, int N_adj, ap_uint<8> P[5],
            hls::stream<ITYPE> write_fifo[B_WIDTH_BLOCK], QLTYPE linear_pipo[B_HEIGHT][B_WIDTH_BLOCK],
            hls::stream<OUTTYPE> &CS, int B_index, int layer_loop);
void writeout(ap_uint<1> model[5][8], int first_row, int row_count, int N_adj, ap_uint<8> P[5],
              hls::stream<OUTTYPE> &write_fifo, OUTTYPE *C, hls::stream<ASTYPE> &CS, hls::stream<ASTYPE> &CSR,
              hls::stream<ASTYPE> &CSC, int B_index, int layer_loop);
void writec_transpose(float deq_factor, bool stream_mode, int first_row, int row_count, int N_adj, int P,
                      hls::stream<ITYPE> write_fifo[B_WIDTH_BLOCK], OUTTYPE *C, hls::stream<ASTYPE> &CS, int B_index);
void writes(float deq_factor[5], ap_uint<1> model[5][8], int first_row, int row_count, int N_adj, ap_uint<8> P[5],
            hls::stream<TTYPE> &write_fifo, hls::stream<int> &rnnz_fifo, OUTTYPE *C, int B_index);
void writesx4(float deq_factor, bool gat_mode, int row_count1, int row_count2, int row_count3, int row_count4,
              hls::stream<TTYPE> &write_fifo1, hls::stream<TTYPE> &write_fifo2, hls::stream<TTYPE> &write_fifo3,
              hls::stream<TTYPE> &write_fifo4, hls::stream<int> &rnnz_fifo1, hls::stream<int> &rnnz_fifo2,
              hls::stream<int> &rnnz_fifo3, hls::stream<int> &rnnz_fifo4, OUTTYPE *C, int B_index);

// ---- row-pointer readers (sgrace_read_write.cpp, Part 2) ----
void readptr_csr_fea(bool gemm_mode, int N, int M, int *rowPtr, hls::stream<int> &rnnz_fifo);
void read_ptr2(int nnz_fea, int *rowPtr, hls::stream<int> &index_fifo);
void read_ptr(bool stream_mode, int nnz_fea, int *rowPtr, hls::stream<int> &index_fifo);
void proc_ptr(int nnz_fea, hls::stream<int> &index_fifo, hls::stream<int> &rnnz_fifo);
void proc_ptr2(bool gcn_path, bool linear_mode, bool stream_mode, int nnz_fea, hls::stream<int> &index_fifo,
               hls::stream<ASTYPE> &rowPtrs, hls::stream<int> &rnnz_fifo, hls::stream<int> &rnnz_fifo_sage);
void read_dataflow2(bool gcn_path, bool linear_mode, bool stream_mode, int nnz_fea, int *rowPtr,
                    hls::stream<ASTYPE> &rowPtrs, hls::stream<int> &rnnz_fifo, hls::stream<int> &rnnz_fifo_sage);
void read_dataflow(int nnz_fea, int *rowPtr, hls::stream<int> &rnnz_fifo);
void readptr_coo_fea(int nnz_fea, bool sage_mode, bool linear_mode, bool stream_mode, bool gemm_mode, int N, int M,
                     int *rowPtr, hls::stream<ASTYPE> &rowPtrs, hls::stream<int> &rnnz_fifo,
                     hls::stream<int> &rnnz_fifo_sage);
void readptr_csr_adj(bool gemm_mode, int N, int M, int *rowPtr, hls::stream<int> &rnnz_fifo);
void readptr_coo_adj(int nnz_adj, bool sage_mode, bool linear_mode, bool gemm_mode, int N, int M, int *rowPtr,
                     hls::stream<int> &rnnz_fifo);

// ---- value / column readers (sgrace_read_write.cpp, Part 3) ----
void readval_csr_adj(int beta_qu, int f_align, float quantization_scale_fea, bool gemm_mode, int ccount, int last_index,
                     hls::stream<ATYPE> &A_fifo, hls::stream<int> &col_indices_fifo, INTYPE *values, int *columnIndex);
void readval_coo_adj(int beta_qu, int f_align, float quantization_scale_fea, bool sage_mode, bool linear_mode,
                     bool gemm_mode, int ccount, int last_index, hls::stream<ATYPE> &A_fifo,
                     hls::stream<int> &col_indices_fifo, INTYPE *values, int *columnIndex);
void readval_csr_adj2(int beta_qu, int f_align, float quantization_scale_fea, bool gemm_mode, int ccount,
                      int last_index, hls::stream<ITYPE> &A_fifo, hls::stream<int> &col_indices_fifo, INTYPE *values,
                      int *columnIndex);
void readval_coo_adj2(int beta_qu, int f_align, float quantization_scale_fea, bool sage_mode, bool linear_mode,
                      bool gemm_mode, int ccount, int last_index, hls::stream<ITYPE> &A_fifo,
                      hls::stream<int> &col_indices_fifo, INTYPE *values, int *columnIndex);
void readval_coo_fea(int beta_qu, int f_align, int beta_qul, int f_alignl, float quantization_scale_fea[5],
                     float quantization_scale_lin[5], bool sage_mode, bool linear_mode, bool stream_mode,
                     bool gemm_mode, int ccount, int last_index, hls::stream<FTYPE> &A_fifo,
                     hls::stream<int> &col_indices_fifo, hls::stream<LTYPE> &A_fifo_sage,
                     hls::stream<int> &col_indices_fifo_sage, INTYPE *values, hls::stream<ASTYPE> &valuess,
                     int *columnIndex, hls::stream<ASTYPE> &columnIndex_feas, int B_index);

// ---- top-level matrix readers (sgrace_read_write.cpp, Part 1) ----
void reada1_coo(int nnz_fea, int beta_qu, int f_align, int beta_qul, int f_alignl, float quantization_scale_fea[5],
                float quantization_scale_lin[5], int &last_index, ap_uint<1> model[5][8], int M, int first_row,
                int row_count, hls::stream<FTYPE> &A_fifo_fea, hls::stream<int> &col_indices_fifo_fea,
                hls::stream<int> &rnnz_fifo_fea, hls::stream<LTYPE> &A_fifo_fea_sage,
                hls::stream<int> &col_indices_fifo_fea_sage, hls::stream<int> &rnnz_fifo_fea_sage, int *rowPtr_fea,
                int *columnIndex_fea, INTYPE *values_fea, hls::stream<ASTYPE> &rowPtr_feas,
                hls::stream<ASTYPE> &columnIndex_feas, hls::stream<ASTYPE> &values_feas, int B_index, int layer_loop);
void reada2_csr(int beta_qu, int f_align, float quantization_scale_adj, bool gemm_mode, int M, int first_row,
                int row_count, hls::stream<ATYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                hls::stream<int> &rnnz_fifo_adj_total_e, hls::stream<int> &rnnz_fifo_adj_total_s,
                hls::stream<int> &rnnz_fifo_adj, int *rowPtr_adj, int *columnIndex_adj, INTYPE *values_adj);
void reada2_coo(int nnz_adj, int beta_qu, int f_align, float quantization_scale_adj, ap_uint<1> model[5][8], int M,
                int first_row, int row_count, hls::stream<ATYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                hls::stream<int> &rnnz_fifo_adj_total_e, hls::stream<int> &rnnz_fifo_adj_total_s,
                hls::stream<int> &rnnz_fifo_adj, int *rowPtr_adj, int *columnIndex_adj, INTYPE *values_adj, int B_index);
void reada22_coo(int nnz_adj, int beta_qu, int f_align, float quantization_scale_adj, ap_uint<1> model[5][8], int M,
                 int first_row, int row_count, hls::stream<ITYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                 hls::stream<int> &rnnz_fifo_adj, int *rowPtr_adj, int *columnIndex_adj, INTYPE *values_adj,
                 int B_index);
void reada22_csr(int beta_qu, int f_align, float quantization_scale_adj, bool gemm_mode, int M, int first_row,
                 int row_count, hls::stream<ITYPE> &A_fifo_adj, hls::stream<int> &col_indices_fifo_adj,
                 hls::stream<int> &rnnz_fifo_adj, int *rowPtr_adj, int *columnIndex_adj, INTYPE *values_adj);

// ---- row-level wrappers: _adj_* in sgrace_aggregate.cpp (Part 5),
//      _fea / _lin in sgrace_collect.cpp (Part 3) ----
void dsp_kernel_wrapper_adj_4(int block_size, int M, hls::stream<ITYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                              QTYPE b_block1[B_HEIGHT / 4][B_WIDTH_BLOCK], QTYPE b_block2[B_HEIGHT / 4][B_WIDTH_BLOCK],
                              QTYPE b_block3[B_HEIGHT / 4][B_WIDTH_BLOCK], QTYPE b_block4[B_HEIGHT / 4][B_WIDTH_BLOCK],
                              ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK]);
void dsp_kernel_wrapper_adj_2(int block_size, int M[SPMM_BLOCK], hls::stream<ITYPE> &A_fifo,
                              hls::stream<int> &col_indices_fifo, QTYPE b_block1[B_HEIGHT / 4][B_WIDTH_BLOCK],
                              QTYPE b_block2[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<8> zero_point_lhs,
                              ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK][SPMM_BLOCK]);
void dsp_kernel_wrapper_adj_1(int block_size, int M, hls::stream<TTYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                              QTYPE b_block1[B_HEIGHT][B_WIDTH_BLOCK], ap_int<8> zero_point_lhs,
                              ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK]);
void dsp_kernel_wrapper_fea(bool gemm_mode, int M[SPMM_BLOCK], hls::stream<FTYPE> &A_fifo,
                            hls::stream<int> &col_indices_fifo, BTYPE b_block[B_HEIGHT / 4][B_WIDTH_BLOCK],
                            ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK][SPMM_BLOCK]);
void dsp_kernel_wrapper_lin(bool gemm_mode, int M, hls::stream<LTYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                            BLTYPE b_block[B_HEIGHT / 4][B_WIDTH_BLOCK], ap_int<8> zero_point_lhs,
                            ap_int<8> zero_point_rhs, ITYPE acc2[B_WIDTH_BLOCK]);

// ---- compute units: scale, compute2_* in sgrace_aggregate.cpp (Part 4),
//      float_to_fix, compute1_* in sgrace_collect.cpp (Part 2) ----
void scale(ap_int<32> *quantized_multiplier, ap_int<32> *shift, ap_int<32> *bias, ap_int<8> zero_point_dst,
           ap_int<8> clamp_max, ap_int<8> clamp_min, int N, int M, int P, hls::stream<ITYPE> C_fifo[B_WIDTH_BLOCK],
           int B_index, int B_index_loop, int tail, hls::stream<ITYPE> write_fifo[B_WIDTH_BLOCK]);
void compute2_4(bool relu, float relu_t, int block_size, ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs,
                int first_row, int row_count, hls::stream<ITYPE> &A_fifo, hls::stream<int> &col_indices_fifo,
                hls::stream<int> &rnnz_fifo, QTYPE B_accel1[B_HEIGHT / 2][B_WIDTH_BLOCK],
                QTYPE B_accel2[B_HEIGHT / 2][B_WIDTH_BLOCK], QTYPE B_accel3[B_HEIGHT / 4][B_WIDTH_BLOCK],
                QTYPE B_accel4[B_HEIGHT / 4][B_WIDTH_BLOCK], hls::stream<ITYPE> C_fifo[B_WIDTH_BLOCK]);
void compute2_2(int block_size, ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, int first_row, int row_count,
                hls::stream<ITYPE> &A_fifo, hls::stream<int> &col_indices_fifo, hls::stream<int> rnnz_fifo[SPMM_BLOCK],
                QTYPE B_accel1[B_HEIGHT / 2][B_WIDTH_BLOCK], QTYPE B_accel2[B_HEIGHT / 2][B_WIDTH_BLOCK],
                hls::stream<ITYPE> C_fifo[B_WIDTH_BLOCK][SPMM_BLOCK], int B_index, int B_index_loop, int tail);
void compute2_1(ap_uint<1> model[5][8], float srelu[5], int block_size, ap_int<8> zero_point_lhs,
                ap_int<8> zero_point_rhs, int first_row, int row_count, hls::stream<TTYPE> &A_fifo,
                hls::stream<int> &col_indices_fifo, hls::stream<int> &rnnz_fifo,
                QTYPE B_accel1[B_HEIGHT / 2][B_WIDTH_BLOCK], hls::stream<ITYPE> C_fifo[B_WIDTH_BLOCK], int B_index);
QTYPE8 float_to_fix(float f_in, int n_bits);
void compute1_1(STYPE scale_fea[5], ITYPE *max_fea, int quantized_multiplier, ap_uint<1> model[5][8],
                ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, int first_row, int row_count,
                hls::stream<FTYPE> &A_fifo, hls::stream<int> &col_indices_fifo, hls::stream<int> &rnnz_fifo,
                BTYPE B_accel[B_HEIGHT][B_WIDTH_BLOCK], QTYPE C_buf1[B_HEIGHT][B_WIDTH_BLOCK],
                QTYPE A_buf1[B_HEIGHT][B_WIDTH_BLOCK], int B_index);
void compute1_12(STYPE scale_fea[5], ITYPE *max_fea, int quantized_multiplierl, ap_uint<1> model[5][8],
                 ap_int<8> zero_point_lhs, ap_int<8> zero_point_rhs, int first_row, int row_count,
                 hls::stream<LTYPE> &A_fifo, hls::stream<int> &col_indices_fifo, hls::stream<int> &rnnz_fifo,
                 BLTYPE B_accel[B_HEIGHT][B_WIDTH_BLOCK], QLTYPE linear_pipo[B_HEIGHT][B_WIDTH_BLOCK], int B_index);

// ---- GAT attention kernels (sgrace_aggregate.cpp, Part 3) ----
void mxv(int M, int P_w, QTYPE C_mxv[B_HEIGHT][B_WIDTH_BLOCK], BTYPE *A, TTYPE *WH1, TTYPE *WH2);
void mxv1(int M, int P_w, QTYPE C_mxv[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK], BTYPE ate_m_int[B_WIDTH_BLOCK * 2],
          TTYPE *WH1, TTYPE *WH21, TTYPE *WH22, TTYPE *WH23, TTYPE *WH24);
void mxv4(int M1, int M2, int M3, int M4, int P_w, QTYPE C_mxv1[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK],
          QTYPE C_mxv2[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK], QTYPE C_mxv3[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK],
          QTYPE C_mxv4[B_HEIGHT / FEA_THREADS][B_WIDTH_BLOCK], BTYPE *A, TTYPE *WH11, TTYPE *WH211, TTYPE *WH212,
          TTYPE *WH213, TTYPE *WH214, TTYPE *WH12, TTYPE *WH221, TTYPE *WH222, TTYPE *WH223, TTYPE *WH224, TTYPE *WH13,
          TTYPE *WH231, TTYPE *WH232, TTYPE *WH233, TTYPE *WH234, TTYPE *WH14, TTYPE *WH241, TTYPE *WH242, TTYPE *WH243,
          TTYPE *WH244);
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
                                          hls::stream<int> &EO_rnnz_fifo, int B_index);
void generate_attention_candidates(bool gat_mode, int N_adj, int N_block, hls::stream<ATYPE> &A_fifo_adj,
                                   hls::stream<int> &col_indices_fifo_adj, hls::stream<int> rnnz_fifo_adj[SPMM_BLOCK],
                                   hls::stream<int> &E_col_indices_fifo, hls::stream<int> E_rnnz_fifo[SPMM_BLOCK],
                                   hls::stream<ATYPE> &A_fifo, hls::stream<TTYPE> &E_fifo, hls::stream<TTYPE> &max_fifo,
                                   hls::stream<TTYPE> &EO_fifo, hls::stream<int> &EO_rnnz_fifo, TTYPE *WH1, TTYPE *WH21,
                                   TTYPE *WH22, TTYPE *WH23, TTYPE *WH24);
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
    hls::stream<int> &EO_rnnz_fifo2, hls::stream<int> &EO_rnnz_fifo3, hls::stream<int> &EO_rnnz_fifo4);

void func_rnnz(int i, int N_adj, hls::stream<ATYPE> &max_fifo, hls::stream<int> rnnz_fifo[SPMM_BLOCK],
               hls::stream<int> rnnz_f[ATEN_BLOCK], hls::stream<ATYPE> val_f[ATEN_BLOCK]);

void func_exp(hls::stream<int> rnnz_f[ATEN_BLOCK], hls::stream<ATYPE> val_f[ATEN_BLOCK], hls::stream<FTYPE> &E_fifo,
              hls::stream<ATYPE> sum_f[ATEN_BLOCK], hls::stream<ATYPE> val_f2[ATEN_BLOCK],
              hls::stream<int> rnnz_f2[ATEN_BLOCK], hls::stream<ATYPE> &support_f);

void func_fixed(int N_adj, hls::stream<ATYPE> sum_f[ATEN_BLOCK], hls::stream<ATYPE> val_f2[ATEN_BLOCK],
                hls::stream<int> rnnz_f2[ATEN_BLOCK], hls::stream<ATYPE> sum_f2[ATEN_BLOCK],
                hls::stream<int> rnnz_f3[ATEN_BLOCK]);

void func_div(hls::stream<int> rnnz_att_fifo[SPMM_BLOCK], hls::stream<ATYPE> &A_fifo, hls::stream<ATYPE> &support_f,
              hls::stream<int> &col_indices_fifo, hls::stream<ATYPE> sum_f2[ATEN_BLOCK],
              hls::stream<int> rnnz_f3[ATEN_BLOCK], hls::stream<ATYPE> &val_att_fifo, hls::stream<int> &col_att_fifo);

#ifndef func_loops
void compute_attention2(ap_uint<1> model[5][8], int N_adj, hls::stream<ATYPE> &A_fifo,
                        hls::stream<int> &col_indices_fifo, hls::stream<int> &rnnz_fifo, hls::stream<TTYPE> &E_fifo,
                        hls::stream<TTYPE> &max_fifo, hls::stream<TTYPE> &val_att_fifo, hls::stream<int> &col_att_fifo,
                        hls::stream<int> &rnnz_att_fifo, hls::stream<TTYPE> &SO_fifo, hls::stream<int> &SO_rnnz_fifo,
                        int B_index);
#endif

// ---- adjacency read + attention loop (sgrace_aggregate.cpp, Part 2) ----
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
                    hls::stream<int> &col_att_fifo4, hls::stream<TTYPE> &val_att_fifo4, int layer_loop);

// ---- collect stage loop and weight loaders (sgrace_collect.cpp, Part 1) ----
void readb(bool load_weights, ap_uint<1> model[5][8], int beta_qu, int f_align, float quantization_scale_w[5],
           int M_fea, ap_uint<8> P_w[5], int B_index, BTYPE B_accel[B_HEIGHT][B_WIDTH_BLOCK], INTYPES *B);

void readbl(bool load_weights, ap_uint<1> model[5][8], int beta_qu, int f_align, float quantization_scale_w[5],
            int M_fea, ap_uint<8> P_w[5], int B_index, BLTYPE B_accel[B_HEIGHT][B_WIDTH_BLOCK], INTYPES *B);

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
              int layer_loop);

// ---- aggregate stage loops (sgrace_aggregate.cpp, Part 1) ----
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
              hls::stream<ASTYPE> &DS4);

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
               hls::stream<ASTYPE> &DS4);

// ---- FIFO check helpers (sgrace_main.cpp) ----
void check_fifo_0(int a_values, hls::stream<ITYPE> &A_fifo, hls::stream<ITYPE> &A_fifo_out);
void check_fifo_2(int N, hls::stream<ITYPE> &C_fifo, hls::stream<ITYPE> &C_fifo_out);
void check_fifo_1(int N, int B_index, int B_index_loop, int tail, hls::stream<ITYPE> &C_fifo,
                  hls::stream<ITYPE> &C_fifo_out);

// ---- top level (sgrace_main.cpp) ----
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
    INTYPE *values_adj1, INTYPE *values_adj2, INTYPE *values_adj3, INTYPE *values_adj4);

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
               INTYPE *values_adj2, INTYPE *values_adj3, INTYPE *values_adj4);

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
                 int N_adj, int M_adj, int M_fea, int P_w);


#endif // __SGRACE_CORE_H__
