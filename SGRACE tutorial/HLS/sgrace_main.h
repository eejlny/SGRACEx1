/*
===============================================================================
* This file is part of the SGRACE GNN accelerator
* has been written at Linkoping/UPM University
* Author : Jose Nunez-Yanez
*Copyright (C) 2026 Jose Nunez-Yanez
*Licensed under the MIT license. See LICENSE file in the project root for details
===============================================================================
*/

#ifndef __MATRIX_MULT_H__
#define __MATRIX_MULT_H__



#include <vector>


/*==============================================================================
 * INFO
 *============================================================================*/

/*
 * WARNING:
 *   This accelerator uses a writec loop that ignores possible tails.
 *   This means that the width of the WEIGHT matrix has to be a multiple
 *   of the number of cores.
 *
 *   For example: 64 for P_w and then 16 cores, so a total of 4 EXACT
 *   tiles are processed.
 *
 * USE_SBLOCKS:
 *   USE_SBLOCKS is configurable to use SPMM_BLOCK or not. This optimizes
 *   the writec loop without SPMM_BLOCK, so that the writing to memory is
 *   more efficient. This is important if the amount of work is so little
 *   that the bottleneck is the write loop.
 */
// =========================================================================

/*
 * 64 * 16 (values in a 32-bit word (ternary)) = 1024
 * 1536 and 16 in a word, so 96 words of 32-bit.
 * 1536 and 4 in a word, so 384 words of 8-bit.
 */



/*==============================================================================
 * SIMULATIOIN
 *============================================================================*/
// #define simulation





/*==============================================================================
 * Maximum matrix sizes
 *============================================================================*/
// Maximum matrix sizes (they set the size of the on-chip buffers)
//   MAX_N : number of nodes (rows of ADJ and FEA)
//   MAX_M : number of input features (columns of FEA = rows of W)
//   MAX_P : number of output features (columns of W)
/*
 * Maximum matrix sizes. You can also use these values:
 *   MAX_N : 64, 256, 1024, 4096, 6144, 8192, 16384, 20480, 32768, 38000, 98304
 *   MAX_M : 48, 96, 256, 384, 768, 1024, 1536, 2048, 4096, 6144, 8192, 16384,
 *           20480, 24576, 32768, 38000, 98304
 *   MAX_P : 1, 16, 64, 512, 2048
 */
#define MAX_N 4096
#define MAX_M 4096
#define MAX_P 64


/*==============================================================================
 * Number format and precision
 *============================================================================*/
/*
 * Number format : FIXEDPOINT (default), or FLOAT / HALF (old builds).
 * qbits / qbitsl: bit width of the GNN path / linear path values.
 */
#define FIXEDPOINT
#define qbits  8
#define qbitsl 8


/*==============================================================================
 * FIFOs and ping-pong buffers
 *============================================================================*/

/*
 * MAX_FIFO    : depth of the normal FIFOs.
 * PIPO_BLOCKS : number of blocks in the ping-pong buffers between loop_fea
 *               and loop_adj.
 */
#define MAX_FIFO    16
#define PIPO_BLOCKS 2 // Use a PIPO with only one block to save memory, instead of the standard 2.


/*==============================================================================
 * Buffer dimensions
 *============================================================================*/

/*
 * Buffer dimensions:
 *   A = adjacency
 *   F = features
 *   B = weights
 *   C = FEA x W
 */
#define A_HEIGHT MAX_N
#define F_HEIGHT MAX_N
#define B_HEIGHT MAX_M
#define B_WIDTH  MAX_P
#define C_WIDTH MAX_P


/*==============================================================================
 * Feature switches (1 = on, 0 = off)
 *============================================================================*/

/*
 * COO_MODE                  : 1 = sparse inputs in COO format, 0 = CSR.
 * FEA_THREADS / ADJ_THREADS : parallel threads of the two stages
 *                             (only 1 is working now).
 */
#define SIGNED_MODE   0 // Use when training configuration, so all inputs are signed.
#define COO_MODE      1
#define INT_QUANT     1 // Internal quantization, so interface to DDR set to float.
#define INT_QUANT_A   1 // Internal hardware quantization of adjacency (can be done in software if adjacency is fixed).
#define INT_QUANT_F   1 // Internal hardware quantization of features (important since input/features is not constant).
#define INT_QUANT_W   1 // Internal hardware quantization of weights (can be done in software if weights are fixed/inference only).
#define INT_DEQUANT   1 // Remove the scaling of the quantization and the internal scaling in the output (needed and done in hardware).
#define FEA_THREADS   1
#define ADJ_THREADS   1
#define GAT_ENABLE    0 // Implement support for GAT.
#define LINEAR_ENABLE 1 // Implement support for LINEAR.
#define GATV2         0 // Use GATv2 modification, or standard GAT.
#define SPMM_BLOCK    1 // Fused row execution optimization to improve sparse performance: 1 = no fusion, or 4 for 4-row fusion.
#define ATEN_BLOCK    1 // Leave ATEN_BLOCK at 1, since dataflow issues otherwise.

/*
 * OPT_ATTN controls how much sparsity is expected in adj:
 *   OPT_ATTN = 1 : worse case, with fully dense adjacency.
 *   OPT_ATTN = 8 : 12.5% non zeros in adj.
 * This is per row; some rows have quite a few nonzeros.
 *
 * With OPT_ATTN 8 and 4096 adj, you have buffer for 512 nonzeros.
 */
#define OPT_ATTN      1
#define B_WIDTH_BLOCK MAX_P // Attention cannot do blocks, so this value has to match the W width.



/*==============================================================================
 * Data types
 *============================================================================*/

/*
 * Data types:
 *   ASTYPE  : AXI stream word (32 bits)
 *   INTYPE  : feature / adjacency values in DDR (float when INT_QUANT = 1)
 *   INTYPES : weight values in DDR
 *   ATYPE   : quantized adjacency value
 *   FTYPE   : quantized feature value (GNN path)
 *   LTYPE   : feature value (linear path)
 *   BTYPE   : quantized GNN weight
 *   BLTYPE  : linear weight
 *   ITYPE   : accumulator type (wide, 32 bits)
 *   QTYPE*  : re-quantized result of FEA x W stored on chip (1, 2, 4, 8 bits)
 *   QLTYPE  : re-quantized linear result
 *   TTYPE   : attention computing type
 *   OUTTYPE : output values written to DDR / stream
 *   STYPE   : shift amount used for re-quantization (scale_fea)
 */
#if (SIGNED_MODE == 1)

    /*------------------------------------------------------------------------------
    * 8-bit signed mode
    *----------------------------------------------------------------------------*/

    typedef ap_axis<32, 0, 0, 0> ASTYPE; // AXI stream type.

    #if (INT_QUANT == 1)
        typedef float INTYPE; // Interface to DDR type set to float.
    #else
        typedef ap_fixed<8, 1> INTYPE;
    #endif

    typedef ap_fixed<8, 1> ATYPE;
    
    #if (INT_QUANT == 1)
        typedef float INTYPES; // Interface to DDR type set to float (weights).
    #else
        typedef ap_fixed<8, 1> INTYPES; // Interface to DDR type set to float (weights).
    #endif
    
    typedef ap_fixed<8, 1> BTYPE;
    typedef ap_fixed<8, 1> FTYPE;
    typedef ap_fixed<32, 16> DTYPE;

    #if (INT_QUANT == 1)
        typedef float OUTTYPE;
    #else
        typedef ap_fixed<32, 16> OUTTYPE;
    #endif
    
    typedef ap_fixed<32, 16> ITYPE;
    typedef ap_fixed<8, 1, AP_TRN_ZERO, AP_SAT> QTYPE;
    typedef ap_fixed<1, 1, AP_TRN_ZERO, AP_SAT> QTYPE1;
    typedef ap_fixed<2, 1, AP_TRN_ZERO, AP_SAT> QTYPE2;
    typedef ap_fixed<4, 1, AP_TRN_ZERO, AP_SAT> QTYPE4;
    typedef ap_fixed<8, 1, AP_TRN_ZERO, AP_SAT> QTYPE8;
    typedef ap_fixed<32, 16> TTYPE; // Attention computing type.
    typedef ap_int<8> STYPE;        // Scaling factor type.
    
    #define zero_point 0.0

#else

    /*--------------------------------------------------------------------------
     * 8-bit unsigned mode
     *------------------------------------------------------------------------*/

    #if (qbits == 8)
        union fp_int{
            int i;
            float f;
        };

        typedef ap_axis<32, 0, 0, 0> ASTYPE; // AXI stream type.
        
        #if (INT_QUANT == 1)
            typedef float INTYPE; // Interface to DDR type set to float.
        #else
            typedef ap_ufixed<8, 1> INTYPE;
        #endif
        
        typedef ap_ufixed<8, 1> ATYPE;
        
        #if (INT_QUANT == 1)
            typedef float INTYPES; // Interface to DDR type set to float (weights).
        #else
            typedef ap_fixed<8, 1> INTYPES; // Interface to DDR type set to float (weights).
        #endif

        typedef ap_fixed<8, 1> BTYPE;
        typedef ap_fixed<8, 1> BLTYPE;
        typedef ap_ufixed<8, 1> FTYPE;
        typedef ap_fixed<8, 1> LTYPE; // Linear operator type.
        typedef ap_fixed<32, 16> DTYPE;

        #if (INT_QUANT == 1)
            typedef float OUTTYPE;
        #else
            typedef ap_fixed<32, 16> OUTTYPE;
        #endif
        
        typedef ap_fixed<32, 16> ITYPE;
        typedef ap_fixed<8, 1, AP_TRN_ZERO, AP_SAT> QTYPE;
        typedef ap_fixed<1, 1, AP_TRN_ZERO, AP_SAT> QTYPE1;
        typedef ap_fixed<2, 1, AP_TRN_ZERO, AP_SAT> QTYPE2;
        typedef ap_fixed<4, 1, AP_TRN_ZERO, AP_SAT> QTYPE4;
        typedef ap_fixed<8, 1, AP_TRN_ZERO, AP_SAT> QTYPE8;

        typedef ap_fixed<8, 1, AP_TRN_ZERO, AP_SAT> QLTYPE;

        typedef ap_fixed<32, 16> TTYPE; // Attention computing type.
        typedef ap_int<8> STYPE;        // Scaling factor type.
        
        #define zero_point 0.0

    #endif

    /*--------------------------------------------------------------------------
     * 1-bit unsigned mode
     *------------------------------------------------------------------------*/

    #if (qbits == 1)
        union fp_int{
        int i;
        float f;
        };

        typedef ap_axis<32, 0, 0, 0> ASTYPE; // AXI stream type.
        
        #if (INT_QUANT == 1)
            typedef float INTYPE; // Interface to DDR type set to float.
        #else
            typedef ap_ufixed<8, 1> INTYPE;
        #endif
        
        typedef ap_ufixed<2, 1> ATYPE;
        
        #if (INT_QUANT == 1)
            typedef float INTYPES; // Interface to DDR type set to float (weights).
        #else
            typedef ap_fixed<8, 1> INTYPES; // Interface to DDR type set to float (weights).
        #endif
        
        typedef ap_fixed<1, 1> BTYPE;
        typedef ap_ufixed<2, 1> FTYPE;
        typedef ap_fixed<qbitsl, 1> BLTYPE;
        typedef ap_fixed<qbitsl, 1> LTYPE; // Linear operator type.
        typedef ap_fixed<32, 16> DTYPE;

        #if (INT_QUANT == 1)
            typedef float OUTTYPE;
        #else
            typedef ap_fixed<32, 16> OUTTYPE;
        #endif
        
        typedef ap_fixed<18, 16> ITYPE;
        typedef ap_fixed<1, 1, AP_TRN_ZERO, AP_SAT> QTYPE;
        typedef ap_fixed<1, 1, AP_TRN_ZERO, AP_SAT> QTYPE1;
        typedef ap_fixed<2, 1, AP_TRN_ZERO, AP_SAT> QTYPE2;
        typedef ap_fixed<4, 1, AP_TRN_ZERO, AP_SAT> QTYPE4;
        typedef ap_fixed<8, 1, AP_TRN_ZERO, AP_SAT> QTYPE8;

        typedef ap_fixed<qbitsl, 1, AP_TRN_ZERO, AP_SAT> QLTYPE;

        typedef ap_fixed<18, 16> TTYPE; // Attention computing type.
        typedef ap_int<8> STYPE;        // Scaling factor type.

        #define zero_point 0.0

    #endif

    #define FTYPE_LATENCY_ADJ 1
    #define FTYPE_LATENCY_FEA 1

#endif

/*------------------------------------------------------------------------------
 * HALF mode (old builds)
 *----------------------------------------------------------------------------*/
#ifdef HALF

    typedef half ATYPE;
    typedef half BTYPE;
    typedef half DTYPE;
    typedef half FTYPE;
    typedef half ITYPE;
    typedef half STYPE; // Scaling factor type.
    typedef half QTYPE;
    
    #define FTYPE_LATENCY_ADJ 4
    #define FTYPE_LATENCY_FEA 4
    #define frac_bits         0
#endif

/*------------------------------------------------------------------------------
 * FLOAT mode (old builds)
 *----------------------------------------------------------------------------*/

#ifdef FLOAT

typedef float ATYPE;
typedef float BTYPE;
typedef float DTYPE;
typedef float FTYPE;
typedef float ITYPE;
    #define FTYPE_LATENCY_ADJ 6
    #define FTYPE_LATENCY_FEA 6 // 200 MHz.
#endif


/*==============================================================================
 * Compute and write unit options
 *============================================================================*/

/*
 * USE_SBLOCKS:
 *   The compute unit always uses sblocks. USE_SBLOCKS controls if the write
 *   unit also uses sblocks and reads multiple FIFO channels, or reads only
 *   one FIFO channel per core. This is generally better, because it
 *   optimizes the loop that writes data to memory.
 */
#define USE_SBLOCKS 0


/*
 * SPMM_BLOCK:
 *   SPMM_BLOCK controls how many rows of the sparse matrix are processed in
 *   a single for loop.
 *
 *   In principle, only one row is processed, and then a matrix mult output
 *   is written into the C buffer memory. If only a few elements in the row
 *   are nonzero, then the overhead is significant, since the loop needs to
 *   start again for the next row.
 *
 *   The loop achieves II 1, but if the number of elements of the row is
 *   small, the flushing the pipeline and restarting the row is an overhead.
 *
 *   By grouping several rows in a single loop, it is possible to alleviate
 *   this problem and have more nonzeros to process.
 */

 /*
 * A_HEIGHT_BLOCK:
 *   A_HEIGHT_BLOCK is for software part data partitioning, due to the
 *   limitation in the Xilinx kernel sds_alloc. So A_HEIGHT_BLOCK should be
 *   A_HEIGHT divided by the number of considered blocks.
 */
#define A_HEIGHT_BLOCK 1
#define FAST_ATTENTION 1


/*
 * B_BLOCK_PARALLEL:
 *   How many rows of B are computed in parallel in the multiplication loop.
 *   For example, a couple of B rows are multiplied for A 1 row in each loop
 *   iteration. It basically reduces how the loop iterations by 2 if it is 2.
 */
#define B_BLOCK_PARALLEL 1

#define ENABLE_GEMM
#define ENABLE_SPMM

#define C_HEIGHT_BLOCK A_HEIGHT_BLOCK

typedef std::vector<int> vi;

#endif // __MATRIX_MULT_H__
