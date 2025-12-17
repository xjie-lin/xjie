/*-------------------------------------------------------------------------
 *
 * vector_simd.h
 *    Prototypes for SIMD-optimized vector operations
 *
 * Copyright (c) 2024, PostgreSQL Global Development Group
 *
 *-------------------------------------------------------------------------
 */
#ifndef VECTOR_SIMD_H
#define VECTOR_SIMD_H

extern float VectorInnerProductSIMD(int dim, float *ax, float *bx);
extern float VectorL2SquaredDistanceSIMD(int dim, float *ax, float *bx);

#endif /* VECTOR_SIMD_H */