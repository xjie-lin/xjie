/*-------------------------------------------------------------------------
 *
 * vector_simd.c
 *    SIMD-optimized versions of vector operations
 *
 * Copyright (c) 2024, PostgreSQL Global Development Group
 *
 *-------------------------------------------------------------------------
 */
#include "postgres.h"
#include "fmgr.h"
#include "utils/builtins.h"
#include "vector.h"

#ifdef __AVX2__
#include <immintrin.h>

/*
 * VectorInnerProductSIMD
 *    AVX2-optimized inner product calculation
 */
float
VectorInnerProductSIMD(int dim, float *ax, float *bx)
{
    float       sum = 0.0f;
    int         i = 0;
    
    if (dim >= 8)
    {
        __m256   sum_vec;
        __m256   a_vec;
        __m256   b_vec;
        __m128   vlow;
        __m128   vhigh;
        __m128   shuf;
        float    simd_sum;
        
        sum_vec = _mm256_setzero_ps();
        
        for (i = 0; i <= dim - 8; i += 8)
        {
            a_vec = _mm256_loadu_ps(ax + i);
            b_vec = _mm256_loadu_ps(bx + i);
            sum_vec = _mm256_fmadd_ps(a_vec, b_vec, sum_vec);
        }
        
        /* Horizontal sum of 8 floats in AVX register */
        vlow = _mm256_castps256_ps128(sum_vec);
        vhigh = _mm256_extractf128_ps(sum_vec, 1);
        vlow = _mm_add_ps(vlow, vhigh);
        shuf = _mm_movehdup_ps(vlow);
        vlow = _mm_add_ps(vlow, shuf);
        shuf = _mm_movehl_ps(shuf, vlow);
        vlow = _mm_add_ss(vlow, shuf);
        
        simd_sum = _mm_cvtss_f32(vlow);
        sum = simd_sum;
    }
    
    /* Handle remaining elements */
    for (; i < dim; i++)
    {
        sum += ax[i] * bx[i];
    }
    
    return sum;
}

/*
 * VectorL2SquaredDistanceSIMD
 *    AVX2-optimized squared L2 distance calculation
 */
float
VectorL2SquaredDistanceSIMD(int dim, float *ax, float *bx)
{
    float       sum = 0.0f;
    int         i = 0;
    
    if (dim >= 8)
    {
        __m256   sum_vec;
        __m256   a_vec;
        __m256   b_vec;
        __m256   diff_vec;
        __m256   sq_vec;
        __m128   vlow;
        __m128   vhigh;
        __m128   shuf;
        float    simd_sum;
        
        sum_vec = _mm256_setzero_ps();
        
        for (i = 0; i <= dim - 8; i += 8)
        {
            a_vec = _mm256_loadu_ps(ax + i);
            b_vec = _mm256_loadu_ps(bx + i);
            diff_vec = _mm256_sub_ps(a_vec, b_vec);
            sq_vec = _mm256_mul_ps(diff_vec, diff_vec);
            sum_vec = _mm256_add_ps(sum_vec, sq_vec);
        }
        
        /* Horizontal sum of 8 floats in AVX register */
        vlow = _mm256_castps256_ps128(sum_vec);
        vhigh = _mm256_extractf128_ps(sum_vec, 1);
        vlow = _mm_add_ps(vlow, vhigh);
        shuf = _mm_movehdup_ps(vlow);
        vlow = _mm_add_ps(vlow, shuf);
        shuf = _mm_movehl_ps(shuf, vlow);
        vlow = _mm_add_ss(vlow, shuf);
        
        simd_sum = _mm_cvtss_f32(vlow);
        sum = simd_sum;
    }
    
    /* Handle remaining elements */
    for (; i < dim; i++)
    {
        float    diff = ax[i] - bx[i];
        sum += diff * diff;
    }
    
    return sum;
}

#else /* !__AVX2__ */

/*
 * Fallback scalar versions when AVX2 is not available
 */
float
VectorInnerProductSIMD(int dim, float *ax, float *bx)
{
    float       sum = 0.0f;
    int         i;
    
    for (i = 0; i < dim; i++)
    {
        sum += ax[i] * bx[i];
    }
    
    return sum;
}

float
VectorL2SquaredDistanceSIMD(int dim, float *ax, float *bx)
{
    float       sum = 0.0f;
    int         i;
    
    for (i = 0; i < dim; i++)
    {
        float    diff = ax[i] - bx[i];
        sum += diff * diff;
    }
    
    return sum;
}

#endif /* __AVX2__ */