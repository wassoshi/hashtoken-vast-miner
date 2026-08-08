/*
LIVE RUNTIME ADAPTER SOURCE.
Derived mechanically from frozen/best_kernel.cu.
Changes:
  1) find_solution_autotune and validate_autotune_batch call KECCAK_BI_SPECIAL_FIRST_P,
     the existing generic first-round macro using __constant__ c_prev_e/o and c_fr_e/o.
  2) prefix threshold compare uses __constant__ c_target_be32[1] instead of the
     frozen literal 0x00002bdd.
No transaction, wallet, RPC, or submitter code is present in this CUDA file.
*/

extern "C" {

#include <cuda_runtime.h>
#include <stdint.h>

#define ROL32(a, n) (((a) << (n)) | ((a) >> (32 - (n))))

__device__ __forceinline__ uint32_t bswap32_cuda(uint32_t x) {
    return __byte_perm(x, 0U, 0x0123);
}

__device__ __forceinline__ uint32_t spread16_cuda(uint32_t x) {
    x &= 0x0000ffffU;
    x = (x | (x << 8)) & 0x00ff00ffU;
    x = (x | (x << 4)) & 0x0f0f0f0fU;
    x = (x | (x << 2)) & 0x33333333U;
    x = (x | (x << 1)) & 0x55555555U;
    return x;
}

__device__ __forceinline__ uint64_t spread32_cuda(uint32_t x) {
    uint64_t v = (uint64_t)x;
    v = (v | (v << 16)) & 0x0000ffff0000ffffULL;
    v = (v | (v << 8))  & 0x00ff00ff00ff00ffULL;
    v = (v | (v << 4))  & 0x0f0f0f0f0f0f0f0fULL;
    v = (v | (v << 2))  & 0x3333333333333333ULL;
    v = (v | (v << 1))  & 0x5555555555555555ULL;
    return v;
}

__device__ __forceinline__ uint64_t deinterleave64_cuda(uint32_t even_bits,
                                                         uint32_t odd_bits) {
    return spread32_cuda(even_bits) | (spread32_cuda(odd_bits) << 1);
}

__device__ __forceinline__ uint32_t lane_low_be32(uint32_t even_bits,
                                                  uint32_t odd_bits) {
    const uint32_t normal =
        spread16_cuda(even_bits) | (spread16_cuda(odd_bits) << 1);
    return bswap32_cuda(normal);
}

__device__ __forceinline__ uint32_t lane_high_be32(uint32_t even_bits,
                                                   uint32_t odd_bits) {
    const uint32_t normal =
        spread16_cuda(even_bits >> 16) |
        (spread16_cuda(odd_bits >> 16) << 1);
    return bswap32_cuda(normal);
}

/* Bit-interleaved Keccak state. Each 64-bit lane is represented by two
   32-bit words containing its even and odd bits. Keccak XOR/AND/NOT then use
   native 32-bit operations, and a 64-bit rotation maps to one or two 32-bit
   rotates. */
__constant__ uint32_t c_prev_e[4];
__constant__ uint32_t c_prev_o[4];
__constant__ uint32_t c_fr_e[5];
__constant__ uint32_t c_fr_o[5];
__constant__ uint32_t c_target_be32[8];

#define L(P,N,S) P##N##S

#define KECCAK_BI_ROUND_P(P, RCE, RCO) do { \
    const uint32_t c0e = L(P,0,e) ^ L(P,5,e) ^ L(P,10,e) ^ L(P,15,e) ^ L(P,20,e); \
    const uint32_t c0o = L(P,0,o) ^ L(P,5,o) ^ L(P,10,o) ^ L(P,15,o) ^ L(P,20,o); \
    const uint32_t c1e = L(P,1,e) ^ L(P,6,e) ^ L(P,11,e) ^ L(P,16,e) ^ L(P,21,e); \
    const uint32_t c1o = L(P,1,o) ^ L(P,6,o) ^ L(P,11,o) ^ L(P,16,o) ^ L(P,21,o); \
    const uint32_t c2e = L(P,2,e) ^ L(P,7,e) ^ L(P,12,e) ^ L(P,17,e) ^ L(P,22,e); \
    const uint32_t c2o = L(P,2,o) ^ L(P,7,o) ^ L(P,12,o) ^ L(P,17,o) ^ L(P,22,o); \
    const uint32_t c3e = L(P,3,e) ^ L(P,8,e) ^ L(P,13,e) ^ L(P,18,e) ^ L(P,23,e); \
    const uint32_t c3o = L(P,3,o) ^ L(P,8,o) ^ L(P,13,o) ^ L(P,18,o) ^ L(P,23,o); \
    const uint32_t c4e = L(P,4,e) ^ L(P,9,e) ^ L(P,14,e) ^ L(P,19,e) ^ L(P,24,e); \
    const uint32_t c4o = L(P,4,o) ^ L(P,9,o) ^ L(P,14,o) ^ L(P,19,o) ^ L(P,24,o); \
    const uint32_t d0e = c4e ^ ROL32(c1o, 1); \
    const uint32_t d0o = c4o ^ c1e; \
    const uint32_t d1e = c0e ^ ROL32(c2o, 1); \
    const uint32_t d1o = c0o ^ c2e; \
    const uint32_t d2e = c1e ^ ROL32(c3o, 1); \
    const uint32_t d2o = c1o ^ c3e; \
    const uint32_t d3e = c2e ^ ROL32(c4o, 1); \
    const uint32_t d3o = c2o ^ c4e; \
    const uint32_t d4e = c3e ^ ROL32(c0o, 1); \
    const uint32_t d4o = c3o ^ c0e; \
    L(P,0,e) ^= d0e; L(P,0,o) ^= d0o; L(P,5,e) ^= d0e; L(P,5,o) ^= d0o; L(P,10,e) ^= d0e; L(P,10,o) ^= d0o; L(P,15,e) ^= d0e; L(P,15,o) ^= d0o; L(P,20,e) ^= d0e; L(P,20,o) ^= d0o; \
    L(P,1,e) ^= d1e; L(P,1,o) ^= d1o; L(P,6,e) ^= d1e; L(P,6,o) ^= d1o; L(P,11,e) ^= d1e; L(P,11,o) ^= d1o; L(P,16,e) ^= d1e; L(P,16,o) ^= d1o; L(P,21,e) ^= d1e; L(P,21,o) ^= d1o; \
    L(P,2,e) ^= d2e; L(P,2,o) ^= d2o; L(P,7,e) ^= d2e; L(P,7,o) ^= d2o; L(P,12,e) ^= d2e; L(P,12,o) ^= d2o; L(P,17,e) ^= d2e; L(P,17,o) ^= d2o; L(P,22,e) ^= d2e; L(P,22,o) ^= d2o; \
    L(P,3,e) ^= d3e; L(P,3,o) ^= d3o; L(P,8,e) ^= d3e; L(P,8,o) ^= d3o; L(P,13,e) ^= d3e; L(P,13,o) ^= d3o; L(P,18,e) ^= d3e; L(P,18,o) ^= d3o; L(P,23,e) ^= d3e; L(P,23,o) ^= d3o; \
    L(P,4,e) ^= d4e; L(P,4,o) ^= d4o; L(P,9,e) ^= d4e; L(P,9,o) ^= d4o; L(P,14,e) ^= d4e; L(P,14,o) ^= d4o; L(P,19,e) ^= d4e; L(P,19,o) ^= d4o; L(P,24,e) ^= d4e; L(P,24,o) ^= d4o; \
    const uint32_t b0e = L(P,0,e); \
    const uint32_t b0o = L(P,0,o); \
    const uint32_t b10e = ROL32(L(P,1,o), 1); \
    const uint32_t b10o = L(P,1,e); \
    const uint32_t b20e = ROL32(L(P,2,e), 31); \
    const uint32_t b20o = ROL32(L(P,2,o), 31); \
    const uint32_t b5e = ROL32(L(P,3,e), 14); \
    const uint32_t b5o = ROL32(L(P,3,o), 14); \
    const uint32_t b15e = ROL32(L(P,4,o), 14); \
    const uint32_t b15o = ROL32(L(P,4,e), 13); \
    const uint32_t b16e = ROL32(L(P,5,e), 18); \
    const uint32_t b16o = ROL32(L(P,5,o), 18); \
    const uint32_t b1e = ROL32(L(P,6,e), 22); \
    const uint32_t b1o = ROL32(L(P,6,o), 22); \
    const uint32_t b11e = ROL32(L(P,7,e), 3); \
    const uint32_t b11o = ROL32(L(P,7,o), 3); \
    const uint32_t b21e = ROL32(L(P,8,o), 28); \
    const uint32_t b21o = ROL32(L(P,8,e), 27); \
    const uint32_t b6e = ROL32(L(P,9,e), 10); \
    const uint32_t b6o = ROL32(L(P,9,o), 10); \
    const uint32_t b7e = ROL32(L(P,10,o), 2); \
    const uint32_t b7o = ROL32(L(P,10,e), 1); \
    const uint32_t b17e = ROL32(L(P,11,e), 5); \
    const uint32_t b17o = ROL32(L(P,11,o), 5); \
    const uint32_t b2e = ROL32(L(P,12,o), 22); \
    const uint32_t b2o = ROL32(L(P,12,e), 21); \
    const uint32_t b12e = ROL32(L(P,13,o), 13); \
    const uint32_t b12o = ROL32(L(P,13,e), 12); \
    const uint32_t b22e = ROL32(L(P,14,o), 20); \
    const uint32_t b22o = ROL32(L(P,14,e), 19); \
    const uint32_t b23e = ROL32(L(P,15,o), 21); \
    const uint32_t b23o = ROL32(L(P,15,e), 20); \
    const uint32_t b8e = ROL32(L(P,16,o), 23); \
    const uint32_t b8o = ROL32(L(P,16,e), 22); \
    const uint32_t b18e = ROL32(L(P,17,o), 8); \
    const uint32_t b18o = ROL32(L(P,17,e), 7); \
    const uint32_t b3e = ROL32(L(P,18,o), 11); \
    const uint32_t b3o = ROL32(L(P,18,e), 10); \
    const uint32_t b13e = ROL32(L(P,19,e), 4); \
    const uint32_t b13o = ROL32(L(P,19,o), 4); \
    const uint32_t b14e = ROL32(L(P,20,e), 9); \
    const uint32_t b14o = ROL32(L(P,20,o), 9); \
    const uint32_t b24e = ROL32(L(P,21,e), 1); \
    const uint32_t b24o = ROL32(L(P,21,o), 1); \
    const uint32_t b9e = ROL32(L(P,22,o), 31); \
    const uint32_t b9o = ROL32(L(P,22,e), 30); \
    const uint32_t b19e = ROL32(L(P,23,e), 28); \
    const uint32_t b19o = ROL32(L(P,23,o), 28); \
    const uint32_t b4e = ROL32(L(P,24,e), 7); \
    const uint32_t b4o = ROL32(L(P,24,o), 7); \
    L(P,0,e) = b0e ^ ((~b1e) & b2e); \
    L(P,0,o) = b0o ^ ((~b1o) & b2o); \
    L(P,1,e) = b1e ^ ((~b2e) & b3e); \
    L(P,1,o) = b1o ^ ((~b2o) & b3o); \
    L(P,2,e) = b2e ^ ((~b3e) & b4e); \
    L(P,2,o) = b2o ^ ((~b3o) & b4o); \
    L(P,3,e) = b3e ^ ((~b4e) & b0e); \
    L(P,3,o) = b3o ^ ((~b4o) & b0o); \
    L(P,4,e) = b4e ^ ((~b0e) & b1e); \
    L(P,4,o) = b4o ^ ((~b0o) & b1o); \
    L(P,5,e) = b5e ^ ((~b6e) & b7e); \
    L(P,5,o) = b5o ^ ((~b6o) & b7o); \
    L(P,6,e) = b6e ^ ((~b7e) & b8e); \
    L(P,6,o) = b6o ^ ((~b7o) & b8o); \
    L(P,7,e) = b7e ^ ((~b8e) & b9e); \
    L(P,7,o) = b7o ^ ((~b8o) & b9o); \
    L(P,8,e) = b8e ^ ((~b9e) & b5e); \
    L(P,8,o) = b8o ^ ((~b9o) & b5o); \
    L(P,9,e) = b9e ^ ((~b5e) & b6e); \
    L(P,9,o) = b9o ^ ((~b5o) & b6o); \
    L(P,10,e) = b10e ^ ((~b11e) & b12e); \
    L(P,10,o) = b10o ^ ((~b11o) & b12o); \
    L(P,11,e) = b11e ^ ((~b12e) & b13e); \
    L(P,11,o) = b11o ^ ((~b12o) & b13o); \
    L(P,12,e) = b12e ^ ((~b13e) & b14e); \
    L(P,12,o) = b12o ^ ((~b13o) & b14o); \
    L(P,13,e) = b13e ^ ((~b14e) & b10e); \
    L(P,13,o) = b13o ^ ((~b14o) & b10o); \
    L(P,14,e) = b14e ^ ((~b10e) & b11e); \
    L(P,14,o) = b14o ^ ((~b10o) & b11o); \
    L(P,15,e) = b15e ^ ((~b16e) & b17e); \
    L(P,15,o) = b15o ^ ((~b16o) & b17o); \
    L(P,16,e) = b16e ^ ((~b17e) & b18e); \
    L(P,16,o) = b16o ^ ((~b17o) & b18o); \
    L(P,17,e) = b17e ^ ((~b18e) & b19e); \
    L(P,17,o) = b17o ^ ((~b18o) & b19o); \
    L(P,18,e) = b18e ^ ((~b19e) & b15e); \
    L(P,18,o) = b18o ^ ((~b19o) & b15o); \
    L(P,19,e) = b19e ^ ((~b15e) & b16e); \
    L(P,19,o) = b19o ^ ((~b15o) & b16o); \
    L(P,20,e) = b20e ^ ((~b21e) & b22e); \
    L(P,20,o) = b20o ^ ((~b21o) & b22o); \
    L(P,21,e) = b21e ^ ((~b22e) & b23e); \
    L(P,21,o) = b21o ^ ((~b22o) & b23o); \
    L(P,22,e) = b22e ^ ((~b23e) & b24e); \
    L(P,22,o) = b22o ^ ((~b23o) & b24o); \
    L(P,23,e) = b23e ^ ((~b24e) & b20e); \
    L(P,23,o) = b23o ^ ((~b24o) & b20o); \
    L(P,24,e) = b24e ^ ((~b20e) & b21e); \
    L(P,24,o) = b24o ^ ((~b20o) & b21o); \
    L(P,0,e) ^= (uint32_t)(RCE); L(P,0,o) ^= (uint32_t)(RCO); \
} while (0)


/* V26 streams rho/pi and chi one output row at a time.
   The original round keeps all 25 rho/pi lanes (50 uint32 values) live before
   chi. This version preserves only the overwritten source lanes required by
   later rows. The fixed row order 0,1,2,3,4 has a six-lane preservation peak. */
#define KECCAK_BI_ROUND_STREAM_P(P, RCE, RCO) do { \
    const uint32_t c0e = L(P,0,e) ^ L(P,5,e) ^ L(P,10,e) ^ L(P,15,e) ^ L(P,20,e); \
    const uint32_t c0o = L(P,0,o) ^ L(P,5,o) ^ L(P,10,o) ^ L(P,15,o) ^ L(P,20,o); \
    const uint32_t c1e = L(P,1,e) ^ L(P,6,e) ^ L(P,11,e) ^ L(P,16,e) ^ L(P,21,e); \
    const uint32_t c1o = L(P,1,o) ^ L(P,6,o) ^ L(P,11,o) ^ L(P,16,o) ^ L(P,21,o); \
    const uint32_t c2e = L(P,2,e) ^ L(P,7,e) ^ L(P,12,e) ^ L(P,17,e) ^ L(P,22,e); \
    const uint32_t c2o = L(P,2,o) ^ L(P,7,o) ^ L(P,12,o) ^ L(P,17,o) ^ L(P,22,o); \
    const uint32_t c3e = L(P,3,e) ^ L(P,8,e) ^ L(P,13,e) ^ L(P,18,e) ^ L(P,23,e); \
    const uint32_t c3o = L(P,3,o) ^ L(P,8,o) ^ L(P,13,o) ^ L(P,18,o) ^ L(P,23,o); \
    const uint32_t c4e = L(P,4,e) ^ L(P,9,e) ^ L(P,14,e) ^ L(P,19,e) ^ L(P,24,e); \
    const uint32_t c4o = L(P,4,o) ^ L(P,9,o) ^ L(P,14,o) ^ L(P,19,o) ^ L(P,24,o); \
    const uint32_t d0e = c4e ^ ROL32(c1o, 1); \
    const uint32_t d0o = c4o ^ c1e; \
    const uint32_t d1e = c0e ^ ROL32(c2o, 1); \
    const uint32_t d1o = c0o ^ c2e; \
    const uint32_t d2e = c1e ^ ROL32(c3o, 1); \
    const uint32_t d2o = c1o ^ c3e; \
    const uint32_t d3e = c2e ^ ROL32(c4o, 1); \
    const uint32_t d3o = c2o ^ c4e; \
    const uint32_t d4e = c3e ^ ROL32(c0o, 1); \
    const uint32_t d4o = c3o ^ c0e; \
    L(P,0,e) ^= d0e; L(P,0,o) ^= d0o; L(P,5,e) ^= d0e; L(P,5,o) ^= d0o; L(P,10,e) ^= d0e; L(P,10,o) ^= d0o; L(P,15,e) ^= d0e; L(P,15,o) ^= d0o; L(P,20,e) ^= d0e; L(P,20,o) ^= d0o; \
    L(P,1,e) ^= d1e; L(P,1,o) ^= d1o; L(P,6,e) ^= d1e; L(P,6,o) ^= d1o; L(P,11,e) ^= d1e; L(P,11,o) ^= d1o; L(P,16,e) ^= d1e; L(P,16,o) ^= d1o; L(P,21,e) ^= d1e; L(P,21,o) ^= d1o; \
    L(P,2,e) ^= d2e; L(P,2,o) ^= d2o; L(P,7,e) ^= d2e; L(P,7,o) ^= d2o; L(P,12,e) ^= d2e; L(P,12,o) ^= d2o; L(P,17,e) ^= d2e; L(P,17,o) ^= d2o; L(P,22,e) ^= d2e; L(P,22,o) ^= d2o; \
    L(P,3,e) ^= d3e; L(P,3,o) ^= d3o; L(P,8,e) ^= d3e; L(P,8,o) ^= d3o; L(P,13,e) ^= d3e; L(P,13,o) ^= d3o; L(P,18,e) ^= d3e; L(P,18,o) ^= d3o; L(P,23,e) ^= d3e; L(P,23,o) ^= d3o; \
    L(P,4,e) ^= d4e; L(P,4,o) ^= d4o; L(P,9,e) ^= d4e; L(P,9,o) ^= d4o; L(P,14,e) ^= d4e; L(P,14,o) ^= d4o; L(P,19,e) ^= d4e; L(P,19,o) ^= d4o; L(P,24,e) ^= d4e; L(P,24,o) ^= d4o; \
    const uint32_t s1e = L(P,1,e); const uint32_t s1o = L(P,1,o); \
    const uint32_t s2e = L(P,2,e); const uint32_t s2o = L(P,2,o); \
    const uint32_t s3e = L(P,3,e); const uint32_t s3o = L(P,3,o); \
    const uint32_t s4e = L(P,4,e); const uint32_t s4o = L(P,4,o); \
    { \
        const uint32_t b0e = L(P,0,e); \
        const uint32_t b0o = L(P,0,o); \
        const uint32_t b1e = ROL32(L(P,6,e), 22); \
        const uint32_t b1o = ROL32(L(P,6,o), 22); \
        const uint32_t b2e = ROL32(L(P,12,o), 22); \
        const uint32_t b2o = ROL32(L(P,12,e), 21); \
        const uint32_t b3e = ROL32(L(P,18,o), 11); \
        const uint32_t b3o = ROL32(L(P,18,e), 10); \
        const uint32_t b4e = ROL32(L(P,24,e), 7); \
        const uint32_t b4o = ROL32(L(P,24,o), 7); \
        L(P,0,e) = b0e ^ ((~b1e) & b2e) ^ (uint32_t)(RCE); \
        L(P,0,o) = b0o ^ ((~b1o) & b2o) ^ (uint32_t)(RCO); \
        L(P,1,e) = b1e ^ ((~b2e) & b3e); \
        L(P,1,o) = b1o ^ ((~b2o) & b3o); \
        L(P,2,e) = b2e ^ ((~b3e) & b4e); \
        L(P,2,o) = b2o ^ ((~b3o) & b4o); \
        L(P,3,e) = b3e ^ ((~b4e) & b0e); \
        L(P,3,o) = b3o ^ ((~b4o) & b0o); \
        L(P,4,e) = b4e ^ ((~b0e) & b1e); \
        L(P,4,o) = b4o ^ ((~b0o) & b1o); \
    } \
    const uint32_t s5e = L(P,5,e); const uint32_t s5o = L(P,5,o); \
    const uint32_t s7e = L(P,7,e); const uint32_t s7o = L(P,7,o); \
    const uint32_t s8e = L(P,8,e); const uint32_t s8o = L(P,8,o); \
    { \
        const uint32_t b5e = ROL32(s3e, 14); \
        const uint32_t b5o = ROL32(s3o, 14); \
        const uint32_t b6e = ROL32(L(P,9,e), 10); \
        const uint32_t b6o = ROL32(L(P,9,o), 10); \
        const uint32_t b7e = ROL32(L(P,10,o), 2); \
        const uint32_t b7o = ROL32(L(P,10,e), 1); \
        const uint32_t b8e = ROL32(L(P,16,o), 23); \
        const uint32_t b8o = ROL32(L(P,16,e), 22); \
        const uint32_t b9e = ROL32(L(P,22,o), 31); \
        const uint32_t b9o = ROL32(L(P,22,e), 30); \
        L(P,5,e) = b5e ^ ((~b6e) & b7e); \
        L(P,5,o) = b5o ^ ((~b6o) & b7o); \
        L(P,6,e) = b6e ^ ((~b7e) & b8e); \
        L(P,6,o) = b6o ^ ((~b7o) & b8o); \
        L(P,7,e) = b7e ^ ((~b8e) & b9e); \
        L(P,7,o) = b7o ^ ((~b8o) & b9o); \
        L(P,8,e) = b8e ^ ((~b9e) & b5e); \
        L(P,8,o) = b8o ^ ((~b9o) & b5o); \
        L(P,9,e) = b9e ^ ((~b5e) & b6e); \
        L(P,9,o) = b9o ^ ((~b5o) & b6o); \
    } \
    const uint32_t s11e = L(P,11,e); const uint32_t s11o = L(P,11,o); \
    const uint32_t s14e = L(P,14,e); const uint32_t s14o = L(P,14,o); \
    { \
        const uint32_t b10e = ROL32(s1o, 1); \
        const uint32_t b10o = s1e; \
        const uint32_t b11e = ROL32(s7e, 3); \
        const uint32_t b11o = ROL32(s7o, 3); \
        const uint32_t b12e = ROL32(L(P,13,o), 13); \
        const uint32_t b12o = ROL32(L(P,13,e), 12); \
        const uint32_t b13e = ROL32(L(P,19,e), 4); \
        const uint32_t b13o = ROL32(L(P,19,o), 4); \
        const uint32_t b14e = ROL32(L(P,20,e), 9); \
        const uint32_t b14o = ROL32(L(P,20,o), 9); \
        L(P,10,e) = b10e ^ ((~b11e) & b12e); \
        L(P,10,o) = b10o ^ ((~b11o) & b12o); \
        L(P,11,e) = b11e ^ ((~b12e) & b13e); \
        L(P,11,o) = b11o ^ ((~b12o) & b13o); \
        L(P,12,e) = b12e ^ ((~b13e) & b14e); \
        L(P,12,o) = b12o ^ ((~b13o) & b14o); \
        L(P,13,e) = b13e ^ ((~b14e) & b10e); \
        L(P,13,o) = b13o ^ ((~b14o) & b10o); \
        L(P,14,e) = b14e ^ ((~b10e) & b11e); \
        L(P,14,o) = b14o ^ ((~b10o) & b11o); \
    } \
    const uint32_t s15e = L(P,15,e); const uint32_t s15o = L(P,15,o); \
    { \
        const uint32_t b15e = ROL32(s4o, 14); \
        const uint32_t b15o = ROL32(s4e, 13); \
        const uint32_t b16e = ROL32(s5e, 18); \
        const uint32_t b16o = ROL32(s5o, 18); \
        const uint32_t b17e = ROL32(s11e, 5); \
        const uint32_t b17o = ROL32(s11o, 5); \
        const uint32_t b18e = ROL32(L(P,17,o), 8); \
        const uint32_t b18o = ROL32(L(P,17,e), 7); \
        const uint32_t b19e = ROL32(L(P,23,e), 28); \
        const uint32_t b19o = ROL32(L(P,23,o), 28); \
        L(P,15,e) = b15e ^ ((~b16e) & b17e); \
        L(P,15,o) = b15o ^ ((~b16o) & b17o); \
        L(P,16,e) = b16e ^ ((~b17e) & b18e); \
        L(P,16,o) = b16o ^ ((~b17o) & b18o); \
        L(P,17,e) = b17e ^ ((~b18e) & b19e); \
        L(P,17,o) = b17o ^ ((~b18o) & b19o); \
        L(P,18,e) = b18e ^ ((~b19e) & b15e); \
        L(P,18,o) = b18o ^ ((~b19o) & b15o); \
        L(P,19,e) = b19e ^ ((~b15e) & b16e); \
        L(P,19,o) = b19o ^ ((~b15o) & b16o); \
    } \
    { \
        const uint32_t b20e = ROL32(s2e, 31); \
        const uint32_t b20o = ROL32(s2o, 31); \
        const uint32_t b21e = ROL32(s8o, 28); \
        const uint32_t b21o = ROL32(s8e, 27); \
        const uint32_t b22e = ROL32(s14o, 20); \
        const uint32_t b22o = ROL32(s14e, 19); \
        const uint32_t b23e = ROL32(s15o, 21); \
        const uint32_t b23o = ROL32(s15e, 20); \
        const uint32_t b24e = ROL32(L(P,21,e), 1); \
        const uint32_t b24o = ROL32(L(P,21,o), 1); \
        L(P,20,e) = b20e ^ ((~b21e) & b22e); \
        L(P,20,o) = b20o ^ ((~b21o) & b22o); \
        L(P,21,e) = b21e ^ ((~b22e) & b23e); \
        L(P,21,o) = b21o ^ ((~b22o) & b23o); \
        L(P,22,e) = b22e ^ ((~b23e) & b24e); \
        L(P,22,o) = b22o ^ ((~b23o) & b24o); \
        L(P,23,e) = b23e ^ ((~b24e) & b20e); \
        L(P,23,o) = b23o ^ ((~b24o) & b20o); \
        L(P,24,e) = b24e ^ ((~b20e) & b21e); \
        L(P,24,o) = b24o ^ ((~b20o) & b21o); \
    } \
} while (0)




/* V10 retains the V9 specialized first round for the fixed 64-byte HTK message. Only message
   lanes 0 and 1 vary per candidate. The host precomputes five sparse-theta
   constants from the four previous-hash lanes and legacy-Keccak padding. */
#define KECCAK_BI_SPECIAL_FIRST_P(P, XE, XO, YE, YO) \
    const uint32_t L(P,d0,e) = ROL32((YO), 1) ^ c_fr_e[0]; \
    const uint32_t L(P,d0,o) = (YE) ^ c_fr_o[0]; \
    const uint32_t L(P,d1,e) = (XE) ^ c_fr_e[1]; \
    const uint32_t L(P,d1,o) = (XO) ^ c_fr_o[1]; \
    const uint32_t L(P,d2,e) = (YE) ^ c_fr_e[2]; \
    const uint32_t L(P,d2,o) = (YO) ^ c_fr_o[2]; \
    const uint32_t L(P,d3,e) = c_fr_e[3]; \
    const uint32_t L(P,d3,o) = c_fr_o[3]; \
    const uint32_t L(P,d4,e) = ROL32((XO), 1) ^ c_fr_e[4]; \
    const uint32_t L(P,d4,o) = (XE) ^ c_fr_o[4]; \
    const uint32_t L(P,b0,e) = (XE) ^ L(P,d0,e); \
    const uint32_t L(P,b0,o) = (XO) ^ L(P,d0,o); \
    const uint32_t L(P,b10,e) = ROL32((YO) ^ L(P,d1,o), 1); \
    const uint32_t L(P,b10,o) = (YE) ^ L(P,d1,e); \
    const uint32_t L(P,b20,e) = ROL32(L(P,d2,e), 31); \
    const uint32_t L(P,b20,o) = ROL32(L(P,d2,o), 31); \
    const uint32_t L(P,b5,e) = ROL32(L(P,d3,e), 14); \
    const uint32_t L(P,b5,o) = ROL32(L(P,d3,o), 14); \
    const uint32_t L(P,b15,e) = ROL32(c_prev_o[0] ^ L(P,d4,o), 14); \
    const uint32_t L(P,b15,o) = ROL32(c_prev_e[0] ^ L(P,d4,e), 13); \
    const uint32_t L(P,b16,e) = ROL32(c_prev_e[1] ^ L(P,d0,e), 18); \
    const uint32_t L(P,b16,o) = ROL32(c_prev_o[1] ^ L(P,d0,o), 18); \
    const uint32_t L(P,b1,e) = ROL32(c_prev_e[2] ^ L(P,d1,e), 22); \
    const uint32_t L(P,b1,o) = ROL32(c_prev_o[2] ^ L(P,d1,o), 22); \
    const uint32_t L(P,b11,e) = ROL32(c_prev_e[3] ^ L(P,d2,e), 3); \
    const uint32_t L(P,b11,o) = ROL32(c_prev_o[3] ^ L(P,d2,o), 3); \
    const uint32_t L(P,b21,e) = ROL32(L(P,d3,o), 28); \
    const uint32_t L(P,b21,o) = ROL32(1U ^ L(P,d3,e), 27); \
    const uint32_t L(P,b6,e) = ROL32(L(P,d4,e), 10); \
    const uint32_t L(P,b6,o) = ROL32(L(P,d4,o), 10); \
    const uint32_t L(P,b7,e) = ROL32(L(P,d0,o), 2); \
    const uint32_t L(P,b7,o) = ROL32(L(P,d0,e), 1); \
    const uint32_t L(P,b17,e) = ROL32(L(P,d1,e), 5); \
    const uint32_t L(P,b17,o) = ROL32(L(P,d1,o), 5); \
    const uint32_t L(P,b2,e) = ROL32(L(P,d2,o), 22); \
    const uint32_t L(P,b2,o) = ROL32(L(P,d2,e), 21); \
    const uint32_t L(P,b12,e) = ROL32(L(P,d3,o), 13); \
    const uint32_t L(P,b12,o) = ROL32(L(P,d3,e), 12); \
    const uint32_t L(P,b22,e) = ROL32(L(P,d4,o), 20); \
    const uint32_t L(P,b22,o) = ROL32(L(P,d4,e), 19); \
    const uint32_t L(P,b23,e) = ROL32(L(P,d0,o), 21); \
    const uint32_t L(P,b23,o) = ROL32(L(P,d0,e), 20); \
    const uint32_t L(P,b8,e) = ROL32(0x80000000U ^ L(P,d1,o), 23); \
    const uint32_t L(P,b8,o) = ROL32(L(P,d1,e), 22); \
    const uint32_t L(P,b18,e) = ROL32(L(P,d2,o), 8); \
    const uint32_t L(P,b18,o) = ROL32(L(P,d2,e), 7); \
    const uint32_t L(P,b3,e) = ROL32(L(P,d3,o), 11); \
    const uint32_t L(P,b3,o) = ROL32(L(P,d3,e), 10); \
    const uint32_t L(P,b13,e) = ROL32(L(P,d4,e), 4); \
    const uint32_t L(P,b13,o) = ROL32(L(P,d4,o), 4); \
    const uint32_t L(P,b14,e) = ROL32(L(P,d0,e), 9); \
    const uint32_t L(P,b14,o) = ROL32(L(P,d0,o), 9); \
    const uint32_t L(P,b24,e) = ROL32(L(P,d1,e), 1); \
    const uint32_t L(P,b24,o) = ROL32(L(P,d1,o), 1); \
    const uint32_t L(P,b9,e) = ROL32(L(P,d2,o), 31); \
    const uint32_t L(P,b9,o) = ROL32(L(P,d2,e), 30); \
    const uint32_t L(P,b19,e) = ROL32(L(P,d3,e), 28); \
    const uint32_t L(P,b19,o) = ROL32(L(P,d3,o), 28); \
    const uint32_t L(P,b4,e) = ROL32(L(P,d4,e), 7); \
    const uint32_t L(P,b4,o) = ROL32(L(P,d4,o), 7); \
    uint32_t L(P,0,e) = L(P,b0,e) ^ ((~L(P,b1,e)) & L(P,b2,e)) ^ 1U; \
    uint32_t L(P,0,o) = L(P,b0,o) ^ ((~L(P,b1,o)) & L(P,b2,o)); \
    uint32_t L(P,1,e) = L(P,b1,e) ^ ((~L(P,b2,e)) & L(P,b3,e)); \
    uint32_t L(P,1,o) = L(P,b1,o) ^ ((~L(P,b2,o)) & L(P,b3,o)); \
    uint32_t L(P,2,e) = L(P,b2,e) ^ ((~L(P,b3,e)) & L(P,b4,e)); \
    uint32_t L(P,2,o) = L(P,b2,o) ^ ((~L(P,b3,o)) & L(P,b4,o)); \
    uint32_t L(P,3,e) = L(P,b3,e) ^ ((~L(P,b4,e)) & L(P,b0,e)); \
    uint32_t L(P,3,o) = L(P,b3,o) ^ ((~L(P,b4,o)) & L(P,b0,o)); \
    uint32_t L(P,4,e) = L(P,b4,e) ^ ((~L(P,b0,e)) & L(P,b1,e)); \
    uint32_t L(P,4,o) = L(P,b4,o) ^ ((~L(P,b0,o)) & L(P,b1,o)); \
    uint32_t L(P,5,e) = L(P,b5,e) ^ ((~L(P,b6,e)) & L(P,b7,e)); \
    uint32_t L(P,5,o) = L(P,b5,o) ^ ((~L(P,b6,o)) & L(P,b7,o)); \
    uint32_t L(P,6,e) = L(P,b6,e) ^ ((~L(P,b7,e)) & L(P,b8,e)); \
    uint32_t L(P,6,o) = L(P,b6,o) ^ ((~L(P,b7,o)) & L(P,b8,o)); \
    uint32_t L(P,7,e) = L(P,b7,e) ^ ((~L(P,b8,e)) & L(P,b9,e)); \
    uint32_t L(P,7,o) = L(P,b7,o) ^ ((~L(P,b8,o)) & L(P,b9,o)); \
    uint32_t L(P,8,e) = L(P,b8,e) ^ ((~L(P,b9,e)) & L(P,b5,e)); \
    uint32_t L(P,8,o) = L(P,b8,o) ^ ((~L(P,b9,o)) & L(P,b5,o)); \
    uint32_t L(P,9,e) = L(P,b9,e) ^ ((~L(P,b5,e)) & L(P,b6,e)); \
    uint32_t L(P,9,o) = L(P,b9,o) ^ ((~L(P,b5,o)) & L(P,b6,o)); \
    uint32_t L(P,10,e) = L(P,b10,e) ^ ((~L(P,b11,e)) & L(P,b12,e)); \
    uint32_t L(P,10,o) = L(P,b10,o) ^ ((~L(P,b11,o)) & L(P,b12,o)); \
    uint32_t L(P,11,e) = L(P,b11,e) ^ ((~L(P,b12,e)) & L(P,b13,e)); \
    uint32_t L(P,11,o) = L(P,b11,o) ^ ((~L(P,b12,o)) & L(P,b13,o)); \
    uint32_t L(P,12,e) = L(P,b12,e) ^ ((~L(P,b13,e)) & L(P,b14,e)); \
    uint32_t L(P,12,o) = L(P,b12,o) ^ ((~L(P,b13,o)) & L(P,b14,o)); \
    uint32_t L(P,13,e) = L(P,b13,e) ^ ((~L(P,b14,e)) & L(P,b10,e)); \
    uint32_t L(P,13,o) = L(P,b13,o) ^ ((~L(P,b14,o)) & L(P,b10,o)); \
    uint32_t L(P,14,e) = L(P,b14,e) ^ ((~L(P,b10,e)) & L(P,b11,e)); \
    uint32_t L(P,14,o) = L(P,b14,o) ^ ((~L(P,b10,o)) & L(P,b11,o)); \
    uint32_t L(P,15,e) = L(P,b15,e) ^ ((~L(P,b16,e)) & L(P,b17,e)); \
    uint32_t L(P,15,o) = L(P,b15,o) ^ ((~L(P,b16,o)) & L(P,b17,o)); \
    uint32_t L(P,16,e) = L(P,b16,e) ^ ((~L(P,b17,e)) & L(P,b18,e)); \
    uint32_t L(P,16,o) = L(P,b16,o) ^ ((~L(P,b17,o)) & L(P,b18,o)); \
    uint32_t L(P,17,e) = L(P,b17,e) ^ ((~L(P,b18,e)) & L(P,b19,e)); \
    uint32_t L(P,17,o) = L(P,b17,o) ^ ((~L(P,b18,o)) & L(P,b19,o)); \
    uint32_t L(P,18,e) = L(P,b18,e) ^ ((~L(P,b19,e)) & L(P,b15,e)); \
    uint32_t L(P,18,o) = L(P,b18,o) ^ ((~L(P,b19,o)) & L(P,b15,o)); \
    uint32_t L(P,19,e) = L(P,b19,e) ^ ((~L(P,b15,e)) & L(P,b16,e)); \
    uint32_t L(P,19,o) = L(P,b19,o) ^ ((~L(P,b15,o)) & L(P,b16,o)); \
    uint32_t L(P,20,e) = L(P,b20,e) ^ ((~L(P,b21,e)) & L(P,b22,e)); \
    uint32_t L(P,20,o) = L(P,b20,o) ^ ((~L(P,b21,o)) & L(P,b22,o)); \
    uint32_t L(P,21,e) = L(P,b21,e) ^ ((~L(P,b22,e)) & L(P,b23,e)); \
    uint32_t L(P,21,o) = L(P,b21,o) ^ ((~L(P,b22,o)) & L(P,b23,o)); \
    uint32_t L(P,22,e) = L(P,b22,e) ^ ((~L(P,b23,e)) & L(P,b24,e)); \
    uint32_t L(P,22,o) = L(P,b22,o) ^ ((~L(P,b23,o)) & L(P,b24,o)); \
    uint32_t L(P,23,e) = L(P,b23,e) ^ ((~L(P,b24,e)) & L(P,b20,e)); \
    uint32_t L(P,23,o) = L(P,b23,o) ^ ((~L(P,b24,o)) & L(P,b20,o)); \
    uint32_t L(P,24,e) = L(P,b24,e) ^ ((~L(P,b20,e)) & L(P,b21,e)); \
    uint32_t L(P,24,o) = L(P,b24,o) ^ ((~L(P,b20,o)) & L(P,b21,o));


/* V18 frozen job specialization.
   Ethereum block: 25647890
   prev_hash: 0xdc21f5e42b5c034f509404cc3a27ae8e9716cfb89b3d85feec83fd4de7da7bf4
   max_value: 0x0000000000002bdd38d2f7589775035e0f85fba9c0a7546087483db4674cdce2

   This macro is valid ONLY for that exact prev_hash. It replaces every
   c_prev/c_fr constant-memory reference in the specialized first round with
   compile-time literals. */
#define KECCAK_BI_SPECIAL_FIRST_JOB_P(P, XE, XO, YE, YO) \
    const uint32_t L(P,d0,e) = ROL32((YO), 1) ^ 0x4136792cU; \
    const uint32_t L(P,d0,o) = (YE) ^ 0xd252872dU; \
    const uint32_t L(P,d1,e) = (XE) ^ 0xad4eff51U; \
    const uint32_t L(P,d1,o) = (XO) ^ 0x529c1f9aU; \
    const uint32_t L(P,d2,e) = (YE) ^ 0xe3754b67U; \
    const uint32_t L(P,d2,o) = (YO) ^ 0x786beb18U; \
    const uint32_t L(P,d3,e) = 0x8f84278eU; \
    const uint32_t L(P,d3,o) = 0x765c8180U; \
    const uint32_t L(P,d4,e) = ROL32((XO), 1) ^ 0x7eaf4100U; \
    const uint32_t L(P,d4,o) = (XE) ^ 0x2234a26cU; \
    const uint32_t L(P,b0,e) = (XE) ^ L(P,d0,e); \
    const uint32_t L(P,b0,o) = (XO) ^ L(P,d0,o); \
    const uint32_t L(P,b10,e) = ROL32((YO) ^ L(P,d1,o), 1); \
    const uint32_t L(P,b10,o) = (YE) ^ L(P,d1,e); \
    const uint32_t L(P,b20,e) = ROL32(L(P,d2,e), 31); \
    const uint32_t L(P,b20,o) = ROL32(L(P,d2,o), 31); \
    const uint32_t L(P,b5,e) = ROL32(L(P,d3,e), 14); \
    const uint32_t L(P,b5,o) = ROL32(L(P,d3,o), 14); \
    const uint32_t L(P,b15,e) = ROL32(0x3127cc4aU ^ L(P,d4,o), 14); \
    const uint32_t L(P,b15,o) = ROL32(0xb1e1af1eU ^ L(P,d4,e), 13); \
    const uint32_t L(P,b16,e) = ROL32(0x2234a26cU ^ L(P,d0,e), 18); \
    const uint32_t L(P,b16,o) = ROL32(0xbf57a080U ^ L(P,d0,o), 18); \
    const uint32_t L(P,b1,e) = ROL32(0xe3754b67U ^ L(P,d1,e), 22); \
    const uint32_t L(P,b1,o) = ROL32(0xf86beb19U ^ L(P,d1,o), 22); \
    const uint32_t L(P,b11,e) = ROL32(0xedcbbf1aU ^ L(P,d2,e), 3); \
    const uint32_t L(P,b11,o) = ROL32(0xc7bd2e9eU ^ L(P,d2,o), 3); \
    const uint32_t L(P,b21,e) = ROL32(L(P,d3,o), 28); \
    const uint32_t L(P,b21,o) = ROL32(1U ^ L(P,d3,e), 27); \
    const uint32_t L(P,b6,e) = ROL32(L(P,d4,e), 10); \
    const uint32_t L(P,b6,o) = ROL32(L(P,d4,o), 10); \
    const uint32_t L(P,b7,e) = ROL32(L(P,d0,o), 2); \
    const uint32_t L(P,b7,o) = ROL32(L(P,d0,e), 1); \
    const uint32_t L(P,b17,e) = ROL32(L(P,d1,e), 5); \
    const uint32_t L(P,b17,o) = ROL32(L(P,d1,o), 5); \
    const uint32_t L(P,b2,e) = ROL32(L(P,d2,o), 22); \
    const uint32_t L(P,b2,o) = ROL32(L(P,d2,e), 21); \
    const uint32_t L(P,b12,e) = ROL32(L(P,d3,o), 13); \
    const uint32_t L(P,b12,o) = ROL32(L(P,d3,e), 12); \
    const uint32_t L(P,b22,e) = ROL32(L(P,d4,o), 20); \
    const uint32_t L(P,b22,o) = ROL32(L(P,d4,e), 19); \
    const uint32_t L(P,b23,e) = ROL32(L(P,d0,o), 21); \
    const uint32_t L(P,b23,o) = ROL32(L(P,d0,e), 20); \
    const uint32_t L(P,b8,e) = ROL32(0x80000000U ^ L(P,d1,o), 23); \
    const uint32_t L(P,b8,o) = ROL32(L(P,d1,e), 22); \
    const uint32_t L(P,b18,e) = ROL32(L(P,d2,o), 8); \
    const uint32_t L(P,b18,o) = ROL32(L(P,d2,e), 7); \
    const uint32_t L(P,b3,e) = ROL32(L(P,d3,o), 11); \
    const uint32_t L(P,b3,o) = ROL32(L(P,d3,e), 10); \
    const uint32_t L(P,b13,e) = ROL32(L(P,d4,e), 4); \
    const uint32_t L(P,b13,o) = ROL32(L(P,d4,o), 4); \
    const uint32_t L(P,b14,e) = ROL32(L(P,d0,e), 9); \
    const uint32_t L(P,b14,o) = ROL32(L(P,d0,o), 9); \
    const uint32_t L(P,b24,e) = ROL32(L(P,d1,e), 1); \
    const uint32_t L(P,b24,o) = ROL32(L(P,d1,o), 1); \
    const uint32_t L(P,b9,e) = ROL32(L(P,d2,o), 31); \
    const uint32_t L(P,b9,o) = ROL32(L(P,d2,e), 30); \
    const uint32_t L(P,b19,e) = ROL32(L(P,d3,e), 28); \
    const uint32_t L(P,b19,o) = ROL32(L(P,d3,o), 28); \
    const uint32_t L(P,b4,e) = ROL32(L(P,d4,e), 7); \
    const uint32_t L(P,b4,o) = ROL32(L(P,d4,o), 7); \
    uint32_t L(P,0,e) = L(P,b0,e) ^ ((~L(P,b1,e)) & L(P,b2,e)) ^ 1U; \
    uint32_t L(P,0,o) = L(P,b0,o) ^ ((~L(P,b1,o)) & L(P,b2,o)); \
    uint32_t L(P,1,e) = L(P,b1,e) ^ ((~L(P,b2,e)) & L(P,b3,e)); \
    uint32_t L(P,1,o) = L(P,b1,o) ^ ((~L(P,b2,o)) & L(P,b3,o)); \
    uint32_t L(P,2,e) = L(P,b2,e) ^ ((~L(P,b3,e)) & L(P,b4,e)); \
    uint32_t L(P,2,o) = L(P,b2,o) ^ ((~L(P,b3,o)) & L(P,b4,o)); \
    uint32_t L(P,3,e) = L(P,b3,e) ^ ((~L(P,b4,e)) & L(P,b0,e)); \
    uint32_t L(P,3,o) = L(P,b3,o) ^ ((~L(P,b4,o)) & L(P,b0,o)); \
    uint32_t L(P,4,e) = L(P,b4,e) ^ ((~L(P,b0,e)) & L(P,b1,e)); \
    uint32_t L(P,4,o) = L(P,b4,o) ^ ((~L(P,b0,o)) & L(P,b1,o)); \
    uint32_t L(P,5,e) = L(P,b5,e) ^ ((~L(P,b6,e)) & L(P,b7,e)); \
    uint32_t L(P,5,o) = L(P,b5,o) ^ ((~L(P,b6,o)) & L(P,b7,o)); \
    uint32_t L(P,6,e) = L(P,b6,e) ^ ((~L(P,b7,e)) & L(P,b8,e)); \
    uint32_t L(P,6,o) = L(P,b6,o) ^ ((~L(P,b7,o)) & L(P,b8,o)); \
    uint32_t L(P,7,e) = L(P,b7,e) ^ ((~L(P,b8,e)) & L(P,b9,e)); \
    uint32_t L(P,7,o) = L(P,b7,o) ^ ((~L(P,b8,o)) & L(P,b9,o)); \
    uint32_t L(P,8,e) = L(P,b8,e) ^ ((~L(P,b9,e)) & L(P,b5,e)); \
    uint32_t L(P,8,o) = L(P,b8,o) ^ ((~L(P,b9,o)) & L(P,b5,o)); \
    uint32_t L(P,9,e) = L(P,b9,e) ^ ((~L(P,b5,e)) & L(P,b6,e)); \
    uint32_t L(P,9,o) = L(P,b9,o) ^ ((~L(P,b5,o)) & L(P,b6,o)); \
    uint32_t L(P,10,e) = L(P,b10,e) ^ ((~L(P,b11,e)) & L(P,b12,e)); \
    uint32_t L(P,10,o) = L(P,b10,o) ^ ((~L(P,b11,o)) & L(P,b12,o)); \
    uint32_t L(P,11,e) = L(P,b11,e) ^ ((~L(P,b12,e)) & L(P,b13,e)); \
    uint32_t L(P,11,o) = L(P,b11,o) ^ ((~L(P,b12,o)) & L(P,b13,o)); \
    uint32_t L(P,12,e) = L(P,b12,e) ^ ((~L(P,b13,e)) & L(P,b14,e)); \
    uint32_t L(P,12,o) = L(P,b12,o) ^ ((~L(P,b13,o)) & L(P,b14,o)); \
    uint32_t L(P,13,e) = L(P,b13,e) ^ ((~L(P,b14,e)) & L(P,b10,e)); \
    uint32_t L(P,13,o) = L(P,b13,o) ^ ((~L(P,b14,o)) & L(P,b10,o)); \
    uint32_t L(P,14,e) = L(P,b14,e) ^ ((~L(P,b10,e)) & L(P,b11,e)); \
    uint32_t L(P,14,o) = L(P,b14,o) ^ ((~L(P,b10,o)) & L(P,b11,o)); \
    uint32_t L(P,15,e) = L(P,b15,e) ^ ((~L(P,b16,e)) & L(P,b17,e)); \
    uint32_t L(P,15,o) = L(P,b15,o) ^ ((~L(P,b16,o)) & L(P,b17,o)); \
    uint32_t L(P,16,e) = L(P,b16,e) ^ ((~L(P,b17,e)) & L(P,b18,e)); \
    uint32_t L(P,16,o) = L(P,b16,o) ^ ((~L(P,b17,o)) & L(P,b18,o)); \
    uint32_t L(P,17,e) = L(P,b17,e) ^ ((~L(P,b18,e)) & L(P,b19,e)); \
    uint32_t L(P,17,o) = L(P,b17,o) ^ ((~L(P,b18,o)) & L(P,b19,o)); \
    uint32_t L(P,18,e) = L(P,b18,e) ^ ((~L(P,b19,e)) & L(P,b15,e)); \
    uint32_t L(P,18,o) = L(P,b18,o) ^ ((~L(P,b19,o)) & L(P,b15,o)); \
    uint32_t L(P,19,e) = L(P,b19,e) ^ ((~L(P,b15,e)) & L(P,b16,e)); \
    uint32_t L(P,19,o) = L(P,b19,o) ^ ((~L(P,b15,o)) & L(P,b16,o)); \
    uint32_t L(P,20,e) = L(P,b20,e) ^ ((~L(P,b21,e)) & L(P,b22,e)); \
    uint32_t L(P,20,o) = L(P,b20,o) ^ ((~L(P,b21,o)) & L(P,b22,o)); \
    uint32_t L(P,21,e) = L(P,b21,e) ^ ((~L(P,b22,e)) & L(P,b23,e)); \
    uint32_t L(P,21,o) = L(P,b21,o) ^ ((~L(P,b22,o)) & L(P,b23,o)); \
    uint32_t L(P,22,e) = L(P,b22,e) ^ ((~L(P,b23,e)) & L(P,b24,e)); \
    uint32_t L(P,22,o) = L(P,b22,o) ^ ((~L(P,b23,o)) & L(P,b24,o)); \
    uint32_t L(P,23,e) = L(P,b23,e) ^ ((~L(P,b24,e)) & L(P,b20,e)); \
    uint32_t L(P,23,o) = L(P,b23,o) ^ ((~L(P,b24,o)) & L(P,b20,o)); \
    uint32_t L(P,24,e) = L(P,b24,e) ^ ((~L(P,b20,e)) & L(P,b21,e)); \
    uint32_t L(P,24,o) = L(P,b24,o) ^ ((~L(P,b20,o)) & L(P,b21,o));

#define KECCAK_BI_DUAL_ROUNDS_2_TO_24() do { \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x00000089U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x00000089U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x8000008bU); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x8000008bU); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80008080U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80008080U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x0000008bU); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x0000008bU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x80000082U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x80000082U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x0000000bU); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x0000000bU); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x0000000aU); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x0000000aU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x00008082U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x00008082U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x00008003U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x00008003U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x0000808bU); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x0000808bU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x8000000bU); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x8000000bU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x8000008aU); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x8000008aU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x80000081U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x80000081U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80000081U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80000081U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80000008U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80000008U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x00000083U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x00000083U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80008003U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80008003U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80000088U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80000088U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80008082U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80008082U); \
} while (0)

#define KECCAK_BI_DUAL_ROUNDS_2_TO_23() do { \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x00000089U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x00000089U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x8000008bU); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x8000008bU); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80008080U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80008080U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x0000008bU); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x0000008bU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x80000082U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x80000082U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x0000000bU); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x0000000bU); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x0000000aU); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x0000000aU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x00008082U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x00008082U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x00008003U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x00008003U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x0000808bU); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x0000808bU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x8000000bU); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x8000000bU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x8000008aU); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x8000008aU); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x80000081U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x80000081U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80000081U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80000081U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80000008U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80000008U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x00000083U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x00000083U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80008003U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80008003U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_P(A, 0x00000000U, 0x80000088U); \
    KECCAK_BI_ROUND_P(B, 0x00000000U, 0x80000088U); \
    KECCAK_BI_ROUND_P(A, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_P(B, 0x00000001U, 0x00008000U); \
} while (0)

#define KECCAK_BI_DUAL_ROUNDS_2_TO_23_STREAM() do { \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x00000089U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x00000089U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x8000008bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x8000008bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80008080U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80008080U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x0000008bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x0000008bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x80000082U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x80000082U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x0000000bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x0000000bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x0000000aU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x0000000aU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x00008082U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x00008082U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x00008003U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x00008003U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x0000808bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x0000808bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x8000000bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x8000000bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x8000008aU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x8000008aU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x80000081U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x80000081U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80000081U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80000081U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80000008U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80000008U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x00000083U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x00000083U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80008003U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80008003U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80000088U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80000088U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x00008000U); \
} while (0)


/* V21 computes only output lane 0 of Keccak round 24.
   For the frozen HTK target, the first 64 digest bits are sufficient to reject
   essentially every hash. A lane-0 equality is surfaced as a candidate and
   MUST be verified by the host with the full legacy-Keccak digest. */
#define KECCAK_BI_FINAL_LANE0_P(P, OUTE, OUTO, RCE, RCO) \
    const uint32_t L(P,f_c0,e) = L(P,0,e) ^ L(P,5,e) ^ L(P,10,e) ^ L(P,15,e) ^ L(P,20,e); \
    const uint32_t L(P,f_c0,o) = L(P,0,o) ^ L(P,5,o) ^ L(P,10,o) ^ L(P,15,o) ^ L(P,20,o); \
    const uint32_t L(P,f_c1,e) = L(P,1,e) ^ L(P,6,e) ^ L(P,11,e) ^ L(P,16,e) ^ L(P,21,e); \
    const uint32_t L(P,f_c1,o) = L(P,1,o) ^ L(P,6,o) ^ L(P,11,o) ^ L(P,16,o) ^ L(P,21,o); \
    const uint32_t L(P,f_c2,e) = L(P,2,e) ^ L(P,7,e) ^ L(P,12,e) ^ L(P,17,e) ^ L(P,22,e); \
    const uint32_t L(P,f_c2,o) = L(P,2,o) ^ L(P,7,o) ^ L(P,12,o) ^ L(P,17,o) ^ L(P,22,o); \
    const uint32_t L(P,f_c3,e) = L(P,3,e) ^ L(P,8,e) ^ L(P,13,e) ^ L(P,18,e) ^ L(P,23,e); \
    const uint32_t L(P,f_c3,o) = L(P,3,o) ^ L(P,8,o) ^ L(P,13,o) ^ L(P,18,o) ^ L(P,23,o); \
    const uint32_t L(P,f_c4,e) = L(P,4,e) ^ L(P,9,e) ^ L(P,14,e) ^ L(P,19,e) ^ L(P,24,e); \
    const uint32_t L(P,f_c4,o) = L(P,4,o) ^ L(P,9,o) ^ L(P,14,o) ^ L(P,19,o) ^ L(P,24,o); \
    const uint32_t L(P,f_d0,e) = L(P,f_c4,e) ^ ROL32(L(P,f_c1,o), 1); \
    const uint32_t L(P,f_d0,o) = L(P,f_c4,o) ^ L(P,f_c1,e); \
    const uint32_t L(P,f_d1,e) = L(P,f_c0,e) ^ ROL32(L(P,f_c2,o), 1); \
    const uint32_t L(P,f_d1,o) = L(P,f_c0,o) ^ L(P,f_c2,e); \
    const uint32_t L(P,f_d2,e) = L(P,f_c1,e) ^ ROL32(L(P,f_c3,o), 1); \
    const uint32_t L(P,f_d2,o) = L(P,f_c1,o) ^ L(P,f_c3,e); \
    const uint32_t L(P,f_b0,e) = L(P,0,e) ^ L(P,f_d0,e); \
    const uint32_t L(P,f_b0,o) = L(P,0,o) ^ L(P,f_d0,o); \
    const uint32_t L(P,f_b1,e) = ROL32(L(P,6,e) ^ L(P,f_d1,e), 22); \
    const uint32_t L(P,f_b1,o) = ROL32(L(P,6,o) ^ L(P,f_d1,o), 22); \
    const uint32_t L(P,f_b2,e) = ROL32(L(P,12,o) ^ L(P,f_d2,o), 22); \
    const uint32_t L(P,f_b2,o) = ROL32(L(P,12,e) ^ L(P,f_d2,e), 21); \
    const uint32_t OUTE = L(P,f_b0,e) ^ ((~L(P,f_b1,e)) & L(P,f_b2,e)) ^ (uint32_t)(RCE); \
    const uint32_t OUTO = L(P,f_b0,o) ^ ((~L(P,f_b1,o)) & L(P,f_b2,o)) ^ (uint32_t)(RCO)



/* V34 target-tailored staged final round.

   The frozen target's first 50 digest bits are zero. In bit-interleaved lane 0,
   each half therefore contains 25 mandatory-zero bits:
     half bits 0..23  -> digest lane bits 0..47
     half bit 27      -> digest lane bit 54 (even) or 55 (odd)

   Computing only one interleaved half gives a 25-bit rejection gate. A warp
   almost never reaches the other-half slow path, so the hot path executes only
   roughly half of the final-lane calculation. Every surfaced candidate still
   requires full host legacy-Keccak verification. */
#define HTK_REQUIRED_ZERO_HALF_MASK 0x08ffffffU

#define KECCAK_BI_FINAL_LANE0_E_P(P, OUTE, RCE) \
    const uint32_t L(P,fe_c0,e) = L(P,0,e) ^ L(P,5,e) ^ L(P,10,e) ^ L(P,15,e) ^ L(P,20,e); \
    const uint32_t L(P,fe_c1,o) = L(P,1,o) ^ L(P,6,o) ^ L(P,11,o) ^ L(P,16,o) ^ L(P,21,o); \
    const uint32_t L(P,fe_c2,o) = L(P,2,o) ^ L(P,7,o) ^ L(P,12,o) ^ L(P,17,o) ^ L(P,22,o); \
    const uint32_t L(P,fe_c3,e) = L(P,3,e) ^ L(P,8,e) ^ L(P,13,e) ^ L(P,18,e) ^ L(P,23,e); \
    const uint32_t L(P,fe_c4,e) = L(P,4,e) ^ L(P,9,e) ^ L(P,14,e) ^ L(P,19,e) ^ L(P,24,e); \
    const uint32_t L(P,fe_d0,e) = L(P,fe_c4,e) ^ ROL32(L(P,fe_c1,o), 1); \
    const uint32_t L(P,fe_d1,e) = L(P,fe_c0,e) ^ ROL32(L(P,fe_c2,o), 1); \
    const uint32_t L(P,fe_d2,o) = L(P,fe_c1,o) ^ L(P,fe_c3,e); \
    const uint32_t L(P,fe_b0,e) = L(P,0,e) ^ L(P,fe_d0,e); \
    const uint32_t L(P,fe_b1,e) = ROL32(L(P,6,e) ^ L(P,fe_d1,e), 22); \
    const uint32_t L(P,fe_b2,e) = ROL32(L(P,12,o) ^ L(P,fe_d2,o), 22); \
    const uint32_t OUTE = L(P,fe_b0,e) ^ ((~L(P,fe_b1,e)) & L(P,fe_b2,e)) ^ (uint32_t)(RCE)

#define KECCAK_BI_FINAL_LANE0_O_P(P, OUTO, RCO) \
    const uint32_t L(P,fo_c0,o) = L(P,0,o) ^ L(P,5,o) ^ L(P,10,o) ^ L(P,15,o) ^ L(P,20,o); \
    const uint32_t L(P,fo_c1,e) = L(P,1,e) ^ L(P,6,e) ^ L(P,11,e) ^ L(P,16,e) ^ L(P,21,e); \
    const uint32_t L(P,fo_c2,e) = L(P,2,e) ^ L(P,7,e) ^ L(P,12,e) ^ L(P,17,e) ^ L(P,22,e); \
    const uint32_t L(P,fo_c3,o) = L(P,3,o) ^ L(P,8,o) ^ L(P,13,o) ^ L(P,18,o) ^ L(P,23,o); \
    const uint32_t L(P,fo_c4,o) = L(P,4,o) ^ L(P,9,o) ^ L(P,14,o) ^ L(P,19,o) ^ L(P,24,o); \
    const uint32_t L(P,fo_d0,o) = L(P,fo_c4,o) ^ L(P,fo_c1,e); \
    const uint32_t L(P,fo_d1,o) = L(P,fo_c0,o) ^ L(P,fo_c2,e); \
    const uint32_t L(P,fo_d2,e) = L(P,fo_c1,e) ^ ROL32(L(P,fo_c3,o), 1); \
    const uint32_t L(P,fo_b0,o) = L(P,0,o) ^ L(P,fo_d0,o); \
    const uint32_t L(P,fo_b1,o) = ROL32(L(P,6,o) ^ L(P,fo_d1,o), 22); \
    const uint32_t L(P,fo_b2,o) = ROL32(L(P,12,e) ^ L(P,fo_d2,e), 21); \
    const uint32_t OUTO = L(P,fo_b0,o) ^ ((~L(P,fo_b1,o)) & L(P,fo_b2,o)) ^ (uint32_t)(RCO)



__device__ __forceinline__ bool hash_le_target_bi(
    uint32_t a0e, uint32_t a0o,
    uint32_t a1e, uint32_t a1o,
    uint32_t a2e, uint32_t a2o,
    uint32_t a3e, uint32_t a3o) {
    /* A zero target word can be tested directly in bit-interleaved form.
       This avoids reconstructing and byte-swapping the word. Mining targets
       normally contain leading zero words, and the benchmark target is zero. */
    const uint32_t t0 = c_target_be32[0];
    if (t0 == 0U) {
        if (((a0e | a0o) & 0x0000ffffU) != 0U) return false;
    } else {
        const uint32_t h0 = lane_low_be32(a0e, a0o);
        if (h0 < t0) return true;
        if (h0 > t0) return false;
    }

    const uint32_t t1 = c_target_be32[1];
    if (t1 == 0U) {
        if (((a0e | a0o) & 0xffff0000U) != 0U) return false;
    } else {
        const uint32_t h1 = lane_high_be32(a0e, a0o);
        if (h1 < t1) return true;
        if (h1 > t1) return false;
    }

    const uint32_t t2 = c_target_be32[2];
    if (t2 == 0U) {
        if (((a1e | a1o) & 0x0000ffffU) != 0U) return false;
    } else {
        const uint32_t h2 = lane_low_be32(a1e, a1o);
        if (h2 < t2) return true;
        if (h2 > t2) return false;
    }

    const uint32_t t3 = c_target_be32[3];
    if (t3 == 0U) {
        if (((a1e | a1o) & 0xffff0000U) != 0U) return false;
    } else {
        const uint32_t h3 = lane_high_be32(a1e, a1o);
        if (h3 < t3) return true;
        if (h3 > t3) return false;
    }

    const uint32_t t4 = c_target_be32[4];
    if (t4 == 0U) {
        if (((a2e | a2o) & 0x0000ffffU) != 0U) return false;
    } else {
        const uint32_t h4 = lane_low_be32(a2e, a2o);
        if (h4 < t4) return true;
        if (h4 > t4) return false;
    }

    const uint32_t t5 = c_target_be32[5];
    if (t5 == 0U) {
        if (((a2e | a2o) & 0xffff0000U) != 0U) return false;
    } else {
        const uint32_t h5 = lane_high_be32(a2e, a2o);
        if (h5 < t5) return true;
        if (h5 > t5) return false;
    }

    const uint32_t t6 = c_target_be32[6];
    if (t6 == 0U) {
        if (((a3e | a3o) & 0x0000ffffU) != 0U) return false;
    } else {
        const uint32_t h6 = lane_low_be32(a3e, a3o);
        if (h6 < t6) return true;
        if (h6 > t6) return false;
    }

    const uint32_t t7 = c_target_be32[7];
    if (t7 == 0U) {
        return ((a3e | a3o) & 0xffff0000U) == 0U;
    }
    return lane_high_be32(a3e, a3o) <= t7;
}


/* Exact max_value comparator for the frozen V18 snapshot.
   The hot path has no target load and no t0==0 runtime branch. */
__device__ __forceinline__ bool hash_le_target_job_static_bi(
    uint32_t a0e, uint32_t a0o,
    uint32_t a1e, uint32_t a1o,
    uint32_t a2e, uint32_t a2o,
    uint32_t a3e, uint32_t a3o) {
    if (((a0e | a0o) & 0x0000ffffU) != 0U) return false;
    const uint32_t h1 = lane_high_be32(a0e, a0o);
    if (h1 < 0x00002bddU) return true;
    if (h1 > 0x00002bddU) return false;
    const uint32_t h2 = lane_low_be32(a1e, a1o);
    if (h2 < 0x38d2f758U) return true;
    if (h2 > 0x38d2f758U) return false;
    const uint32_t h3 = lane_high_be32(a1e, a1o);
    if (h3 < 0x9775035eU) return true;
    if (h3 > 0x9775035eU) return false;
    const uint32_t h4 = lane_low_be32(a2e, a2o);
    if (h4 < 0x0f85fba9U) return true;
    if (h4 > 0x0f85fba9U) return false;
    const uint32_t h5 = lane_high_be32(a2e, a2o);
    if (h5 < 0xc0a75460U) return true;
    if (h5 > 0xc0a75460U) return false;
    const uint32_t h6 = lane_low_be32(a3e, a3o);
    if (h6 < 0x87483db4U) return true;
    if (h6 > 0x87483db4U) return false;
    const uint32_t h7 = lane_high_be32(a3e, a3o);
    if (h7 < 0x674cdce2U) return true;
    if (h7 > 0x674cdce2U) return false;
    return true;
}

/* V19 helper: word 0 is already known to equal the frozen zero target word.
   Continue comparison at word 1 without repeating the hot prefix test. */
__device__ __forceinline__ bool hash_le_target_job_static_after_word0_bi(
    uint32_t a0e, uint32_t a0o,
    uint32_t a1e, uint32_t a1o,
    uint32_t a2e, uint32_t a2o,
    uint32_t a3e, uint32_t a3o) {
    const uint32_t h1 = lane_high_be32(a0e, a0o);
    if (h1 < 0x00002bddU) return true;
    if (h1 > 0x00002bddU) return false;

    const uint32_t h2 = lane_low_be32(a1e, a1o);
    if (h2 < 0x38d2f758U) return true;
    if (h2 > 0x38d2f758U) return false;

    const uint32_t h3 = lane_high_be32(a1e, a1o);
    if (h3 < 0x9775035eU) return true;
    if (h3 > 0x9775035eU) return false;

    const uint32_t h4 = lane_low_be32(a2e, a2o);
    if (h4 < 0x0f85fba9U) return true;
    if (h4 > 0x0f85fba9U) return false;

    const uint32_t h5 = lane_high_be32(a2e, a2o);
    if (h5 < 0xc0a75460U) return true;
    if (h5 > 0xc0a75460U) return false;

    const uint32_t h6 = lane_low_be32(a3e, a3o);
    if (h6 < 0x87483db4U) return true;
    if (h6 > 0x87483db4U) return false;

    return lane_high_be32(a3e, a3o) <= 0x674cdce2U;
}


__device__ __forceinline__ void write_solution_bi(
    unsigned char* __restrict__ d_solution_nonce,
    uint32_t base_even,
    uint32_t base_odd,
    uint64_t packed_id) {
    uint64_t* out = (uint64_t*)d_solution_nonce;
    out[0] = deinterleave64_cuda(base_even, base_odd);
    out[1] = deinterleave64_cuda((uint32_t)packed_id,
                                 (uint32_t)(packed_id >> 32));
    out[2] = 0ULL;
    out[3] = 0ULL;
}




/* Autotuner-generated source. */
__device__ __forceinline__ void write_solution_bi_index32(
    unsigned char* __restrict__ d_solution_nonce,
    uint32_t base_even,
    uint32_t base_odd,
    uint32_t packed_id) {
    uint64_t* out = (uint64_t*)d_solution_nonce;
    out[0] = deinterleave64_cuda(base_even, base_odd);
    out[1] = deinterleave64_cuda(packed_id, 0U);
    out[2] = 0ULL;
    out[3] = 0ULL;
}

#define AUTOTUNE_ROUNDS() do { \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x00000089U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x8000008bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x00000089U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x8000008bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80008080U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x0000008bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80008080U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x0000008bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x80000082U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x0000000bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x80000082U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x0000000bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x0000000aU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x00008082U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x0000000aU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x00008082U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x00008003U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x0000808bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x00008003U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x0000808bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x8000000bU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x8000008aU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x8000000bU); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x8000008aU); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x80000081U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80000081U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x80000081U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80000081U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80000008U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x00000083U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80000008U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x00000083U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80008003U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80008003U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x80008088U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000000U, 0x80000088U); \
    KECCAK_BI_ROUND_STREAM_P(A, 0x00000001U, 0x00008000U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000000U, 0x80000088U); \
    KECCAK_BI_ROUND_STREAM_P(B, 0x00000001U, 0x00008000U); \
} while (0)

__global__ __launch_bounds__(256, 2) void find_solution_autotune(
    unsigned char* __restrict__ d_solution_nonce,
    uint32_t base_even,
    uint32_t base_odd,
    int* __restrict__ d_solution_found_flag) {
    const uint32_t global_thread =
        (uint32_t)blockIdx.x * (uint32_t)blockDim.x
        + (uint32_t)threadIdx.x;
    const uint32_t packed_a = global_thread << 1;
    const uint32_t packed_b = packed_a + 1U;

    KECCAK_BI_SPECIAL_FIRST_P(A, base_even, base_odd, packed_a, 0U);
    KECCAK_BI_SPECIAL_FIRST_P(B, base_even, base_odd, packed_b, 0U);

    AUTOTUNE_ROUNDS();

    const uint32_t Afe_c0e = A0e ^ A5e ^ A10e ^ A15e ^ A20e;
    const uint32_t Afe_c1o = A1o ^ A6o ^ A11o ^ A16o ^ A21o;
    const uint32_t Afe_c2o = A2o ^ A7o ^ A12o ^ A17o ^ A22o;
    const uint32_t Afe_c3e = A3e ^ A8e ^ A13e ^ A18e ^ A23e;
    const uint32_t Afe_c4e = A4e ^ A9e ^ A14e ^ A19e ^ A24e;
    const uint32_t Afe_d0e = Afe_c4e ^ ROL32(Afe_c1o, 1);
    const uint32_t Afe_d1e = Afe_c0e ^ ROL32(Afe_c2o, 1);
    const uint32_t Afe_d2o = Afe_c1o ^ Afe_c3e;
    const uint32_t Afe_b0e = A0e ^ Afe_d0e;
    const uint32_t Afe_b1e = ROL32(A6e ^ Afe_d1e, 22);
    const uint32_t Afe_b2e = ROL32(A12o ^ Afe_d2o, 22);
    const uint32_t A_final0e = Afe_b0e ^ ((~Afe_b1e) & Afe_b2e);
    const uint32_t Bfe_c0e = B0e ^ B5e ^ B10e ^ B15e ^ B20e;
    const uint32_t Bfe_c1o = B1o ^ B6o ^ B11o ^ B16o ^ B21o;
    const uint32_t Bfe_c2o = B2o ^ B7o ^ B12o ^ B17o ^ B22o;
    const uint32_t Bfe_c3e = B3e ^ B8e ^ B13e ^ B18e ^ B23e;
    const uint32_t Bfe_c4e = B4e ^ B9e ^ B14e ^ B19e ^ B24e;
    const uint32_t Bfe_d0e = Bfe_c4e ^ ROL32(Bfe_c1o, 1);
    const uint32_t Bfe_d1e = Bfe_c0e ^ ROL32(Bfe_c2o, 1);
    const uint32_t Bfe_d2o = Bfe_c1o ^ Bfe_c3e;
    const uint32_t Bfe_b0e = B0e ^ Bfe_d0e;
    const uint32_t Bfe_b1e = ROL32(B6e ^ Bfe_d1e, 22);
    const uint32_t Bfe_b2e = ROL32(B12o ^ Bfe_d2o, 22);
    const uint32_t B_final0e = Bfe_b0e ^ ((~Bfe_b1e) & Bfe_b2e);

    const uint32_t gate_a = A_final0e & HTK_REQUIRED_ZERO_HALF_MASK;
    const uint32_t gate_b = B_final0e & HTK_REQUIRED_ZERO_HALF_MASK;

    if ((gate_a != 0U) && (gate_b != 0U)) return;

    if (gate_a == 0U) {
        KECCAK_BI_FINAL_LANE0_O_P(A, A_final0o, 0x80008082U);
        if (
            (A_final0o & HTK_REQUIRED_ZERO_HALF_MASK) == 0U
            && lane_high_be32(A_final0e, A_final0o) <= c_target_be32[1]
            && atomicCAS(d_solution_found_flag, 0, 1) == 0
        ) {
            write_solution_bi_index32(
                d_solution_nonce, base_even, base_odd, packed_a);
            return;
        }
    }

    if (gate_b == 0U) {
        KECCAK_BI_FINAL_LANE0_O_P(B, B_final0o, 0x80008082U);
        if (
            (B_final0o & HTK_REQUIRED_ZERO_HALF_MASK) == 0U
            && lane_high_be32(B_final0e, B_final0o) <= c_target_be32[1]
            && atomicCAS(d_solution_found_flag, 0, 1) == 0
        ) {
            write_solution_bi_index32(
                d_solution_nonce, base_even, base_odd, packed_b);
        }
    }
}

__global__ void validate_autotune_batch(
    const uint32_t* __restrict__ base_even_values,
    const uint32_t* __restrict__ base_odd_values,
    const uint32_t* __restrict__ packed_a_values,
    const uint32_t* __restrict__ packed_b_values,
    uint32_t* __restrict__ out_halves,
    int* __restrict__ out_candidates,
    uint32_t count) {
    const uint32_t index =
        (uint32_t)blockIdx.x * (uint32_t)blockDim.x
        + (uint32_t)threadIdx.x;
    if (index >= count) return;

    const uint32_t base_even_value = base_even_values[index];
    const uint32_t base_odd_value = base_odd_values[index];
    const uint32_t packed_a = packed_a_values[index];
    const uint32_t packed_b = packed_b_values[index];

    const uint32_t base_even = base_even_value;
    const uint32_t base_odd = base_odd_value;

    KECCAK_BI_SPECIAL_FIRST_P(A, base_even, base_odd, packed_a, 0U);
    KECCAK_BI_SPECIAL_FIRST_P(B, base_even, base_odd, packed_b, 0U);

    AUTOTUNE_ROUNDS();

    const uint32_t Afe_c0e = A0e ^ A5e ^ A10e ^ A15e ^ A20e;
    const uint32_t Afe_c1o = A1o ^ A6o ^ A11o ^ A16o ^ A21o;
    const uint32_t Afe_c2o = A2o ^ A7o ^ A12o ^ A17o ^ A22o;
    const uint32_t Afe_c3e = A3e ^ A8e ^ A13e ^ A18e ^ A23e;
    const uint32_t Afe_c4e = A4e ^ A9e ^ A14e ^ A19e ^ A24e;
    const uint32_t Afe_d0e = Afe_c4e ^ ROL32(Afe_c1o, 1);
    const uint32_t Afe_d1e = Afe_c0e ^ ROL32(Afe_c2o, 1);
    const uint32_t Afe_d2o = Afe_c1o ^ Afe_c3e;
    const uint32_t Afe_b0e = A0e ^ Afe_d0e;
    const uint32_t Afe_b1e = ROL32(A6e ^ Afe_d1e, 22);
    const uint32_t Afe_b2e = ROL32(A12o ^ Afe_d2o, 22);
    const uint32_t A_final0e = Afe_b0e ^ ((~Afe_b1e) & Afe_b2e);
    const uint32_t Bfe_c0e = B0e ^ B5e ^ B10e ^ B15e ^ B20e;
    const uint32_t Bfe_c1o = B1o ^ B6o ^ B11o ^ B16o ^ B21o;
    const uint32_t Bfe_c2o = B2o ^ B7o ^ B12o ^ B17o ^ B22o;
    const uint32_t Bfe_c3e = B3e ^ B8e ^ B13e ^ B18e ^ B23e;
    const uint32_t Bfe_c4e = B4e ^ B9e ^ B14e ^ B19e ^ B24e;
    const uint32_t Bfe_d0e = Bfe_c4e ^ ROL32(Bfe_c1o, 1);
    const uint32_t Bfe_d1e = Bfe_c0e ^ ROL32(Bfe_c2o, 1);
    const uint32_t Bfe_d2o = Bfe_c1o ^ Bfe_c3e;
    const uint32_t Bfe_b0e = B0e ^ Bfe_d0e;
    const uint32_t Bfe_b1e = ROL32(B6e ^ Bfe_d1e, 22);
    const uint32_t Bfe_b2e = ROL32(B12o ^ Bfe_d2o, 22);
    const uint32_t B_final0e = Bfe_b0e ^ ((~Bfe_b1e) & Bfe_b2e);
    KECCAK_BI_FINAL_LANE0_O_P(A, A_final0o, 0x80008082U);
    KECCAK_BI_FINAL_LANE0_O_P(B, B_final0o, 0x80008082U);

    const uint32_t offset = index * 4U;
    out_halves[offset + 0U] = A_final0e;
    out_halves[offset + 1U] = A_final0o;
    out_halves[offset + 2U] = B_final0e;
    out_halves[offset + 3U] = B_final0o;

    out_candidates[index * 2U + 0U] =
        ((A_final0e & HTK_REQUIRED_ZERO_HALF_MASK) == 0U
         && (A_final0o & HTK_REQUIRED_ZERO_HALF_MASK) == 0U
         && lane_high_be32(A_final0e, A_final0o) <= c_target_be32[1]) ? 1 : 0;
    out_candidates[index * 2U + 1U] =
        ((B_final0e & HTK_REQUIRED_ZERO_HALF_MASK) == 0U
         && (B_final0o & HTK_REQUIRED_ZERO_HALF_MASK) == 0U
         && lane_high_be32(B_final0e, B_final0o) <= c_target_be32[1]) ? 1 : 0;
}

} // extern C
