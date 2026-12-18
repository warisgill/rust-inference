#![allow(dead_code)]

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::env;
use std::ffi::{c_char, c_float, c_int, c_uint, c_ulonglong, c_void, CStr, CString};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::mem::{size_of, transmute_copy};
use std::ops::Deref;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::{self, null, null_mut};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

const CUDA_KERNELS: &str = r####"#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <math.h>
#include <stdint.h>



namespace gemma4_tk_internal {

constexpr int HIDDEN_SIZE = 2816;
constexpr int VEC_K = 352;
constexpr int DENSE_INTER = 2112;
constexpr int MOE_INTER = 704;
constexpr int MOE_INTER_VEC = 88;
constexpr int MOE_GATE_UP = 1408;
constexpr int TOP_K = 8;
constexpr int VOCAB_SIZE = 262144;
constexpr float RMS_EPS = 1e-6f;
constexpr float EMBED_SCALE = 53.0f;
constexpr float ROUTER_INV_SQRT_H = 0.018844459036110226f;
constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger() {
    asm volatile("griddepcontrol.launch_dependents;\n" :::);
}

__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}

__device__ __forceinline__ void cluster_sync() {
    __syncthreads();
    asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t mapa_cluster(uint32_t smem_addr, uint32_t peer_rank) {
    uint32_t dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(dst) : "r"(smem_addr), "r"(peer_rank));
    return dst;
}

__device__ __forceinline__ float2 ld_cluster_f2(uint32_t addr) {
    float2 v;
    asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr));
    return v;
}

__device__ __forceinline__ float4 ld_cluster_f4(uint32_t addr) {
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
    return v;
}

__device__ __forceinline__ int32_t atomic_add_acq_rel_gpu(int32_t* ptr, int32_t val) {
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ void store_relaxed_gpu_i32(int32_t* ptr, int32_t val) {
    asm volatile("st.relaxed.gpu.b32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void store_cg_u64(unsigned long long* ptr, unsigned long long val) {
    asm volatile("st.global.cg.u64 [%0], %1;\n" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ float load_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_cs(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_ca(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void unpack_u4(uint4 v, float4& lo, float4& hi) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    lo = make_float4(f0.x, f0.y, f1.x, f1.y);
    hi = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ void unpack_u4_arr(uint4 v, float out[8]) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_arr_u4(const float in[8]) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
    return uint4{*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
                 *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3)};
}

__device__ __forceinline__ void fma8(uint4 w, float4 xlo, float4 xhi, float& a0, float& a1) {
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    a0 = fmaf(w0.x, xlo.x, a0); a1 = fmaf(w0.y, xlo.y, a1);
    a0 = fmaf(w1.x, xlo.z, a0); a1 = fmaf(w1.y, xlo.w, a1);
    a0 = fmaf(w2.x, xhi.x, a0); a1 = fmaf(w2.y, xhi.y, a1);
    a0 = fmaf(w3.x, xhi.z, a0); a1 = fmaf(w3.y, xhi.w, a1);
}

__device__ __forceinline__ void fma8_u4(uint4 w, uint4 x, float& a0, float& a1) {
    float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
    a0 = fmaf(fw0.x, fx0.x, a0); a1 = fmaf(fw0.y, fx0.y, a1);
    a0 = fmaf(fw1.x, fx1.x, a0); a1 = fmaf(fw1.y, fx1.y, a1);
    a0 = fmaf(fw2.x, fx2.x, a0); a1 = fmaf(fw2.y, fx2.y, a1);
    a0 = fmaf(fw3.x, fx3.x, a0); a1 = fmaf(fw3.y, fx3.y, a1);
}

__device__ __forceinline__ float dot_u4(uint4 w, uint4 x, float acc) {
    float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
    acc = fmaf(fw0.x, fx0.x, acc); acc = fmaf(fw0.y, fx0.y, acc);
    acc = fmaf(fw1.x, fx1.x, acc); acc = fmaf(fw1.y, fx1.y, acc);
    acc = fmaf(fw2.x, fx2.x, acc); acc = fmaf(fw2.y, fx2.y, acc);
    acc = fmaf(fw3.x, fx3.x, acc); acc = fmaf(fw3.y, fx3.y, acc);
    return acc;
}

__device__ __forceinline__ float sum8_sq(const float v[8]) {
    float s = fmaf(v[0], v[0], v[1] * v[1]);
    s = fmaf(v[2], v[2], s); s = fmaf(v[3], v[3], s);
    s = fmaf(v[4], v[4], s); s = fmaf(v[5], v[5], s);
    s = fmaf(v[6], v[6], s); s = fmaf(v[7], v[7], s);
    return s;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gelu_tanh(float x) {
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x3)));
}

__device__ __forceinline__ float block_reduce_sum_1bar_11w(float val, float* sm) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_sum_xor(val);
    if (lane == 0) sm[warp] = val;
    __syncthreads();
    float t = (lane < 11) ? sm[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
    return t;
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t dst = smem_u32addr(smem_dst);
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ int swizzle_chunk(int row, int col_chunk) {
    return (col_chunk & ~7) | ((col_chunk ^ row) & 7);
}

__device__ __forceinline__ float dot_u4_f8(uint4 k, const float q[8]) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k.w));
    float a0 = f0.x * q[0], a1 = f0.y * q[1];
    a0 = fmaf(f1.x, q[2], a0); a1 = fmaf(f1.y, q[3], a1);
    a0 = fmaf(f2.x, q[4], a0); a1 = fmaf(f2.y, q[5], a1);
    a0 = fmaf(f3.x, q[6], a0); a1 = fmaf(f3.y, q[7], a1);
    return a0 + a1;
}

__device__ __forceinline__ void acc_v_u4(uint4 v, float p, float alpha, float o[8]) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    o[0] = fmaf(p, f0.x, o[0] * alpha); o[1] = fmaf(p, f0.y, o[1] * alpha);
    o[2] = fmaf(p, f1.x, o[2] * alpha); o[3] = fmaf(p, f1.y, o[3] * alpha);
    o[4] = fmaf(p, f2.x, o[4] * alpha); o[5] = fmaf(p, f2.y, o[5] * alpha);
    o[6] = fmaf(p, f3.x, o[6] * alpha); o[7] = fmaf(p, f3.y, o[7] * alpha);
}

__device__ __forceinline__ void warp_top8_softmax_impl(
    const float* __restrict__ logits,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    int32_t* __restrict__ top_k_idx,
    float* __restrict__ top_k_weights,
    int lane
) {
    float v0 = load_cg_f32(logits + lane);
    float v1 = load_cg_f32(logits + lane + 32);
    float v2 = load_cg_f32(logits + lane + 64);
    float v3 = load_cg_f32(logits + lane + 96);
    int i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96;
    float my_v = 0.0f;
    int my_i = 0;
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        float bv = v0;
        int bi = i0;
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
        if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == k) { my_v = bv; my_i = bi; }
        if (i0 == bi) v0 = -1e30f;
        if (i1 == bi) v1 = -1e30f;
        if (i2 == bi) v2 = -1e30f;
        if (i3 == bi) v3 = -1e30f;
    }
    float max_v = __shfl_sync(0xffffffffu, my_v, 0);
    float p = (lane < TOP_K) ? expf(my_v - max_v) : 0.0f;
    float sum = p;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (lane < TOP_K) {
        top_k_idx[lane] = my_i;
        top_k_weights[lane] = (p / sum) * __bfloat162float(per_expert_scale[my_i]);
    }
}

template <int NUM_WARPS>
__device__ __forceinline__ void qkvn_attn_d256_cl8_impl(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ d_pos,
    int cache_cap,
    int sliding_window
) {
    pdl_wait();
    pdl_trigger();
    constexpr int CLUSTER_C = 8;
    int kv_h = blockIdx.x;
    uint32_t rank = cluster_rank();
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int pos = *d_pos;
    int seq_len = pos + 1;
    int eff_len = (seq_len < sliding_window) ? seq_len : sliding_window;
    int slot = pos % cache_cap;
    int q_base = kv_h * 2;

    __shared__ float s_sq[4][4];
    __align__(16) __shared__ __nv_bfloat16 s_q[2][256];
    __align__(16) __shared__ __nv_bfloat16 s_kn[256], s_vn[256];
    __shared__ float sm_m[NUM_WARPS], sm_l[NUM_WARPS], sm_o[NUM_WARPS][256];
    __align__(16) __shared__ float2 dsm_ml[2];
    __align__(16) __shared__ float dsm_o[2][256];
    __shared__ float s_w[2][CLUSTER_C];

    float qx0 = 0.0f, qx1 = 0.0f, qy0 = 0.0f, qy1 = 0.0f;
    float kx0 = 0.0f, kx1 = 0.0f, vx0 = 0.0f, vx1 = 0.0f;
    if (tid < 128) {
        int sw = tid >> 5;
        const __nv_bfloat16* q0p = q_raw + (size_t)q_base * 256;
        const __nv_bfloat16* q1p = q_raw + (size_t)(q_base + 1) * 256;
        qx0 = __bfloat162float(q0p[tid]); qx1 = __bfloat162float(q0p[tid + 128]);
        qy0 = __bfloat162float(q1p[tid]); qy1 = __bfloat162float(q1p[tid + 128]);
        float sq0 = warp_sum_xor(qx0 * qx0 + qx1 * qx1);
        float sq1 = warp_sum_xor(qy0 * qy0 + qy1 * qy1);
        if (lane == 0) { s_sq[0][sw] = sq0; s_sq[1][sw] = sq1; }
        if (rank == 0) {
            const __nv_bfloat16* kp = k_raw + (size_t)kv_h * 256;
            const __nv_bfloat16* vp = v_raw + (size_t)kv_h * 256;
            kx0 = __bfloat162float(kp[tid]); kx1 = __bfloat162float(kp[tid + 128]);
            vx0 = __bfloat162float(vp[tid]); vx1 = __bfloat162float(vp[tid + 128]);
            float sqk = warp_sum_xor(kx0 * kx0 + kx1 * kx1);
            float sqv = warp_sum_xor(vx0 * vx0 + vx1 * vx1);
            if (lane == 0) { s_sq[2][sw] = sqk; s_sq[3][sw] = sqv; }
        }
    }
    __syncthreads();

    if (tid < 128) {
        float inv0 = rsqrtf((s_sq[0][0] + s_sq[0][1] + s_sq[0][2] + s_sq[0][3]) * (1.0f / 256.0f) + RMS_EPS);
        float inv1 = rsqrtf((s_sq[1][0] + s_sq[1][1] + s_sq[1][2] + s_sq[1][3]) * (1.0f / 256.0f) + RMS_EPS);
        float qw0 = __bfloat162float(q_norm_w[tid]), qw1 = __bfloat162float(q_norm_w[tid + 128]);
        float s, c;
        __sincosf((float)pos * inv_freq[tid], &s, &c);
        __nv_bfloat16 bc = __float2bfloat16(c);
        __nv_bfloat16 bs = __float2bfloat16(s);
        __nv_bfloat16 n0a = __float2bfloat16(qx0 * inv0 * qw0);
        __nv_bfloat16 n0b = __float2bfloat16(qx1 * inv0 * qw1);
        __nv_bfloat16 n1a = __float2bfloat16(qy0 * inv1 * qw0);
        __nv_bfloat16 n1b = __float2bfloat16(qy1 * inv1 * qw1);
        s_q[0][tid] = __hsub(__hmul(n0a, bc), __hmul(n0b, bs));
        s_q[0][tid + 128] = __hadd(__hmul(n0b, bc), __hmul(n0a, bs));
        s_q[1][tid] = __hsub(__hmul(n1a, bc), __hmul(n1b, bs));
        s_q[1][tid + 128] = __hadd(__hmul(n1b, bc), __hmul(n1a, bs));
        if (rank == 0) {
            float invk = rsqrtf((s_sq[2][0] + s_sq[2][1] + s_sq[2][2] + s_sq[2][3]) * (1.0f / 256.0f) + RMS_EPS);
            float invv = rsqrtf((s_sq[3][0] + s_sq[3][1] + s_sq[3][2] + s_sq[3][3]) * (1.0f / 256.0f) + RMS_EPS);
            __nv_bfloat16 nk0 = __float2bfloat16(kx0 * invk * __bfloat162float(k_norm_w[tid]));
            __nv_bfloat16 nk1 = __float2bfloat16(kx1 * invk * __bfloat162float(k_norm_w[tid + 128]));
            __nv_bfloat16 k0 = __hsub(__hmul(nk0, bc), __hmul(nk1, bs));
            __nv_bfloat16 k1 = __hadd(__hmul(nk1, bc), __hmul(nk0, bs));
            __nv_bfloat16 v0 = __float2bfloat16(vx0 * invv);
            __nv_bfloat16 v1 = __float2bfloat16(vx1 * invv);
            s_kn[tid] = k0; s_kn[tid + 128] = k1;
            s_vn[tid] = v0; s_vn[tid + 128] = v1;
            size_t kvo = ((size_t)kv_h * cache_cap + slot) * 256;
            k_cache[kvo + tid] = k0; k_cache[kvo + tid + 128] = k1;
            v_cache[kvo + tid] = v0; v_cache[kvo + tid + 128] = v1;
        }
    }
    __syncthreads();

    float q0[8], q1[8], o0[8], o1[8];
    {
        float4 lo, hi;
        unpack_u4(reinterpret_cast<const uint4*>(s_q[0])[lane], lo, hi);
        q0[0]=lo.x*LOG2E; q0[1]=lo.y*LOG2E; q0[2]=lo.z*LOG2E; q0[3]=lo.w*LOG2E;
        q0[4]=hi.x*LOG2E; q0[5]=hi.y*LOG2E; q0[6]=hi.z*LOG2E; q0[7]=hi.w*LOG2E;
        unpack_u4(reinterpret_cast<const uint4*>(s_q[1])[lane], lo, hi);
        q1[0]=lo.x*LOG2E; q1[1]=lo.y*LOG2E; q1[2]=lo.z*LOG2E; q1[3]=lo.w*LOG2E;
        q1[4]=hi.x*LOG2E; q1[5]=hi.y*LOG2E; q1[6]=hi.z*LOG2E; q1[7]=hi.w*LOG2E;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { o0[i] = 0.0f; o1[i] = 0.0f; }
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;

    if (rank == 0 && warp_id == 0) {
        uint4 kv = reinterpret_cast<const uint4*>(s_kn)[lane];
        uint4 vv = reinterpret_cast<const uint4*>(s_vn)[lane];
        float d0 = warp_sum_xor(dot_u4_f8(kv, q0));
        m0 = d0; l0 = 1.0f; acc_v_u4(vv, 1.0f, 0.0f, o0);
        float d1 = warp_sum_xor(dot_u4_f8(kv, q1));
        m1 = d1; l1 = 1.0f; acc_v_u4(vv, 1.0f, 0.0f, o1);
    }

    int past_total = eff_len - 1;
    int t_begin = (past_total * (int)rank) / CLUSTER_C;
    int t_end = (past_total * ((int)rank + 1)) / CLUSTER_C;
    const uint4* k_head = reinterpret_cast<const uint4*>(k_cache + (size_t)kv_h * cache_cap * 256);
    const uint4* v_head = reinterpret_cast<const uint4*>(v_cache + (size_t)kv_h * cache_cap * 256);
    auto map_idx = [&](int idx) -> int { return (idx >= slot) ? (idx + 1) : idx; };

    int t = t_begin + warp_id;
    for (; t + 3 * NUM_WARPS < t_end; t += 4 * NUM_WARPS) {
        int s0 = map_idx(t), s1 = map_idx(t + NUM_WARPS), s2 = map_idx(t + 2 * NUM_WARPS), s3 = map_idx(t + 3 * NUM_WARPS);
        uint4 kv0 = ld_cs(k_head + (size_t)s0 * 32 + lane);
        uint4 kv1 = ld_cs(k_head + (size_t)s1 * 32 + lane);
        uint4 kv2 = ld_cs(k_head + (size_t)s2 * 32 + lane);
        uint4 kv3 = ld_cs(k_head + (size_t)s3 * 32 + lane);
        uint4 vv0 = ld_cs(v_head + (size_t)s0 * 32 + lane);
        uint4 vv1 = ld_cs(v_head + (size_t)s1 * 32 + lane);
        uint4 vv2 = ld_cs(v_head + (size_t)s2 * 32 + lane);
        uint4 vv3 = ld_cs(v_head + (size_t)s3 * 32 + lane);
        {
            float d0 = warp_sum_xor(dot_u4_f8(kv0, q0)), d1 = warp_sum_xor(dot_u4_f8(kv1, q0));
            float d2 = warp_sum_xor(dot_u4_f8(kv2, q0)), d3 = warp_sum_xor(dot_u4_f8(kv3, q0));
            float mn = fmaxf(m0, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            float al = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - mn);
            float p0 = fast_exp2(d0 - mn), p1 = fast_exp2(d1 - mn), p2 = fast_exp2(d2 - mn), p3 = fast_exp2(d3 - mn);
            l0 = fmaf(l0, al, (p0 + p1) + (p2 + p3)); m0 = mn;
            acc_v_u4(vv0, p0, al, o0); acc_v_u4(vv1, p1, 1.0f, o0);
            acc_v_u4(vv2, p2, 1.0f, o0); acc_v_u4(vv3, p3, 1.0f, o0);
        }
        {
            float d0 = warp_sum_xor(dot_u4_f8(kv0, q1)), d1 = warp_sum_xor(dot_u4_f8(kv1, q1));
            float d2 = warp_sum_xor(dot_u4_f8(kv2, q1)), d3 = warp_sum_xor(dot_u4_f8(kv3, q1));
            float mn = fmaxf(m1, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            float al = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - mn);
            float p0 = fast_exp2(d0 - mn), p1 = fast_exp2(d1 - mn), p2 = fast_exp2(d2 - mn), p3 = fast_exp2(d3 - mn);
            l1 = fmaf(l1, al, (p0 + p1) + (p2 + p3)); m1 = mn;
            acc_v_u4(vv0, p0, al, o1); acc_v_u4(vv1, p1, 1.0f, o1);
            acc_v_u4(vv2, p2, 1.0f, o1); acc_v_u4(vv3, p3, 1.0f, o1);
        }
    }
    for (; t + NUM_WARPS < t_end; t += 2 * NUM_WARPS) {
        int s0 = map_idx(t), s1 = map_idx(t + NUM_WARPS);
        uint4 kv0 = ld_cs(k_head + (size_t)s0 * 32 + lane);
        uint4 kv1 = ld_cs(k_head + (size_t)s1 * 32 + lane);
        uint4 vv0 = ld_cs(v_head + (size_t)s0 * 32 + lane);
        uint4 vv1 = ld_cs(v_head + (size_t)s1 * 32 + lane);
        {
            float d0 = warp_sum_xor(dot_u4_f8(kv0, q0)), d1 = warp_sum_xor(dot_u4_f8(kv1, q0));
            float mn = fmaxf(m0, fmaxf(d0, d1));
            float al = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - mn);
            float p0 = fast_exp2(d0 - mn), p1 = fast_exp2(d1 - mn);
            l0 = fmaf(l0, al, p0 + p1); m0 = mn;
            acc_v_u4(vv0, p0, al, o0); acc_v_u4(vv1, p1, 1.0f, o0);
        }
        {
            float d0 = warp_sum_xor(dot_u4_f8(kv0, q1)), d1 = warp_sum_xor(dot_u4_f8(kv1, q1));
            float mn = fmaxf(m1, fmaxf(d0, d1));
            float al = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - mn);
            float p0 = fast_exp2(d0 - mn), p1 = fast_exp2(d1 - mn);
            l1 = fmaf(l1, al, p0 + p1); m1 = mn;
            acc_v_u4(vv0, p0, al, o1); acc_v_u4(vv1, p1, 1.0f, o1);
        }
    }
    if (t < t_end) {
        int s0 = map_idx(t);
        uint4 kv = ld_cs(k_head + (size_t)s0 * 32 + lane);
        uint4 vv = ld_cs(v_head + (size_t)s0 * 32 + lane);
        {
            float d = warp_sum_xor(dot_u4_f8(kv, q0));
            float mn = fmaxf(m0, d);
            float al = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - mn);
            float p = fast_exp2(d - mn);
            l0 = fmaf(l0, al, p); m0 = mn; acc_v_u4(vv, p, al, o0);
        }
        {
            float d = warp_sum_xor(dot_u4_f8(kv, q1));
            float mn = fmaxf(m1, d);
            float al = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - mn);
            float p = fast_exp2(d - mn);
            l1 = fmaf(l1, al, p); m1 = mn; acc_v_u4(vv, p, al, o1);
        }
    }

    if (lane == 0) { sm_m[warp_id] = m0; sm_l[warp_id] = l0; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sm_o[warp_id][lane * 8 + i] = o0[i];
    __syncthreads();
    if (warp_id < 8) {
        int d = warp_id * 32 + lane;
        float mb = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) mb = fmaxf(mb, sm_m[w]);
        float lb = 0.0f, sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            float mw = sm_m[w];
            float sw = (mw == -INFINITY) ? 0.0f : fast_exp2(mw - mb);
            lb += sm_l[w] * sw; sum = fmaf(sm_o[w][d], sw, sum);
        }
        dsm_o[0][d] = sum;
        if (warp_id == 0 && lane == 0) dsm_ml[0] = make_float2(mb, lb);
    }
    __syncthreads();
    if (lane == 0) { sm_m[warp_id] = m1; sm_l[warp_id] = l1; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sm_o[warp_id][lane * 8 + i] = o1[i];
    __syncthreads();
    if (warp_id < 8) {
        int d = warp_id * 32 + lane;
        float mb = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) mb = fmaxf(mb, sm_m[w]);
        float lb = 0.0f, sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            float mw = sm_m[w];
            float sw = (mw == -INFINITY) ? 0.0f : fast_exp2(mw - mb);
            lb += sm_l[w] * sw; sum = fmaf(sm_o[w][d], sw, sum);
        }
        dsm_o[1][d] = sum;
        if (warp_id == 0 && lane == 0) dsm_ml[1] = make_float2(mb, lb);
    }
    cluster_sync();

    constexpr int D_PER_CTA = 256 / CLUSTER_C;
    constexpr int VEC4_PER_CTA = D_PER_CTA / 4;
    if (warp_id < 2) {
        int g = warp_id;
        int d_base = (int)rank * D_PER_CTA;
        uint32_t ml_base_addr = smem_u32addr(&dsm_ml[g]);
        float gm = -INFINITY, my_m = -INFINITY, my_l = 0.0f;
        if (lane < CLUSTER_C) {
            float2 ml = ld_cluster_f2(mapa_cluster(ml_base_addr, lane));
            my_m = ml.x; my_l = ml.y; gm = ml.x;
        }
        #pragma unroll
        for (int off = CLUSTER_C / 2; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, off));
        gm = __shfl_sync(0xffffffffu, gm, 0);
        float my_w = (lane < CLUSTER_C && my_m != -INFINITY) ? fast_exp2(my_m - gm) : 0.0f;
        if (lane < CLUSTER_C) s_w[g][lane] = my_w;
        float gl = (lane < CLUSTER_C) ? (my_l * my_w) : 0.0f;
        #pragma unroll
        for (int off = CLUSTER_C / 2; off > 0; off >>= 1) gl += __shfl_xor_sync(0xffffffffu, gl, off);
        gl = __shfl_sync(0xffffffffu, gl, 0);
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        __syncwarp();
        if (lane < VEC4_PER_CTA) {
            int d = d_base + lane * 4;
            uint32_t o_local_addr = smem_u32addr(&dsm_o[g][d]);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < CLUSTER_C; ++r) {
                float w = s_w[g][r];
                if (w > 0.0f) {
                    float4 v = ld_cluster_f4(mapa_cluster(o_local_addr, r));
                    a0 = fmaf(v.x, w, a0); a1 = fmaf(v.y, w, a1);
                    a2 = fmaf(v.z, w, a2); a3 = fmaf(v.w, w, a3);
                }
            }
            __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l);
            uint2* dst2 = reinterpret_cast<uint2*>(out + (size_t)(q_base + g) * 256 + d);
            *dst2 = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
        }
    }
    cluster_sync();
}

}

extern "C" __global__ void __launch_bounds__(352)
gemma4_tk_embed_rmsnorm_pdl(
    const int32_t* __restrict__ token_id,
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ normed_out
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    __shared__ float sm[11];
    int idx = threadIdx.x;
    int32_t tid = *token_id;
    const uint4* src = reinterpret_cast<const uint4*>(embed_table + (size_t)tid * HIDDEN_SIZE);
    const __nv_bfloat162 sc2 = __float2bfloat162_rn(EMBED_SCALE);
    uint4 v = src[idx];
    __nv_bfloat162 b0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.x), sc2);
    __nv_bfloat162 b1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.y), sc2);
    __nv_bfloat162 b2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.z), sc2);
    __nv_bfloat162 b3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.w), sc2);
    uint4 scaled{*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
                 *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3)};
    reinterpret_cast<uint4*>(residual_out)[idx] = scaled;
    float xf[8], wf[8], of[8];
    unpack_u4_arr(scaled, xf);
    float inv = rsqrtf(block_reduce_sum_1bar_11w(sum8_sq(xf), sm) * (1.0f / 2816.0f) + RMS_EPS);
    unpack_u4_arr(reinterpret_cast<const uint4*>(norm_w)[idx], wf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) of[j] = xf[j] * inv * wf[j];
    reinterpret_cast<uint4*>(normed_out)[idx] = pack_arr_u4(of);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_tk_qkv_sliding_1w4_pdl(
    const __nv_bfloat16* __restrict__ W_qkv,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y_qkv,
    int N
) {
    using namespace gemma4_tk_internal;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_qkv + (size_t)row * HIDDEN_SIZE);
    uint4 wp0 = ld_cs(w_row + lane);
    pdl_wait();
    pdl_trigger();
    const uint4* xu = reinterpret_cast<const uint4*>(x);
    float a0 = 0.0f, a1 = 0.0f;
    {
        float4 xl, xh;
        unpack_u4(ld_ca(xu + lane), xl, xh);
        fma8(wp0, xl, xh, a0, a1);
    }
    #pragma unroll
    for (int k = 1; k < 11; k += 2) {
        uint4 w0 = ld_cs(w_row + k * 32 + lane);
        uint4 w1 = ld_cs(w_row + (k + 1) * 32 + lane);
        float4 xl0, xh0, xl1, xh1;
        unpack_u4(ld_ca(xu + k * 32 + lane), xl0, xh0);
        unpack_u4(ld_ca(xu + (k + 1) * 32 + lane), xl1, xh1);
        fma8(w0, xl0, xh0, a0, a1);
        fma8(w1, xl1, xh1, a0, a1);
    }
    float s = warp_sum(a0 + a1);
    if (lane == 0) y_qkv[row] = __float2bfloat16(s);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_tk_qk_global_1w4_1152_pdl(
    const __nv_bfloat16* __restrict__ W_qk,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y_qk
) {
    using namespace gemma4_tk_internal;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r0 = blockIdx.x * 4 + warp_id;
    int r1 = r0 + 4608;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_qk);
    uint4 wp0 = ld_cs(W_u4 + (size_t)r0 * VEC_K + lane);
    pdl_wait();
    pdl_trigger();
    const uint4* xu = reinterpret_cast<const uint4*>(x);
    {
        const uint4* rp = W_u4 + (size_t)r0 * VEC_K + lane;
        float a0 = 0.0f, a1 = 0.0f;
        {
            float4 xl, xh;
            unpack_u4(ld_ca(xu + lane), xl, xh);
            fma8(wp0, xl, xh, a0, a1);
        }
        #pragma unroll
        for (int k = 1; k < 11; k += 2) {
            uint4 w0 = ld_cs(rp + k * 32);
            uint4 w1 = ld_cs(rp + (k + 1) * 32);
            float4 xl0, xh0, xl1, xh1;
            unpack_u4(ld_ca(xu + k * 32 + lane), xl0, xh0);
            unpack_u4(ld_ca(xu + (k + 1) * 32 + lane), xl1, xh1);
            fma8(w0, xl0, xh0, a0, a1);
            fma8(w1, xl1, xh1, a0, a1);
        }
        float s = warp_sum(a0 + a1);
        if (lane == 0) y_qk[r0] = __float2bfloat16(s);
    }
    {
        const uint4* rp = W_u4 + (size_t)r1 * VEC_K + lane;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 10; k += 2) {
            uint4 w0 = ld_cs(rp + k * 32);
            uint4 w1 = ld_cs(rp + (k + 1) * 32);
            float4 xl0, xh0, xl1, xh1;
            unpack_u4(ld_ca(xu + k * 32 + lane), xl0, xh0);
            unpack_u4(ld_ca(xu + (k + 1) * 32 + lane), xl1, xh1);
            fma8(w0, xl0, xh0, a0, a1);
            fma8(w1, xl1, xh1, a0, a1);
        }
        {
            float4 xl, xh;
            unpack_u4(ld_ca(xu + 10 * 32 + lane), xl, xh);
            fma8(ld_cs(rp + 10 * 32), xl, xh, a0, a1);
        }
        float s = warp_sum(a0 + a1);
        if (lane == 0) y_qk[r1] = __float2bfloat16(s);
    }
}

extern "C" __global__ void __launch_bounds__(512)
gemma4_tk_qkvn_attn_d256_cl8_16w_pdl(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ d_pos,
    int cache_cap,
    int sliding_window
) {
    gemma4_tk_internal::qkvn_attn_d256_cl8_impl<16>(
        q_raw, k_raw, v_raw, q_norm_w, k_norm_w, inv_freq,
        k_cache, v_cache, out, d_pos, cache_cap, sliding_window);
}


extern "C" __global__ void __launch_bounds__(256)
gemma4_tk_qkvn_rope_append_d512_keqv_pdl(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int* __restrict__ d_pos,
    int cache_cap
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int hb = blockIdx.x;
    int pos = *d_pos;
    __shared__ float ws[8];

    if (hb < 16) {
        const __nv_bfloat16* src = q_raw + (size_t)hb * 512;
        __nv_bfloat16* dst = q_out + (size_t)hb * 512;
        float x0 = __bfloat162float(src[tid]);
        float x1 = __bfloat162float(src[tid + 256]);
        float sq = warp_sum_xor(x0 * x0 + x1 * x1);
        if (lane == 0) ws[warp_id] = sq;
        __syncthreads();
        float inv = rsqrtf(warp_sum_xor((lane < 8) ? ws[lane] : 0.0f) * (1.0f / 512.0f) + RMS_EPS);
        __nv_bfloat16 bn0 = __float2bfloat16(x0 * inv * __bfloat162float(q_norm_w[tid]));
        __nv_bfloat16 bn1 = __float2bfloat16(x1 * inv * __bfloat162float(q_norm_w[tid + 256]));
        __nv_bfloat16 bo0 = bn0, bo1 = bn1;
        if (tid < 64) {
            float s, c;
            __sincosf((float)pos * inv_freq[tid], &s, &c);
            __nv_bfloat16 bc = __float2bfloat16(c);
            __nv_bfloat16 bs = __float2bfloat16(s);
            bo0 = __hsub(__hmul(bn0, bc), __hmul(bn1, bs));
            bo1 = __hadd(__hmul(bn1, bc), __hmul(bn0, bs));
        }
        dst[tid] = bo0;
        dst[tid + 256] = bo1;
        return;
    }
    int kvb = hb - 16;
    const __nv_bfloat16* src = k_raw + (size_t)kvb * 512;
    float x0 = __bfloat162float(src[tid]);
    float x1 = __bfloat162float(src[tid + 256]);
    float sq = warp_sum_xor(x0 * x0 + x1 * x1);
    if (lane == 0) ws[warp_id] = sq;
    __syncthreads();
    float inv = rsqrtf(warp_sum_xor((lane < 8) ? ws[lane] : 0.0f) * (1.0f / 512.0f) + RMS_EPS);
    float v0 = x0 * inv, v1 = x1 * inv;
    size_t kvo = ((size_t)kvb * cache_cap + pos) * 512;
    v_cache[kvo + tid] = __float2bfloat16(v0);
    v_cache[kvo + tid + 256] = __float2bfloat16(v1);
    __nv_bfloat16 bn0 = __float2bfloat16(v0 * __bfloat162float(k_norm_w[tid]));
    __nv_bfloat16 bn1 = __float2bfloat16(v1 * __bfloat162float(k_norm_w[tid + 256]));
    __nv_bfloat16 bk0 = bn0, bk1 = bn1;
    if (tid < 64) {
        float s, c;
        __sincosf((float)pos * inv_freq[tid], &s, &c);
        __nv_bfloat16 bc = __float2bfloat16(c);
        __nv_bfloat16 bs = __float2bfloat16(s);
        bk0 = __hsub(__hmul(bn0, bc), __hmul(bn1, bs));
        bk1 = __hadd(__hmul(bn1, bc), __hmul(bn0, bs));
    }
    k_cache[kvo + tid] = bk0;
    k_cache[kvo + tid + 256] = bk1;
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_tk_decode_attn_d512_tc_s1_pdl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ partial_o,
    float2* __restrict__ partial_ml,
    const int* __restrict__ d_pos,
    int cache_cap,
    int max_splits
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    constexpr int TILE_KV = 16;
    constexpr int HEAD_DIM = 512, GQA_GROUP = 8, WARPS_D = 4, NUM_THREADS = 128;
    constexpr int D_PER_WARP = 128, CHUNKS_D = 64, K_STEPS_Q = 8;
    constexpr int N_TILES_S = 2, K_STEPS_V = 1, N_TILES_O = 16, STAGES = 3;

    int kv_h = blockIdx.x, split_id = blockIdx.y, tid = threadIdx.x;
    int warp_d = tid >> 5, lane_id = tid & 31, group_id = lane_id >> 2, tid_in_group = lane_id & 3;
    int d_offset = warp_d * D_PER_WARP;

    int seq_len = (*d_pos) + 1;
    int active_splits = (seq_len + 15) / 16;
    if (active_splits < 1) active_splits = 1;
    if (active_splits > max_splits) active_splits = max_splits;
    if (split_id >= active_splits) return;

    int t_begin = (seq_len * split_id) / active_splits;
    int t_end = (seq_len * (split_id + 1)) / active_splits;

    int q_h = kv_h * GQA_GROUP + group_id;
    const uint32_t* q_row_u32 = reinterpret_cast<const uint32_t*>(q + (size_t)q_h * HEAD_DIM + d_offset);
    uint32_t q_frag[K_STEPS_Q][2];
    #pragma unroll
    for (int ks = 0; ks < K_STEPS_Q; ++ks) {
        q_frag[ks][0] = q_row_u32[ks * 8 + tid_in_group];
        q_frag[ks][1] = q_row_u32[ks * 8 + 4 + tid_in_group];
    }

    float o_acc[N_TILES_O][2];
    #pragma unroll
    for (int n = 0; n < N_TILES_O; ++n) { o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; }
    float m_val = -INFINITY, l_val = 0.0f;

    extern __shared__ char gemma4_tk_tc_smem[];
    constexpr int STAGE_U4 = TILE_KV * CHUNKS_D;
    uint4* k_smem = reinterpret_cast<uint4*>(gemma4_tk_tc_smem);
    uint4* v_smem = k_smem + STAGES * STAGE_U4;
    float* s_smem = reinterpret_cast<float*>(v_smem + STAGES * STAGE_U4);

    const uint4* k_head = reinterpret_cast<const uint4*>(k_cache + (size_t)kv_h * cache_cap * HEAD_DIM);
    const uint4* v_head = reinterpret_cast<const uint4*>(v_cache + (size_t)kv_h * cache_cap * HEAD_DIM);

    auto issue_tile = [&](int stage, int tile_t) {
        uint4* k_dst = k_smem + stage * STAGE_U4;
        uint4* v_dst = v_smem + stage * STAGE_U4;
        #pragma unroll
        for (int idx = tid; idx < STAGE_U4; idx += NUM_THREADS) {
            int row = idx / CHUNKS_D, col = idx % CHUNKS_D, g_t = tile_t + row;
            bool valid = (g_t < t_end);
            int sw_col = swizzle_chunk(row, col);
            cp_async_cg_16(&k_dst[row * CHUNKS_D + sw_col], valid ? (k_head + (size_t)g_t * CHUNKS_D + col) : k_head, valid);
            cp_async_cg_16(&v_dst[row * CHUNKS_D + sw_col], valid ? (v_head + (size_t)g_t * CHUNKS_D + col) : v_head, valid);
        }
        cp_async_commit();
    };

    int k_ld_row = ((lane_id >> 4) * 8) + (lane_id & 7), k_ld_c_off = (lane_id >> 3) & 1;
    int v_ld_row_off = lane_id & 15, v_ld_c_off = lane_id >> 4;
    int num_tiles = (t_end - t_begin + TILE_KV - 1) / TILE_KV;
    if (num_tiles > 0) issue_tile(0, t_begin);
    if (num_tiles > 1) issue_tile(1, t_begin + TILE_KV);

    int cur_stage = 0, next_pref_stage = 2;
    for (int tile = 0; tile < num_tiles; ++tile) {
        if (tile + 1 < num_tiles) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        const uint4* k_cur = k_smem + cur_stage * STAGE_U4;
        const uint4* v_cur = v_smem + cur_stage * STAGE_U4;
        float s_acc[N_TILES_S][2];
        #pragma unroll
        for (int nt = 0; nt < N_TILES_S; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS_Q; ++ks) {
            int k_chunk = (d_offset + ks * 16) / 8;
            uint32_t a0 = q_frag[ks][0], a2 = q_frag[ks][1];
            #pragma unroll
            for (int nt = 0; nt < N_TILES_S; nt += 2) {
                int kr = nt * 8 + k_ld_row;
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &k_cur[kr * CHUNKS_D + swizzle_chunk(kr, k_chunk + k_ld_c_off)]);
                float z2 = 0.0f, z3 = 0.0f;
                mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], z2, z3, a0, 0u, a2, 0u, b0, b1);
                z2 = 0.0f; z3 = 0.0f;
                mma_m16n8k16_bf16(s_acc[nt + 1][0], s_acc[nt + 1][1], z2, z3, a0, 0u, a2, 0u, b2, b3);
            }
        }
        constexpr int S_STRIDE = N_TILES_S * 2 * 32;
        float* s_dst = s_smem + warp_d * S_STRIDE;
        #pragma unroll
        for (int nt = 0; nt < N_TILES_S; ++nt) {
            s_dst[(nt * 2 + 0) * 32 + lane_id] = s_acc[nt][0];
            s_dst[(nt * 2 + 1) * 32 + lane_id] = s_acc[nt][1];
        }
        __syncthreads();
        if (tile + 2 < num_tiles) {
            issue_tile(next_pref_stage, t_begin + (tile + 2) * TILE_KV);
            next_pref_stage = (next_pref_stage == 2) ? 0 : (next_pref_stage + 1);
        }
        int tile_t = t_begin + tile * TILE_KV;
        int tile_len = (t_end - tile_t < TILE_KV) ? (t_end - tile_t) : TILE_KV;
        float mt = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < N_TILES_S; ++nt) {
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int wd = 0; wd < WARPS_D; ++wd) {
                sum0 += s_smem[wd * S_STRIDE + (nt * 2 + 0) * 32 + lane_id];
                sum1 += s_smem[wd * S_STRIDE + (nt * 2 + 1) * 32 + lane_id];
            }
            int k0 = nt * 8 + 2 * tid_in_group;
            s_acc[nt][0] = (k0 < tile_len) ? (sum0 * LOG2E) : -INFINITY;
            s_acc[nt][1] = (k0 + 1 < tile_len) ? (sum1 * LOG2E) : -INFINITY;
            mt = fmaxf(mt, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        }
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        float m_new = fmaxf(m_val, mt);
        float alpha = (m_val == -INFINITY || m_new == m_val) ? 1.0f : fast_exp2(m_val - m_new);
        float m_safe = (m_new == -INFINITY) ? 0.0f : m_new;
        #pragma unroll
        for (int n = 0; n < N_TILES_O; ++n) { o_acc[n][0] *= alpha; o_acc[n][1] *= alpha; }
        float lt = 0.0f;
        uint32_t p_reg[K_STEPS_V][2];
        #pragma unroll
        for (int ks = 0; ks < K_STEPS_V; ++ks) {
            int nt0 = ks * 2, nt1 = ks * 2 + 1;
            float p00 = fast_exp2(s_acc[nt0][0] - m_safe), p01 = fast_exp2(s_acc[nt0][1] - m_safe);
            float p20 = fast_exp2(s_acc[nt1][0] - m_safe), p21 = fast_exp2(s_acc[nt1][1] - m_safe);
            lt += (p00 + p01) + (p20 + p21);
            p_reg[ks][0] = pack_bf16x2(p00, p01);
            p_reg[ks][1] = pack_bf16x2(p20, p21);
        }
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        l_val = fmaf(l_val, alpha, lt);
        m_val = m_new;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS_V; ++ks) {
            int vr = ks * 16 + v_ld_row_off;
            uint32_t pa0 = p_reg[ks][0], pa2 = p_reg[ks][1];
            #pragma unroll
            for (int nt = 0; nt < N_TILES_O; nt += 2) {
                int d_chunk = (d_offset + nt * 8) / 8;
                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &v_cur[vr * CHUNKS_D + swizzle_chunk(vr, d_chunk + v_ld_c_off)]);
                float z2 = 0.0f, z3 = 0.0f;
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], z2, z3, pa0, 0u, pa2, 0u, vb0, vb1);
                z2 = 0.0f; z3 = 0.0f;
                mma_m16n8k16_bf16(o_acc[nt + 1][0], o_acc[nt + 1][1], z2, z3, pa0, 0u, pa2, 0u, vb2, vb3);
            }
        }
        cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    }
    size_t slot_idx = (size_t)q_h * max_splits + split_id;
    float* dst = partial_o + slot_idx * HEAD_DIM;
    #pragma unroll
    for (int n = 0; n < N_TILES_O; ++n) {
        int col = d_offset + n * 8 + 2 * tid_in_group;
        *reinterpret_cast<float2*>(dst + col) = make_float2(o_acc[n][0], o_acc[n][1]);
    }
    if (warp_d == 0 && tid_in_group == 0) partial_ml[slot_idx] = make_float2(m_val, l_val);
}

extern "C" __global__ void __launch_bounds__(128, 1)
gemma4_tk_decode_attn_d512_s2_pdl(
    const float* __restrict__ partial_o,
    const float2* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ d_pos,
    int max_splits
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    int q_h = blockIdx.x;
    int d_block = blockIdx.y;
    int tid = threadIdx.x;
    int d2 = d_block * blockDim.x + tid;
    int seq_len = (*d_pos) + 1;
    int active_splits = (seq_len + 15) / 16;
    if (active_splits < 1) active_splits = 1;
    if (active_splits > max_splits) active_splits = max_splits;

    const float2* ml_base = partial_ml + (size_t)q_h * max_splits;
    const float2* o_base = reinterpret_cast<const float2*>(partial_o + (size_t)q_h * max_splits * 512);
    __shared__ float s_w[128], s_m[128], s_l[128], sm_red[4];

    float lm = -INFINITY;
    for (int s = tid; s < active_splits; s += 128) {
        float2 ml = ml_base[s];
        s_m[s] = ml.x;
        s_l[s] = ml.y;
        lm = fmaxf(lm, ml.x);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, off));
    if ((tid & 31) == 0) sm_red[tid >> 5] = lm;
    __syncthreads();
    lm = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));

    float ll = 0.0f;
    for (int s = tid; s < active_splits; s += 128) {
        float ms = s_m[s];
        float w = (ms == -INFINITY) ? 0.0f : fast_exp2(ms - lm);
        s_w[s] = w;
        ll += s_l[s] * w;
    }
    ll = warp_sum_xor(ll);
    if ((tid & 31) == 0) sm_red[tid >> 5] = ll;
    __syncthreads();
    float tot_l = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;

    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < active_splits; ++s) {
        float w = s_w[s];
        float2 v = o_base[(size_t)s * 256 + d2];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
    }
    reinterpret_cast<__nv_bfloat162*>(out + (size_t)q_h * 512)[d2] = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
}

extern "C" __global__ void __launch_bounds__(256, 4)
gemma4_tk_oproj_sliding_528_pdl(
    const __nv_bfloat16* __restrict__ W_o,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y
) {
    using namespace gemma4_tk_internal;
    constexpr int K_VEC = 512;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int total_blocks = gridDim.x;
    int rem = HIDDEN_SIZE - 5 * total_blocks;
    int r_beg = blockIdx.x * 5 + (blockIdx.x < rem ? blockIdx.x : rem);
    int r_cnt = 5 + (blockIdx.x < rem ? 1 : 0);

    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_o);
    uint4 wc0 = ld_cs(W_u4 + (size_t)r_beg * K_VEC + tid);
    uint4 wc1 = ld_cs(W_u4 + (size_t)r_beg * K_VEC + tid + 256);
    uint4 wn0 = ld_cs(W_u4 + (size_t)(r_beg + 1) * K_VEC + tid);
    uint4 wn1 = ld_cs(W_u4 + (size_t)(r_beg + 1) * K_VEC + tid + 256);
    pdl_wait();
    pdl_trigger();

    const uint4* xu = reinterpret_cast<const uint4*>(x);
    uint4 xr0 = ld_ca(xu + tid);
    uint4 xr1 = ld_ca(xu + tid + 256);
    __shared__ float sm[6][8];

    for (int r = 0; r < r_cnt; ++r) {
        float a0 = 0.0f, a1 = 0.0f;
        fma8_u4(wc0, xr0, a0, a1);
        fma8_u4(wc1, xr1, a0, a1);
        uint4 wf0, wf1;
        if (r + 2 < r_cnt) {
            const uint4* wr = W_u4 + (size_t)(r_beg + r + 2) * K_VEC;
            wf0 = ld_cs(wr + tid);
            wf1 = ld_cs(wr + tid + 256);
        }
        float s = warp_sum(a0 + a1);
        if (lane == 0) sm[r][warp_id] = s;
        wc0 = wn0; wc1 = wn1;
        if (r + 2 < r_cnt) { wn0 = wf0; wn1 = wf1; }
    }
    __syncthreads();
    if (warp_id < r_cnt) {
        float v = (lane < 8) ? sm[warp_id][lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) y[r_beg + warp_id] = __float2bfloat16(v);
    }
}

extern "C" __global__ void __launch_bounds__(512)
gemma4_tk_oproj_global_pdl(
    const __nv_bfloat16* __restrict__ W_o,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y
) {
    using namespace gemma4_tk_internal;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x;
    if (row >= HIDDEN_SIZE) return;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_o + (size_t)row * 8192);
    uint4 w0 = ld_cs(w_row + tid);
    pdl_wait();
    pdl_trigger();
    const uint4* xu = reinterpret_cast<const uint4*>(x);
    float a0 = 0.0f, a1 = 0.0f;
    uint4 w1 = ld_cs(w_row + tid + 512);
    float4 xl0, xh0, xl1, xh1;
    unpack_u4(ld_ca(xu + tid), xl0, xh0);
    unpack_u4(ld_ca(xu + tid + 512), xl1, xh1);
    fma8(w0, xl0, xh0, a0, a1);
    fma8(w1, xl1, xh1, a0, a1);
    float s = warp_sum(a0 + a1);
    __shared__ float sm[16];
    if (lane == 0) sm[warp_id] = s;
    __syncthreads();
    if (warp_id == 0) {
        float v = warp_sum((lane < 16) ? sm[lane] : 0.0f);
        if (lane == 0) y[row] = __float2bfloat16(v);
    }
}

extern "C" __global__ void __launch_bounds__(352)
gemma4_tk_boundary_a_pdl(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ w_post_attn,
    const __nv_bfloat16* __restrict__ w_pre_ffn,
    const __nv_bfloat16* __restrict__ w_pre_ffn_2,
    const __nv_bfloat16* __restrict__ w_router_scale,
    __nv_bfloat16* __restrict__ out_mlp,
    __nv_bfloat16* __restrict__ out_moe,
    __nv_bfloat16* __restrict__ out_router
) {
    using namespace gemma4_tk_internal;
    int idx = threadIdx.x;
    uint4 wpa_u = ld_ca(reinterpret_cast<const uint4*>(w_post_attn) + idx);
    uint4 rv = ld_ca(reinterpret_cast<const uint4*>(residual) + idx);
    uint4 w1_u = ld_ca(reinterpret_cast<const uint4*>(w_pre_ffn) + idx);
    uint4 w2_u = ld_ca(reinterpret_cast<const uint4*>(w_pre_ffn_2) + idx);
    uint4 wr = ld_ca(reinterpret_cast<const uint4*>(w_router_scale) + idx);
    pdl_wait();
    pdl_trigger();

    __shared__ float sm0[11], sm1[11];
    float af[8], wpa[8], pf[8];
    unpack_u4_arr(reinterpret_cast<const uint4*>(attn_out)[idx], af);
    float inv_a = rsqrtf(block_reduce_sum_1bar_11w(sum8_sq(af), sm0) * (1.0f / 2816.0f) + RMS_EPS);
    unpack_u4_arr(wpa_u, wpa);
    #pragma unroll
    for (int j = 0; j < 8; ++j) pf[j] = af[j] * inv_a * wpa[j];
    uint4 post_u4 = pack_arr_u4(pf);

    __nv_bfloat162 s0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.x));
    __nv_bfloat162 s1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.y));
    __nv_bfloat162 s2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.z));
    __nv_bfloat162 s3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.w));
    uint4 nres{*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1),
               *reinterpret_cast<uint32_t*>(&s2), *reinterpret_cast<uint32_t*>(&s3)};
    reinterpret_cast<uint4*>(residual)[idx] = nres;

    float rf[8];
    unpack_u4_arr(nres, rf);
    float inv_r = rsqrtf(block_reduce_sum_1bar_11w(sum8_sq(rf), sm1) * (1.0f / 2816.0f) + RMS_EPS);

    float w1[8], o1[8], w2[8], o2[8], rn[8];
    unpack_u4_arr(w1_u, w1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { rn[j] = rf[j] * inv_r; o1[j] = rn[j] * w1[j]; }
    reinterpret_cast<uint4*>(out_mlp)[idx] = pack_arr_u4(o1);

    unpack_u4_arr(w2_u, w2);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o2[j] = rn[j] * w2[j];
    reinterpret_cast<uint4*>(out_moe)[idx] = pack_arr_u4(o2);

    uint4 rn_u4 = pack_arr_u4(rn);
    __nv_bfloat162 m0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rn_u4.x), *reinterpret_cast<const __nv_bfloat162*>(&wr.x));
    __nv_bfloat162 m1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rn_u4.y), *reinterpret_cast<const __nv_bfloat162*>(&wr.y));
    __nv_bfloat162 m2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rn_u4.z), *reinterpret_cast<const __nv_bfloat162*>(&wr.z));
    __nv_bfloat162 m3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rn_u4.w), *reinterpret_cast<const __nv_bfloat162*>(&wr.w));
    uint4 mu{*reinterpret_cast<uint32_t*>(&m0), *reinterpret_cast<uint32_t*>(&m1),
             *reinterpret_cast<uint32_t*>(&m2), *reinterpret_cast<uint32_t*>(&m3)};
    float mf[8];
    unpack_u4_arr(mu, mf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) mf[j] *= ROUTER_INV_SQRT_H;
    reinterpret_cast<uint4*>(out_router)[idx] = pack_arr_u4(mf);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_tk_dense_gate_up_geglu_pdl(
    const __nv_bfloat16* __restrict__ W_gate,
    const __nv_bfloat16* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int base_row = blockIdx.x * 2;
    if (base_row >= DENSE_INTER) return;
    const uint4* wg0 = reinterpret_cast<const uint4*>(W_gate + (size_t)base_row * HIDDEN_SIZE);
    const uint4* wg1 = reinterpret_cast<const uint4*>(W_gate + (size_t)(base_row + 1) * HIDDEN_SIZE);
    const uint4* wu0 = reinterpret_cast<const uint4*>(W_up + (size_t)base_row * HIDDEN_SIZE);
    const uint4* wu1 = reinterpret_cast<const uint4*>(W_up + (size_t)(base_row + 1) * HIDDEN_SIZE);
    const uint4* xu = reinterpret_cast<const uint4*>(x);
    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    float gb0 = 0.0f, gb1 = 0.0f, ub0 = 0.0f, ub1 = 0.0f;
    {
        float4 xl0, xh0, xl1, xh1;
        unpack_u4(ld_ca(xu + tid), xl0, xh0);
        unpack_u4(ld_ca(xu + tid + 128), xl1, xh1);
        uint4 a0 = ld_cs(wg0 + tid), b0 = ld_cs(wu0 + tid), c0 = ld_cs(wg1 + tid), d0 = ld_cs(wu1 + tid);
        uint4 a1 = ld_cs(wg0 + tid + 128), b1 = ld_cs(wu0 + tid + 128), c1 = ld_cs(wg1 + tid + 128), d1 = ld_cs(wu1 + tid + 128);
        fma8(a0, xl0, xh0, ga0, ga1); fma8(b0, xl0, xh0, ua0, ua1);
        fma8(c0, xl0, xh0, gb0, gb1); fma8(d0, xl0, xh0, ub0, ub1);
        fma8(a1, xl1, xh1, ga0, ga1); fma8(b1, xl1, xh1, ua0, ua1);
        fma8(c1, xl1, xh1, gb0, gb1); fma8(d1, xl1, xh1, ub0, ub1);
    }
    if (tid < 96) {
        int k = tid + 256;
        float4 xl, xh;
        unpack_u4(ld_ca(xu + k), xl, xh);
        uint4 a = ld_cs(wg0 + k), b = ld_cs(wu0 + k), c = ld_cs(wg1 + k), d = ld_cs(wu1 + k);
        fma8(a, xl, xh, ga0, ga1); fma8(b, xl, xh, ua0, ua1);
        fma8(c, xl, xh, gb0, gb1); fma8(d, xl, xh, ub0, ub1);
    }
    __shared__ float smg[2][4], smu[2][4];
    float sg0 = warp_sum(ga0 + ga1), su0 = warp_sum(ua0 + ua1);
    float sg1 = warp_sum(gb0 + gb1), su1 = warp_sum(ub0 + ub1);
    if (lane == 0) { smg[0][warp_id] = sg0; smu[0][warp_id] = su0; smg[1][warp_id] = sg1; smu[1][warp_id] = su1; }
    __syncthreads();
    if (warp_id < 2) {
        float vg = warp_sum((lane < 4) ? smg[warp_id][lane] : 0.0f);
        float vu = warp_sum((lane < 4) ? smu[warp_id][lane] : 0.0f);
        if (lane == 0) y[base_row + warp_id] = __float2bfloat16(gelu_tanh(vg) * vu);
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_tk_dense_down_pdl(
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int base_row = blockIdx.x * 2;
    if (base_row >= HIDDEN_SIZE) return;
    const uint4* w0p = reinterpret_cast<const uint4*>(W_down + (size_t)base_row * DENSE_INTER);
    const uint4* w1p = reinterpret_cast<const uint4*>(W_down + (size_t)(base_row + 1) * DENSE_INTER);
    const uint4* xu = reinterpret_cast<const uint4*>(x);
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    {
        float4 xl0, xh0, xl1, xh1;
        unpack_u4(ld_ca(xu + tid), xl0, xh0);
        unpack_u4(ld_ca(xu + tid + 128), xl1, xh1);
        uint4 v00 = ld_cs(w0p + tid), v01 = ld_cs(w0p + tid + 128);
        uint4 v10 = ld_cs(w1p + tid), v11 = ld_cs(w1p + tid + 128);
        fma8(v00, xl0, xh0, a0, a1); fma8(v10, xl0, xh0, b0, b1);
        fma8(v01, xl1, xh1, a0, a1); fma8(v11, xl1, xh1, b0, b1);
    }
    if (tid < 8) {
        int k = tid + 256;
        float4 xl, xh;
        unpack_u4(ld_ca(xu + k), xl, xh);
        uint4 v0 = ld_cs(w0p + k), v1 = ld_cs(w1p + k);
        fma8(v0, xl, xh, a0, a1); fma8(v1, xl, xh, b0, b1);
    }
    __shared__ float sm[2][4];
    float s0 = warp_sum(a0 + a1), s1 = warp_sum(b0 + b1);
    if (lane == 0) { sm[0][warp_id] = s0; sm[1][warp_id] = s1; }
    __syncthreads();
    if (warp_id < 2) {
        float v = warp_sum((lane < 4) ? sm[warp_id][lane] : 0.0f);
        if (lane == 0) y[base_row + warp_id] = __float2bfloat16(v);
    }
}

extern "C" __global__ void __launch_bounds__(352)
gemma4_tk_moe_router_32blk_pdl(
    const __nv_bfloat16* __restrict__ x_router,
    const __nv_bfloat16* __restrict__ router_proj,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    float* __restrict__ logits_scratch,
    int32_t* __restrict__ done_counter,
    int32_t* __restrict__ top_k_idx,
    float* __restrict__ top_k_weights
) {
    using namespace gemma4_tk_internal;
    __shared__ float sm[4][11];
    __shared__ int is_last;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int e_base = blockIdx.x * 4;
    const uint4* W = reinterpret_cast<const uint4*>(router_proj);
    uint4 w0 = ld_cs(W + (size_t)e_base * VEC_K + tid);
    uint4 w1 = ld_cs(W + (size_t)(e_base + 1) * VEC_K + tid);
    pdl_wait();
    pdl_trigger();
    uint4 w2 = ld_cs(W + (size_t)(e_base + 2) * VEC_K + tid);
    uint4 w3 = ld_cs(W + (size_t)(e_base + 3) * VEC_K + tid);
    float4 xl, xh;
    unpack_u4(ld_ca(reinterpret_cast<const uint4*>(x_router) + tid), xl, xh);
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f, c0 = 0.0f, c1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
    fma8(w0, xl, xh, a0, a1); fma8(w1, xl, xh, b0, b1);
    fma8(w2, xl, xh, c0, c1); fma8(w3, xl, xh, d0, d1);
    float s0 = warp_sum(a0 + a1), s1 = warp_sum(b0 + b1), s2 = warp_sum(c0 + c1), s3 = warp_sum(d0 + d1);
    if (lane == 0) { sm[0][warp_id] = s0; sm[1][warp_id] = s1; sm[2][warp_id] = s2; sm[3][warp_id] = s3; }
    __syncthreads();
    if (warp_id == 0 && lane < 4) {
        float tot = sm[lane][0]+sm[lane][1]+sm[lane][2]+sm[lane][3]+sm[lane][4]+
                    sm[lane][5]+sm[lane][6]+sm[lane][7]+sm[lane][8]+sm[lane][9]+sm[lane][10];
        logits_scratch[e_base + lane] = __bfloat162float(__float2bfloat16(tot));
    }
    __syncthreads();
    if (tid == 0) {
        int finished = atomic_add_acq_rel_gpu(done_counter, 1) + 1;
        is_last = (finished == 32);
        if (is_last) store_relaxed_gpu_i32(done_counter, 0);
    }
    __syncthreads();
    if (is_last && warp_id == 0) warp_top8_softmax_impl(logits_scratch, per_expert_scale, top_k_idx, top_k_weights, lane);
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_tk_moe_gate_up_gelu_pdl(
    const __nv_bfloat16* __restrict__ x_norm2,
    const __nv_bfloat16* __restrict__ gate_up_proj,
    const int32_t* __restrict__ top_k_idx,
    __nv_bfloat16* __restrict__ h_act
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int j = blockIdx.x * 8 + warp_id;
    int expert = top_k_idx[slot];
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_norm2);
    const size_t ebase = (size_t)expert * MOE_GATE_UP * VEC_K;
    const uint4* g_row = reinterpret_cast<const uint4*>(gate_up_proj) + ebase + (size_t)j * VEC_K;
    const uint4* u_row = g_row + (size_t)MOE_INTER * VEC_K;
    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 11; ++k) {
        int idx = k * 32 + lane;
        uint4 xv = ld_ca(x_u4 + idx);
        g_acc = dot_u4(ld_cs(g_row + idx), xv, g_acc);
        u_acc = dot_u4(ld_cs(u_row + idx), xv, u_acc);
    }
    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) h_act[slot * MOE_INTER + j] = __float2bfloat16(gelu_tanh(g_acc) * u_acc);
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_tk_moe_down_ring_pdl(
    const __nv_bfloat16* __restrict__ h_act,
    const __nv_bfloat16* __restrict__ down_proj,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_weights,
    __nv_bfloat16* __restrict__ y_out
) {
    using namespace gemma4_tk_internal;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + warp_id;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(h_act);
    const uint4* d_u4 = reinterpret_cast<const uint4*>(down_proj);
    int ex[TOP_K];
    float wt[TOP_K];
    #pragma unroll
    for (int s = 0; s < TOP_K; ++s) { ex[s] = top_k_idx[s]; wt[s] = top_k_weights[s]; }
    const uint4* r0 = d_u4 + ((size_t)ex[0] * HIDDEN_SIZE + r) * MOE_INTER_VEC;
    const uint4* r1 = d_u4 + ((size_t)ex[1] * HIDDEN_SIZE + r) * MOE_INTER_VEC;
    uint4 a0 = ld_cs(r0 + lane), a1 = ld_cs(r0 + 32 + lane), a2 = (lane < 24) ? ld_cs(r0 + 64 + lane) : uint4{0u, 0u, 0u, 0u};
    uint4 b0 = ld_cs(r1 + lane), b1 = ld_cs(r1 + 32 + lane), b2 = (lane < 24) ? ld_cs(r1 + 64 + lane) : uint4{0u, 0u, 0u, 0u};
    pdl_wait();
    pdl_trigger();
    float total = 0.0f;
    #pragma unroll
    for (int s = 0; s < TOP_K; ++s) {
        uint4 c0, c1, c2;
        if (s + 2 < TOP_K) {
            const uint4* rn = d_u4 + ((size_t)ex[s + 2] * HIDDEN_SIZE + r) * MOE_INTER_VEC;
            c0 = ld_cs(rn + lane); c1 = ld_cs(rn + 32 + lane);
            c2 = (lane < 24) ? ld_cs(rn + 64 + lane) : uint4{0u, 0u, 0u, 0u};
        }
        const uint4* hr = h_u4 + s * MOE_INTER_VEC;
        float acc = dot_u4(a0, ld_ca(hr + lane), 0.0f);
        acc = dot_u4(a1, ld_ca(hr + 32 + lane), acc);
        if (lane < 24) acc = dot_u4(a2, ld_ca(hr + 64 + lane), acc);
        total = fmaf(acc, wt[s], total);
        a0 = b0; a1 = b1; a2 = b2;
        if (s + 2 < TOP_K) { b0 = c0; b1 = c1; b2 = c2; }
    }
    total = warp_sum(total);
    if (lane == 0) y_out[r] = __float2bfloat16(total);
}

extern "C" __global__ void __launch_bounds__(352)
gemma4_tk_boundary_b_pdl(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ mlp_out,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ w_post_ffn_1,
    const __nv_bfloat16* __restrict__ w_post_ffn_2,
    const __nv_bfloat16* __restrict__ w_post_ffn,
    const __nv_bfloat16* __restrict__ layer_scalar,
    const __nv_bfloat16* __restrict__ w_next_ln,
    __nv_bfloat16* __restrict__ out_next_normed,
    unsigned long long* __restrict__ d_lm_best_reset
) {
    using namespace gemma4_tk_internal;
    int idx = threadIdx.x;
    int lane = idx & 31, warp = idx >> 5;
    uint4 w1_u = ld_ca(reinterpret_cast<const uint4*>(w_post_ffn_1) + idx);
    uint4 w2_u = ld_ca(reinterpret_cast<const uint4*>(w_post_ffn_2) + idx);
    uint4 wp_u = ld_ca(reinterpret_cast<const uint4*>(w_post_ffn) + idx);
    uint4 rv = ld_ca(reinterpret_cast<const uint4*>(residual) + idx);
    __nv_bfloat16 sc_v = *layer_scalar;
    bool do_next = (out_next_normed != nullptr && w_next_ln != nullptr);
    uint4 wn_u = do_next ? ld_ca(reinterpret_cast<const uint4*>(w_next_ln) + idx) : uint4{0u, 0u, 0u, 0u};
    pdl_wait();
    pdl_trigger();

    __shared__ float sm1[11], sm2[11], smc[11], smn[11];
    if (d_lm_best_reset != nullptr && idx == 0) store_cg_u64(d_lm_best_reset, 0ULL);

    float m1[8], m2[8];
    unpack_u4_arr(reinterpret_cast<const uint4*>(mlp_out)[idx], m1);
    unpack_u4_arr(reinterpret_cast<const uint4*>(moe_out)[idx], m2);
    float s1w = warp_sum_xor(sum8_sq(m1));
    float s2w = warp_sum_xor(sum8_sq(m2));
    if (lane == 0) { sm1[warp] = s1w; sm2[warp] = s2w; }
    __syncthreads();

    float t1 = (lane < 11) ? sm1[lane] : 0.0f;
    float t2 = (lane < 11) ? sm2[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        t1 += __shfl_xor_sync(0xffffffffu, t1, off);
        t2 += __shfl_xor_sync(0xffffffffu, t2, off);
    }
    float inv1 = rsqrtf(t1 * (1.0f / 2816.0f) + RMS_EPS);
    float inv2 = rsqrtf(t2 * (1.0f / 2816.0f) + RMS_EPS);

    float w1[8], w2[8], h1f[8], h2f[8];
    unpack_u4_arr(w1_u, w1);
    unpack_u4_arr(w2_u, w2);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { h1f[j] = m1[j] * inv1 * w1[j]; h2f[j] = m2[j] * inv2 * w2[j]; }
    uint4 h1_u4 = pack_arr_u4(h1f);
    uint4 h2_u4 = pack_arr_u4(h2f);

    __nv_bfloat162 c0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.x), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.x));
    __nv_bfloat162 c1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.y), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.y));
    __nv_bfloat162 c2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.z), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.z));
    __nv_bfloat162 c3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.w), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.w));
    uint4 comb{*reinterpret_cast<uint32_t*>(&c0), *reinterpret_cast<uint32_t*>(&c1),
               *reinterpret_cast<uint32_t*>(&c2), *reinterpret_cast<uint32_t*>(&c3)};

    float cf[8], wp[8], pf[8];
    unpack_u4_arr(comb, cf);
    float invc = rsqrtf(block_reduce_sum_1bar_11w(sum8_sq(cf), smc) * (1.0f / 2816.0f) + RMS_EPS);
    unpack_u4_arr(wp_u, wp);
    #pragma unroll
    for (int j = 0; j < 8; ++j) pf[j] = cf[j] * invc * wp[j];
    uint4 post_u4 = pack_arr_u4(pf);

    __nv_bfloat162 r0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.x));
    __nv_bfloat162 r1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.y));
    __nv_bfloat162 r2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.z));
    __nv_bfloat162 r3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.w));
    __nv_bfloat162 sc2 = __bfloat162bfloat162(sc_v);
    r0 = __hmul2(r0, sc2); r1 = __hmul2(r1, sc2); r2 = __hmul2(r2, sc2); r3 = __hmul2(r3, sc2);
    uint4 hout{*reinterpret_cast<uint32_t*>(&r0), *reinterpret_cast<uint32_t*>(&r1),
               *reinterpret_cast<uint32_t*>(&r2), *reinterpret_cast<uint32_t*>(&r3)};
    reinterpret_cast<uint4*>(residual)[idx] = hout;

    if (do_next) {
        float nf[8], wn[8], on[8];
        unpack_u4_arr(hout, nf);
        float invn = rsqrtf(block_reduce_sum_1bar_11w(sum8_sq(nf), smn) * (1.0f / 2816.0f) + RMS_EPS);
        unpack_u4_arr(wn_u, wn);
        #pragma unroll
        for (int j = 0; j < 8; ++j) on[j] = nf[j] * invn * wn[j];
        reinterpret_cast<uint4*>(out_next_normed)[idx] = pack_arr_u4(on);
    }
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_tk_lm_head_rmsnorm_1pass_pdl(
    const __nv_bfloat16* __restrict__ W_embed,
    const __nv_bfloat16* __restrict__ h_raw,
    const __nv_bfloat16* __restrict__ final_norm_w,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    uint32_t* __restrict__ retire_cnt,
    int32_t* __restrict__ d_token_id,
    int32_t* __restrict__ d_out_tokens,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_kv_len,
    int32_t* __restrict__ d_step,
    int32_t* __restrict__ d_stop_flag,
    int32_t ignore_eos
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(h_raw);
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_embed);
    uint4 h_reg[11];
    #pragma unroll
    for (int k = 0; k < 11; ++k) h_reg[k] = ld_ca(h_u4 + k * 32 + lane);
    if (final_norm_w != nullptr) {
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float arr[8];
            unpack_u4_arr(h_reg[k], arr);
            sq += sum8_sq(arr);
        }
        float inv = rsqrtf(warp_sum_xor(sq) * (1.0f / 2816.0f) + RMS_EPS);
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(final_norm_w);
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float hf[8], wf[8], of[8];
            unpack_u4_arr(h_reg[k], hf);
            unpack_u4_arr(ld_ca(nw_u4 + k * 32 + lane), wf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) of[j] = hf[j] * inv * wf[j];
            h_reg[k] = pack_arr_u4(of);
        }
    }
    int chunk = (VOCAB_SIZE + gridDim.x - 1) / gridDim.x;
    int row_begin = blockIdx.x * chunk + warp;
    int row_end = (blockIdx.x + 1) * chunk;
    if (row_end > VOCAB_SIZE) row_end = VOCAB_SIZE;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int row = row_begin; row < row_end; row += 8) {
        const uint4* rp = W_u4 + (size_t)row * VEC_K + lane;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 10; k += 2) {
            uint4 w0 = ld_cs(rp + k * 32);
            uint4 w1 = ld_cs(rp + (k + 1) * 32);
            fma8_u4(w0, h_reg[k], a0, a1);
            fma8_u4(w1, h_reg[k + 1], a0, a1);
        }
        fma8_u4(ld_cs(rp + 10 * 32), h_reg[10], a0, a1);
        float s = warp_sum(a0 + a1);
        if (lane == 0 && (s > best_v || (s == best_v && row < best_i))) { best_v = s; best_i = row; }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sm_v[lane] : -3.402823466e+38f;
        int32_t bi = (lane < 8) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = bv; blk_idx[blockIdx.x] = bi; }
    }
    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(retire_cnt, 1u) == (uint32_t)(gridDim.x - 1));
    }
    __syncthreads();
    if (is_last) {
        float bv = -3.402823466e+38f;
        int32_t bi = 0;
        for (int i = threadIdx.x; i < gridDim.x; i += 256) {
            float v = load_cg_f32(blk_val + i);
            int32_t id = blk_idx[i];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? sm_v[lane] : -3.402823466e+38f;
            bi = (lane < 8) ? sm_i[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                *retire_cnt = 0u;
                int32_t step = (d_step != nullptr) ? (*d_step) : 0;
                if (d_out_tokens != nullptr) d_out_tokens[step] = bi;
                if (d_token_id != nullptr) *d_token_id = bi;
                if (d_pos != nullptr) *d_pos = (*d_pos) + 1;
                if (d_kv_len != nullptr) *d_kv_len = (*d_kv_len) + 1;
                if (d_step != nullptr) *d_step = step + 1;
                if (d_stop_flag != nullptr && ignore_eos == 0) {
                    if (bi == 1 || bi == 106 || bi == 50) *d_stop_flag = 1;
                }
            }
        }
    }
}



extern "C" __global__ void __launch_bounds__(256, 2)
gemma4_tk_lm_head_rmsnorm_logits_pdl(
    const __nv_bfloat16* __restrict__ W_embed,
    const __nv_bfloat16* __restrict__ h_raw,
    const __nv_bfloat16* __restrict__ final_norm_w,
    float softcap,
    float* __restrict__ out_logits
) {
    using namespace gemma4_tk_internal;
    pdl_wait();
    pdl_trigger();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(h_raw);
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_embed);
    uint4 h_reg[11];
    #pragma unroll
    for (int k = 0; k < 11; ++k) h_reg[k] = ld_ca(h_u4 + k * 32 + lane);
    if (final_norm_w != nullptr) {
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float arr[8];
            unpack_u4_arr(h_reg[k], arr);
            sq += sum8_sq(arr);
        }
        float inv = rsqrtf(warp_sum_xor(sq) * (1.0f / 2816.0f) + RMS_EPS);
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(final_norm_w);
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float hf[8], wf[8], of[8];
            unpack_u4_arr(h_reg[k], hf);
            unpack_u4_arr(ld_ca(nw_u4 + k * 32 + lane), wf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) of[j] = hf[j] * inv * wf[j];
            h_reg[k] = pack_arr_u4(of);
        }
    }
    int chunk = (VOCAB_SIZE + gridDim.x - 1) / gridDim.x;
    int row_begin = blockIdx.x * chunk + warp;
    int row_end = (blockIdx.x + 1) * chunk;
    if (row_end > VOCAB_SIZE) row_end = VOCAB_SIZE;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    for (int row = row_begin; row < row_end; row += 8) {
        const uint4* rp = W_u4 + (size_t)row * VEC_K + lane;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 10; k += 2) {
            uint4 w0 = ld_cs(rp + k * 32);
            uint4 w1 = ld_cs(rp + (k + 1) * 32);
            fma8_u4(w0, h_reg[k], a0, a1);
            fma8_u4(w1, h_reg[k + 1], a0, a1);
        }
        fma8_u4(ld_cs(rp + 10 * 32), h_reg[10], a0, a1);
        float s = warp_sum(a0 + a1);
        if (lane == 0) {
            out_logits[row] = (softcap > 0.0f) ? (softcap * tanhf(s * inv_cap)) : s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_moe_prefill_router_top8(
    const float* __restrict__ logits,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    int32_t* __restrict__ top_k_idx,
    float* __restrict__ top_k_weights,
    int M
) {
    using namespace gemma4_tk_internal;
    int m = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (m >= M) return;
    warp_top8_softmax_impl(
        logits + (size_t)m * 128,
        per_expert_scale,
        top_k_idx + (size_t)m * TOP_K,
        top_k_weights + (size_t)m * TOP_K,
        threadIdx.x & 31
    );
}


namespace gemma4_attn_internal {

constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t dst = smem_u32addr(smem_dst);
    int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(dst), "l"(gmem_src), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    __builtin_memcpy(&out, &v, sizeof(out));
    return out;
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int swizzle_chunk(int row, int col_chunk) {
    return (col_chunk & ~7) | ((col_chunk ^ row) & 7);
}

__device__ __forceinline__ uint64_t make_wgmma_desc(const void* smem_ptr, uint32_t lbo_bytes, uint32_t sbo_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
    d |= static_cast<uint64_t>(lbo_bytes >> 4) << 16;
    d |= static_cast<uint64_t>(sbo_bytes >> 4) << 32;
    d |= static_cast<uint64_t>(1) << 62;
    return d;
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_ss(float d[32], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

__device__ __forceinline__ void wgmma_m64n256k16_rs_transB(
    float d[128], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "{%128,%129,%130,%131}, %132, 1, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
          "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
          "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
          "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
          "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
          "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
          "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
          "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
          "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b)
    );
}

template <int HEAD_DIM, int WG_Q, int WG_D, int NUM_Q_HEADS, int NUM_KV_HEADS, int SLIDING_WINDOW>
__device__ __forceinline__ void flash_prefill_wgmma_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N_kv,
    int q_offset,
    int kv_stride,
    float scale
) {
    constexpr int BR = WG_Q * 64;
    constexpr int BC = 64;
    constexpr int BLOCK_THREADS = WG_Q * WG_D * 128;
    constexpr int CHUNKS_D = HEAD_DIM / 8;
    constexpr int NUM_CB = HEAD_DIM / 64;
    constexpr int CB_PER_WG = 4;
    constexpr int Q_BLOCK_U4 = 64 * 8;
    constexpr int KV_BLOCK_U4 = BC * 8;

    const int q_h = blockIdx.x;
    const int q_tile = gridDim.y - 1 - blockIdx.y;
    const int q_start = q_tile * BR;
    if (q_start >= M) return;

    const int kv_h = q_h / (NUM_Q_HEADS / NUM_KV_HEADS);
    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int wg_q = wg_id / WG_D;
    const int wg_d = wg_id % WG_D;
    const int wg_tid = tid & 127;
    const int warp_in_wg = wg_tid >> 5;
    const int lane_id = wg_tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;
    const int cb_base = wg_d * CB_PER_WG;

    extern __shared__ char smem_raw[];
    uint4* q_smem = reinterpret_cast<uint4*>(smem_raw);
    uint4* k_smem = q_smem + WG_Q * NUM_CB * Q_BLOCK_U4;
    uint4* v_smem = k_smem + NUM_CB * KV_BLOCK_U4;
    float* s_smem = reinterpret_cast<float*>(v_smem + NUM_CB * KV_BLOCK_U4);

    const size_t q_row_stride_u4 = static_cast<size_t>(NUM_Q_HEADS) * CHUNKS_D;
    const uint4* q_gmem = reinterpret_cast<const uint4*>(q) + static_cast<size_t>(q_h) * CHUNKS_D;
    const uint4* k_gmem = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(kv_h) * kv_stride * HEAD_DIM);
    const uint4* v_gmem = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(kv_h) * kv_stride * HEAD_DIM);

    const int q_end_tok = min(M, q_start + BR);
    const int max_q_pos = q_offset + q_end_tok - 1;
    const int min_q_pos = q_offset + q_start;

    int kv_begin_pos = 0;
    if constexpr (SLIDING_WINDOW > 0) {
        if (min_q_pos - SLIDING_WINDOW + 1 > 0) {
            kv_begin_pos = min_q_pos - SLIDING_WINDOW + 1;
        }
    }
    const int kv_end_pos = min(N_kv, max_q_pos + 1);
    const int kv_tile_start = kv_begin_pos / BC;
    const int kv_tile_end = (kv_end_pos + BC - 1) / BC;

    auto load_q = [&]() {
        constexpr int TOTAL = BR * CHUNKS_D;
        #pragma unroll 4
        for (int idx = tid; idx < TOTAL; idx += BLOCK_THREADS) {
            int r = idx / CHUNKS_D;
            int c = idx % CHUNKS_D;
            int qw = r >> 6;
            int lr = r & 63;
            int cb = c >> 3;
            int lc = c & 7;
            int g_r = q_start + r;
            bool valid = (g_r < M);
            const uint4* src = valid ? (q_gmem + static_cast<size_t>(g_r) * q_row_stride_u4 + c) : q_gmem;
            cp_async_cg_16(&q_smem[(qw * NUM_CB + cb) * Q_BLOCK_U4 + lr * 8 + ((lc ^ lr) & 7)], src, valid);
        }
    };

    auto load_kv_tile = [&](uint4* dst_smem, const uint4* src_gmem, int k_tile_idx) {
        constexpr int TOTAL = BC * CHUNKS_D;
        const int k_row_base = k_tile_idx * BC;
        if (k_row_base + BC <= N_kv) {
            #pragma unroll 4
            for (int idx = tid; idx < TOTAL; idx += BLOCK_THREADS) {
                int r = idx / CHUNKS_D;
                int c = idx % CHUNKS_D;
                int cb = c >> 3;
                int lc = c & 7;
                int g_r = k_row_base + r;
                cp_async_cg_16(
                    &dst_smem[cb * KV_BLOCK_U4 + r * 8 + ((lc ^ r) & 7)],
                    src_gmem + static_cast<size_t>(g_r) * CHUNKS_D + c,
                    true
                );
            }
        } else {
            #pragma unroll 4
            for (int idx = tid; idx < TOTAL; idx += BLOCK_THREADS) {
                int r = idx / CHUNKS_D;
                int c = idx % CHUNKS_D;
                int cb = c >> 3;
                int lc = c & 7;
                int g_r = k_row_base + r;
                bool valid = (g_r < N_kv);
                const uint4* src = valid ? (src_gmem + static_cast<size_t>(g_r) * CHUNKS_D + c) : src_gmem;
                cp_async_cg_16(&dst_smem[cb * KV_BLOCK_U4 + r * 8 + ((lc ^ r) & 7)], src, valid);
            }
        }
    };

    load_q();
    if (kv_tile_start < kv_tile_end) {
        load_kv_tile(k_smem, k_gmem, kv_tile_start);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float o_acc[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        o_acc[i] = 0.0f;
    }

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const float scale_log2e = scale * kLog2E;
    const int q_pos0 = q_offset + q_start + wg_q * 64 + warp_in_wg * 16 + group_id;
    const int q_pos1 = q_pos0 + 8;

    const char* q_wg_base = reinterpret_cast<const char*>(q_smem + (wg_q * NUM_CB + cb_base) * Q_BLOCK_U4);
    const char* k_wg_base = reinterpret_cast<const char*>(k_smem + cb_base * KV_BLOCK_U4);
    const char* v_wg_base = reinterpret_cast<const char*>(v_smem + cb_base * KV_BLOCK_U4);

    for (int kv_tile = kv_tile_start; kv_tile < kv_tile_end; ++kv_tile) {
        load_kv_tile(v_smem, v_gmem, kv_tile);
        cp_async_commit();

        float s_acc[32];
        wgmma_fence();
        #pragma unroll
        for (int cb = 0; cb < CB_PER_WG; ++cb) {
            uint64_t da = make_wgmma_desc(q_wg_base + cb * 8192, 16, 1024);
            uint64_t db = make_wgmma_desc(k_wg_base + cb * 8192, 16, 1024);
            if (cb == 0) {
                wgmma_m64n64k16_ss<0>(s_acc, da, db);
            } else {
                wgmma_m64n64k16_ss<1>(s_acc, da, db);
            }
            wgmma_m64n64k16_ss<1>(s_acc, da + 2, db + 2);
            wgmma_m64n64k16_ss<1>(s_acc, da + 4, db + 4);
            wgmma_m64n64k16_ss<1>(s_acc, da + 6, db + 6);
        }
        wgmma_commit();
        wgmma_wait<0>();

        if constexpr (WG_D > 1) {
            float* s_dst = s_smem + (wg_q * WG_D + wg_d) * (32 * 128);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                s_dst[i * 128 + wg_tid] = s_acc[i];
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        if constexpr (WG_D > 1) {
            const float* s_other = s_smem + (wg_q * WG_D + (wg_d ^ 1)) * (32 * 128);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                s_acc[i] += s_other[i * 128 + wg_tid];
            }
        }

        const int k_base = kv_tile * BC;
        const bool need_mask =
            (k_base + BC > min_q_pos + 1) ||
            (k_base + BC > N_kv) ||
            (SLIDING_WINDOW > 0 && k_base <= max_q_pos - SLIDING_WINDOW);

        if (need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int k0 = k_base + nt * 8 + 2 * tid_in_group;
                int k1 = k0 + 1;
                bool v00 = (k0 < N_kv) && (k0 <= q_pos0) && (SLIDING_WINDOW <= 0 || k0 > q_pos0 - SLIDING_WINDOW);
                bool v01 = (k1 < N_kv) && (k1 <= q_pos0) && (SLIDING_WINDOW <= 0 || k1 > q_pos0 - SLIDING_WINDOW);
                bool v10 = (k0 < N_kv) && (k0 <= q_pos1) && (SLIDING_WINDOW <= 0 || k0 > q_pos1 - SLIDING_WINDOW);
                bool v11 = (k1 < N_kv) && (k1 <= q_pos1) && (SLIDING_WINDOW <= 0 || k1 > q_pos1 - SLIDING_WINDOW);

                s_acc[nt * 4 + 0] = v00 ? (s_acc[nt * 4 + 0] * scale_log2e) : -INFINITY;
                s_acc[nt * 4 + 1] = v01 ? (s_acc[nt * 4 + 1] * scale_log2e) : -INFINITY;
                s_acc[nt * 4 + 2] = v10 ? (s_acc[nt * 4 + 2] * scale_log2e) : -INFINITY;
                s_acc[nt * 4 + 3] = v11 ? (s_acc[nt * 4 + 3] * scale_log2e) : -INFINITY;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                s_acc[i] *= scale_log2e;
            }
        }

        float mt0 = -INFINITY;
        float mt1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mt0 = fmaxf(mt0, fmaxf(s_acc[nt * 4 + 0], s_acc[nt * 4 + 1]));
            mt1 = fmaxf(mt1, fmaxf(s_acc[nt * 4 + 2], s_acc[nt * 4 + 3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

        float m_new0 = fmaxf(m0, mt0);
        float m_new1 = fmaxf(m1, mt1);
        float alpha0 = (m0 == -INFINITY || m_new0 == m0) ? 1.0f : fast_exp2f(m0 - m_new0);
        float alpha1 = (m1 == -INFINITY || m_new1 == m1) ? 1.0f : fast_exp2f(m1 - m_new1);
        float m_safe0 = (m_new0 == -INFINITY) ? 0.0f : m_new0;
        float m_safe1 = (m_new1 == -INFINITY) ? 0.0f : m_new1;

        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            o_acc[nt * 4 + 0] *= alpha0;
            o_acc[nt * 4 + 1] *= alpha0;
            o_acc[nt * 4 + 2] *= alpha1;
            o_acc[nt * 4 + 3] *= alpha1;
        }

        float lt0 = 0.0f;
        float lt1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int b0 = ks * 8;
            int b1 = ks * 8 + 4;
            float p00 = fast_exp2f(s_acc[b0 + 0] - m_safe0);
            float p01 = fast_exp2f(s_acc[b0 + 1] - m_safe0);
            float p10 = fast_exp2f(s_acc[b0 + 2] - m_safe1);
            float p11 = fast_exp2f(s_acc[b0 + 3] - m_safe1);

            float p20 = fast_exp2f(s_acc[b1 + 0] - m_safe0);
            float p21 = fast_exp2f(s_acc[b1 + 1] - m_safe0);
            float p30 = fast_exp2f(s_acc[b1 + 2] - m_safe1);
            float p31 = fast_exp2f(s_acc[b1 + 3] - m_safe1);

            lt0 += (p00 + p01) + (p20 + p21);
            lt1 += (p10 + p11) + (p30 + p31);

            p_reg[ks][0] = pack_bf16x2(p00, p01);
            p_reg[ks][1] = pack_bf16x2(p10, p11);
            p_reg[ks][2] = pack_bf16x2(p20, p21);
            p_reg[ks][3] = pack_bf16x2(p30, p31);
        }

        lt0 += __shfl_xor_sync(0xffffffff, lt0, 1);
        lt0 += __shfl_xor_sync(0xffffffff, lt0, 2);
        lt1 += __shfl_xor_sync(0xffffffff, lt1, 1);
        lt1 += __shfl_xor_sync(0xffffffff, lt1, 2);

        l0 = fmaf(l0, alpha0, lt0);
        l1 = fmaf(l1, alpha1, lt1);
        m0 = m_new0;
        m1 = m_new1;

        if (kv_tile + 1 < kv_tile_end) {
            load_kv_tile(k_smem, k_gmem, kv_tile + 1);
            cp_async_commit();
        }

        wgmma_fence();
        uint64_t dv = make_wgmma_desc(v_wg_base, 8192, 1024);
        wgmma_m64n256k16_rs_transB(o_acc, p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv);
        wgmma_m64n256k16_rs_transB(o_acc, p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv + 128);
        wgmma_m64n256k16_rs_transB(o_acc, p_reg[2][0], p_reg[2][1], p_reg[2][2], p_reg[2][3], dv + 256);
        wgmma_m64n256k16_rs_transB(o_acc, p_reg[3][0], p_reg[3][1], p_reg[3][2], p_reg[3][3], dv + 384);
        wgmma_commit();
        wgmma_wait<0>();

        if (kv_tile + 1 < kv_tile_end) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    __nv_bfloat162* o_smem_b2 = reinterpret_cast<__nv_bfloat162*>(q_smem);
    const int r0 = wg_q * 64 + warp_in_wg * 16 + group_id;
    const int r1 = r0 + 8;
    const int col_base_b2 = cb_base * 32;

    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        int col_b2 = col_base_b2 + nt * 4 + tid_in_group;
        o_smem_b2[r0 * (HEAD_DIM / 2) + col_b2] =
            __floats2bfloat162_rn(o_acc[nt * 4 + 0] * inv_l0, o_acc[nt * 4 + 1] * inv_l0);
        o_smem_b2[r1 * (HEAD_DIM / 2) + col_b2] =
            __floats2bfloat162_rn(o_acc[nt * 4 + 2] * inv_l1, o_acc[nt * 4 + 3] * inv_l1);
    }
    __syncthreads();

    uint4* o_gmem = reinterpret_cast<uint4*>(out) + static_cast<size_t>(q_h) * CHUNKS_D;
    constexpr int TOTAL = BR * CHUNKS_D;
    #pragma unroll 4
    for (int idx = tid; idx < TOTAL; idx += BLOCK_THREADS) {
        int r = idx / CHUNKS_D;
        int c = idx % CHUNKS_D;
        int g_r = q_start + r;
        if (g_r < M) {
            o_gmem[static_cast<size_t>(g_r) * q_row_stride_u4 + c] = q_smem[r * CHUNKS_D + c];
        }
    }
}

template <int HEAD_DIM, int BR, int BC, int WARPS_Q, int WARPS_D, int NUM_Q_HEADS, int NUM_KV_HEADS, int SLIDING_WINDOW>
__device__ __forceinline__ void flash_prefill_mma_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N_kv,
    int q_offset,
    int kv_stride,
    float scale
) {
    constexpr int NUM_WARPS = WARPS_Q * WARPS_D;
    constexpr int BLOCK_THREADS = NUM_WARPS * 32;
    constexpr int CHUNKS_D = HEAD_DIM / 8;
    constexpr int D_PER_WARP = HEAD_DIM / WARPS_D;
    constexpr int N_TILES_S = BC / 8;
    constexpr int N_TILES_O = D_PER_WARP / 8;
    constexpr int K_STEPS_Q = D_PER_WARP / 16;
    constexpr int K_STEPS_V = BC / 16;

    const int q_h = blockIdx.x;
    const int q_tile = gridDim.y - 1 - blockIdx.y;
    const int q_start = q_tile * BR;
    if (q_start >= M) return;

    const int kv_h = q_h / (NUM_Q_HEADS / NUM_KV_HEADS);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_q = warp_id / WARPS_D;
    const int warp_d = warp_id % WARPS_D;
    const int d_offset = warp_d * D_PER_WARP;

    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    extern __shared__ char smem_raw[];
    uint4* q_smem = reinterpret_cast<uint4*>(smem_raw);
    uint4* k_smem = q_smem + BR * CHUNKS_D;
    uint4* v_smem = k_smem + BC * CHUNKS_D;
    float* s_smem = reinterpret_cast<float*>(v_smem + BC * CHUNKS_D);

    const size_t q_row_stride_u4 = static_cast<size_t>(NUM_Q_HEADS) * CHUNKS_D;
    const uint4* q_gmem = reinterpret_cast<const uint4*>(q) + static_cast<size_t>(q_h) * CHUNKS_D;
    const uint4* k_gmem = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(kv_h) * kv_stride * HEAD_DIM);
    const uint4* v_gmem = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(kv_h) * kv_stride * HEAD_DIM);

    const int q_end_tok = min(M, q_start + BR);
    const int max_q_pos = q_offset + q_end_tok - 1;
    const int min_q_pos = q_offset + q_start;

    int kv_begin_pos = 0;
    if constexpr (SLIDING_WINDOW > 0) {
        if (min_q_pos - SLIDING_WINDOW + 1 > 0) {
            kv_begin_pos = min_q_pos - SLIDING_WINDOW + 1;
        }
    }
    const int kv_end_pos = min(N_kv, max_q_pos + 1);
    const int kv_tile_start = kv_begin_pos / BC;
    const int kv_tile_end = (kv_end_pos + BC - 1) / BC;

    auto load_q = [&]() {
        constexpr int TOTAL = BR * CHUNKS_D;
        #pragma unroll 4
        for (int idx = tid; idx < TOTAL; idx += BLOCK_THREADS) {
            int r = idx / CHUNKS_D;
            int c = idx % CHUNKS_D;
            int g_r = q_start + r;
            bool valid = (g_r < M);
            const uint4* src = valid ? (q_gmem + static_cast<size_t>(g_r) * q_row_stride_u4 + c) : q_gmem;
            cp_async_cg_16(&q_smem[r * CHUNKS_D + swizzle_chunk(r, c)], src, valid);
        }
    };

    auto load_kv_tile = [&](uint4* dst_smem, const uint4* src_gmem, int k_tile_idx) {
        constexpr int TOTAL = BC * CHUNKS_D;
        const int k_row_base = k_tile_idx * BC;
        if (k_row_base + BC <= N_kv) {
            #pragma unroll 4
            for (int idx = tid; idx < TOTAL; idx += BLOCK_THREADS) {
                int r = idx / CHUNKS_D;
                int c = idx % CHUNKS_D;
                int g_r = k_row_base + r;
                cp_async_cg_16(&dst_smem[r * CHUNKS_D + swizzle_chunk(r, c)], src_gmem + static_cast<size_t>(g_r) * CHUNKS_D + c, true);
            }
        } else {
            #pragma unroll 4
            for (int idx = tid; idx < TOTAL; idx += BLOCK_THREADS) {
                int r = idx / CHUNKS_D;
                int c = idx % CHUNKS_D;
                int g_r = k_row_base + r;
                bool valid = (g_r < N_kv);
                const uint4* src = valid ? (src_gmem + static_cast<size_t>(g_r) * CHUNKS_D + c) : src_gmem;
                cp_async_cg_16(&dst_smem[r * CHUNKS_D + swizzle_chunk(r, c)], src, valid);
            }
        }
    };

    load_q();
    if (kv_tile_start < kv_tile_end) {
        load_kv_tile(k_smem, k_gmem, kv_tile_start);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float o_acc[N_TILES_O][4];
    #pragma unroll
    for (int n = 0; n < N_TILES_O; ++n) {
        o_acc[n][0] = 0.0f;
        o_acc[n][1] = 0.0f;
        o_acc[n][2] = 0.0f;
        o_acc[n][3] = 0.0f;
    }

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const float scale_log2e = scale * kLog2E;
    const int q_pos0 = q_offset + q_start + warp_q * 16 + group_id;
    const int q_pos1 = q_pos0 + 8;

    const int q_ld_row = warp_q * 16 + (lane_id & 15);
    const int q_ld_c_off = (lane_id >> 4);
    const int k_ld_row = ((lane_id >> 4) * 8) + (lane_id & 7);
    const int k_ld_c_off = (lane_id >> 3) & 1;
    const int v_ld_row_off = (lane_id & 15);
    const int v_ld_c_off = (lane_id >> 4);

    for (int kv_tile = kv_tile_start; kv_tile < kv_tile_end; ++kv_tile) {
        load_kv_tile(v_smem, v_gmem, kv_tile);
        cp_async_commit();

        float s_acc[N_TILES_S][4];
        #pragma unroll
        for (int n = 0; n < N_TILES_S; ++n) {
            s_acc[n][0] = 0.0f;
            s_acc[n][1] = 0.0f;
            s_acc[n][2] = 0.0f;
            s_acc[n][3] = 0.0f;
        }

        #pragma unroll 1
        for (int ks = 0; ks < K_STEPS_Q; ++ks) {
            int k_chunk = (d_offset + ks * 16) / 8;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(
                a0, a1, a2, a3,
                &q_smem[q_ld_row * CHUNKS_D + swizzle_chunk(q_ld_row, k_chunk + q_ld_c_off)]
            );

            #pragma unroll
            for (int nt = 0; nt < N_TILES_S; nt += 2) {
                int kr = nt * 8 + k_ld_row;
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(
                    b0, b1, b2, b3,
                    &k_smem[kr * CHUNKS_D + swizzle_chunk(kr, k_chunk + k_ld_c_off)]
                );
                mma_m16n8k16_bf16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    a0, a1, a2, a3, b0, b1
                );
                mma_m16n8k16_bf16(
                    s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                    a0, a1, a2, a3, b2, b3
                );
            }
        }

        if constexpr (WARPS_D > 1) {
            constexpr int S_ELEMS = N_TILES_S * 4;
            float* s_dst = s_smem + (warp_q * WARPS_D + warp_d) * (S_ELEMS * 32);
            #pragma unroll
            for (int nt = 0; nt < N_TILES_S; ++nt) {
                s_dst[(nt * 4 + 0) * 32 + lane_id] = s_acc[nt][0];
                s_dst[(nt * 4 + 1) * 32 + lane_id] = s_acc[nt][1];
                s_dst[(nt * 4 + 2) * 32 + lane_id] = s_acc[nt][2];
                s_dst[(nt * 4 + 3) * 32 + lane_id] = s_acc[nt][3];
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        if constexpr (WARPS_D > 1) {
            constexpr int S_ELEMS = N_TILES_S * 4;
            const float* s_base = s_smem + warp_q * WARPS_D * (S_ELEMS * 32);
            #pragma unroll
            for (int nt = 0; nt < N_TILES_S; ++nt) {
                float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
                #pragma unroll
                for (int wd = 0; wd < WARPS_D; ++wd) {
                    const float* p = s_base + wd * (S_ELEMS * 32);
                    sum0 += p[(nt * 4 + 0) * 32 + lane_id];
                    sum1 += p[(nt * 4 + 1) * 32 + lane_id];
                    sum2 += p[(nt * 4 + 2) * 32 + lane_id];
                    sum3 += p[(nt * 4 + 3) * 32 + lane_id];
                }
                s_acc[nt][0] = sum0;
                s_acc[nt][1] = sum1;
                s_acc[nt][2] = sum2;
                s_acc[nt][3] = sum3;
            }
        }

        const int k_base = kv_tile * BC;
        const bool need_mask =
            (k_base + BC > min_q_pos + 1) ||
            (k_base + BC > N_kv) ||
            (SLIDING_WINDOW > 0 && k_base <= max_q_pos - SLIDING_WINDOW);

        if (need_mask) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES_S; ++nt) {
                int k0 = k_base + nt * 8 + 2 * tid_in_group;
                int k1 = k0 + 1;
                bool v00 = (k0 < N_kv) && (k0 <= q_pos0) && (SLIDING_WINDOW <= 0 || k0 > q_pos0 - SLIDING_WINDOW);
                bool v01 = (k1 < N_kv) && (k1 <= q_pos0) && (SLIDING_WINDOW <= 0 || k1 > q_pos0 - SLIDING_WINDOW);
                bool v10 = (k0 < N_kv) && (k0 <= q_pos1) && (SLIDING_WINDOW <= 0 || k0 > q_pos1 - SLIDING_WINDOW);
                bool v11 = (k1 < N_kv) && (k1 <= q_pos1) && (SLIDING_WINDOW <= 0 || k1 > q_pos1 - SLIDING_WINDOW);

                s_acc[nt][0] = v00 ? (s_acc[nt][0] * scale_log2e) : -INFINITY;
                s_acc[nt][1] = v01 ? (s_acc[nt][1] * scale_log2e) : -INFINITY;
                s_acc[nt][2] = v10 ? (s_acc[nt][2] * scale_log2e) : -INFINITY;
                s_acc[nt][3] = v11 ? (s_acc[nt][3] * scale_log2e) : -INFINITY;
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < N_TILES_S; ++nt) {
                s_acc[nt][0] *= scale_log2e;
                s_acc[nt][1] *= scale_log2e;
                s_acc[nt][2] *= scale_log2e;
                s_acc[nt][3] *= scale_log2e;
            }
        }

        float mt0 = -INFINITY;
        float mt1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < N_TILES_S; ++nt) {
            mt0 = fmaxf(mt0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

        float m_new0 = fmaxf(m0, mt0);
        float m_new1 = fmaxf(m1, mt1);
        float alpha0 = (m0 == -INFINITY || m_new0 == m0) ? 1.0f : fast_exp2f(m0 - m_new0);
        float alpha1 = (m1 == -INFINITY || m_new1 == m1) ? 1.0f : fast_exp2f(m1 - m_new1);
        float m_safe0 = (m_new0 == -INFINITY) ? 0.0f : m_new0;
        float m_safe1 = (m_new1 == -INFINITY) ? 0.0f : m_new1;

        #pragma unroll
        for (int n = 0; n < N_TILES_O; ++n) {
            o_acc[n][0] *= alpha0;
            o_acc[n][1] *= alpha0;
            o_acc[n][2] *= alpha1;
            o_acc[n][3] *= alpha1;
        }

        float lt0 = 0.0f;
        float lt1 = 0.0f;
        uint32_t p_reg[K_STEPS_V][4];

        #pragma unroll
        for (int ks = 0; ks < K_STEPS_V; ++ks) {
            int nt0 = ks * 2;
            int nt1 = ks * 2 + 1;

            float p00 = fast_exp2f(s_acc[nt0][0] - m_safe0);
            float p01 = fast_exp2f(s_acc[nt0][1] - m_safe0);
            float p10 = fast_exp2f(s_acc[nt0][2] - m_safe1);
            float p11 = fast_exp2f(s_acc[nt0][3] - m_safe1);

            float p20 = fast_exp2f(s_acc[nt1][0] - m_safe0);
            float p21 = fast_exp2f(s_acc[nt1][1] - m_safe0);
            float p30 = fast_exp2f(s_acc[nt1][2] - m_safe1);
            float p31 = fast_exp2f(s_acc[nt1][3] - m_safe1);

            lt0 += (p00 + p01) + (p20 + p21);
            lt1 += (p10 + p11) + (p30 + p31);

            p_reg[ks][0] = pack_bf16x2(p00, p01);
            p_reg[ks][1] = pack_bf16x2(p10, p11);
            p_reg[ks][2] = pack_bf16x2(p20, p21);
            p_reg[ks][3] = pack_bf16x2(p30, p31);
        }

        lt0 += __shfl_xor_sync(0xffffffff, lt0, 1);
        lt0 += __shfl_xor_sync(0xffffffff, lt0, 2);
        lt1 += __shfl_xor_sync(0xffffffff, lt1, 1);
        lt1 += __shfl_xor_sync(0xffffffff, lt1, 2);

        l0 = fmaf(l0, alpha0, lt0);
        l1 = fmaf(l1, alpha1, lt1);
        m0 = m_new0;
        m1 = m_new1;

        if (kv_tile + 1 < kv_tile_end) {
            load_kv_tile(k_smem, k_gmem, kv_tile + 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int ks = 0; ks < K_STEPS_V; ++ks) {
            int vr = ks * 16 + v_ld_row_off;
            uint32_t pa0 = p_reg[ks][0];
            uint32_t pa1 = p_reg[ks][1];
            uint32_t pa2 = p_reg[ks][2];
            uint32_t pa3 = p_reg[ks][3];
            #pragma unroll
            for (int nt = 0; nt < N_TILES_O; nt += 2) {
                int d_chunk = (d_offset + nt * 8) / 8;
                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(
                    vb0, vb1, vb2, vb3,
                    &v_smem[vr * CHUNKS_D + swizzle_chunk(vr, d_chunk + v_ld_c_off)]
                );
                mma_m16n8k16_bf16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1
                );
                mma_m16n8k16_bf16(
                    o_acc[nt + 1][0], o_acc[nt + 1][1], o_acc[nt + 1][2], o_acc[nt + 1][3],
                    pa0, pa1, pa2, pa3, vb2, vb3
                );
            }
        }

        if (kv_tile + 1 < kv_tile_end) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    __nv_bfloat162* o_smem_b2 = reinterpret_cast<__nv_bfloat162*>(q_smem);
    const int r0 = warp_q * 16 + group_id;
    const int r1 = r0 + 8;

    #pragma unroll
    for (int n = 0; n < N_TILES_O; ++n) {
        int col_b2 = (d_offset + n * 8) / 2 + tid_in_group;
        o_smem_b2[r0 * (HEAD_DIM / 2) + col_b2] =
            __floats2bfloat162_rn(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
        o_smem_b2[r1 * (HEAD_DIM / 2) + col_b2] =
            __floats2bfloat162_rn(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
    __syncthreads();

    uint4* o_gmem = reinterpret_cast<uint4*>(out) + static_cast<size_t>(q_h) * CHUNKS_D;
    constexpr int TOTAL = BR * CHUNKS_D;
    #pragma unroll
    for (int idx = tid; idx < TOTAL; idx += BLOCK_THREADS) {
        int r = idx / CHUNKS_D;
        int c = idx % CHUNKS_D;
        int g_r = q_start + r;
        if (g_r < M) {
            o_gmem[static_cast<size_t>(g_r) * q_row_stride_u4 + c] = q_smem[r * CHUNKS_D + c];
        }
    }
}

}

extern "C" {

__global__ void gemma4_attn_prefill_sliding(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N_kv,
    int q_offset,
    int kv_stride,
    float scale
) {
    gemma4_attn_internal::flash_prefill_wgmma_impl<256, 1, 1, 16, 8, 1024>(
        q, k_cache, v_cache, out, M, N_kv, q_offset, kv_stride, scale
    );
}

__global__ void gemma4_attn_prefill_global(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N_kv,
    int q_offset,
    int kv_stride,
    float scale
) {
    gemma4_attn_internal::flash_prefill_wgmma_impl<512, 1, 2, 16, 2, 0>(
        q, k_cache, v_cache, out, M, N_kv, q_offset, kv_stride, scale
    );
}

__global__ void gemma4_attn_prefill_global_small(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N_kv,
    int q_offset,
    int kv_stride,
    float scale
) {
    gemma4_attn_internal::flash_prefill_mma_impl<512, 32, 32, 2, 4, 16, 2, 0>(
        q, k_cache, v_cache, out, M, N_kv, q_offset, kv_stride, scale
    );
}

}


namespace gemma4_norm_internal {

constexpr int HIDDEN_SIZE = 2816;

__device__ __forceinline__ float fast_tanh_sm90(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        u = 0xFF7FFFFFu;
    }
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
    uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float philox4x32_uniform(uint64_t seed, uint64_t step) {
    uint32_t c0 = static_cast<uint32_t>(step);
    uint32_t c1 = static_cast<uint32_t>(step >> 32);
    uint32_t c2 = 0x9E3779B9u;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void unpack_u4_to_f32(uint4 v, float out[8]) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_f32_to_u4(const float in[8]) {
    uint4 v;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
    v.x = *reinterpret_cast<uint32_t*>(&b0);
    v.y = *reinterpret_cast<uint32_t*>(&b1);
    v.z = *reinterpret_cast<uint32_t*>(&b2);
    v.w = *reinterpret_cast<uint32_t*>(&b3);
    return v;
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 w, uint4 h) {
    float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    float2 hf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h.x));
    float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    float2 hf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h.y));
    float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    float2 hf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h.z));
    float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    float2 hf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h.w));
    float s = fmaf(wf0.x, hf0.x, wf0.y * hf0.y);
    s = fmaf(wf1.x, hf1.x, s);
    s = fmaf(wf1.y, hf1.y, s);
    s = fmaf(wf2.x, hf2.x, s);
    s = fmaf(wf2.y, hf2.y, s);
    s = fmaf(wf3.x, hf3.x, s);
    s = fmaf(wf3.y, hf3.y, s);
    return s;
}

__device__ __forceinline__ float sum8_sq(const float v[8]) {
    float s = fmaf(v[0], v[0], v[1] * v[1]);
    s = fmaf(v[2], v[2], s);
    s = fmaf(v[3], v[3], s);
    s = fmaf(v[4], v[4], s);
    s = fmaf(v[5], v[5], s);
    s = fmaf(v[6], v[6], s);
    s = fmaf(v[7], v[7], s);
    return s;
}

template <int NWARPS>
__device__ __forceinline__ float block_reduce_sum_f32(float val, float* sm_buf) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    if (lane == 0) sm_buf[warp] = val;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < NWARPS) ? sm_buf[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffff, total, offset);
        }
        if (lane == 0) sm_buf[0] = total;
    }
    __syncthreads();
    return sm_buf[0];
}

__device__ __forceinline__ void apply_self_feed_update(
    int32_t tok,
    int32_t* __restrict__ d_token_id,
    int32_t* __restrict__ d_out_tokens,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_kv_len,
    int32_t* __restrict__ d_step,
    int32_t* __restrict__ d_stop_flag,
    int32_t ignore_eos
) {
    int32_t step = (d_step != nullptr) ? (*d_step) : 0;
    if (d_out_tokens != nullptr) {
        d_out_tokens[step] = tok;
    }
    if (d_token_id != nullptr) {
        *d_token_id = tok;
    }
    if (d_pos != nullptr) {
        *d_pos = (*d_pos) + 1;
    }
    if (d_kv_len != nullptr) {
        *d_kv_len = (*d_kv_len) + 1;
    }
    if (d_step != nullptr) {
        *d_step = step + 1;
    }
    if (d_stop_flag != nullptr && ignore_eos == 0) {
        if (tok == 1 || tok == 106 || tok == 50) {
            *d_stop_flag = 1;
        }
    }
}

template <int NBINS>
__device__ __forceinline__ void find_radix_pivot_256(
    const uint32_t* sm_hist,
    uint32_t rem_k,
    uint32_t* sm_scan,
    uint32_t* sm_pivot_bin,
    uint32_t* sm_above_cnt
) {
    constexpr int BINS_PER_T = NBINS / 256;
    int t = threadIdx.x;
    uint32_t csum = 0u;
    int hi_bin = (255 - t) * BINS_PER_T + (BINS_PER_T - 1);
    #pragma unroll
    for (int j = 0; j < BINS_PER_T; ++j) {
        csum += sm_hist[hi_bin - j];
    }

    int lane = t & 31;
    int warp = t >> 5;
    uint32_t wval = csum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffff, wval, off);
        if (lane >= off) wval += n;
    }
    if (lane == 31) sm_scan[warp] = wval;
    __syncthreads();

    if (warp == 0) {
        uint32_t v = (lane < 8) ? sm_scan[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffff, v, off);
            if (lane >= off) v += n;
        }
        if (lane < 8) sm_scan[lane] = v;
    }
    __syncthreads();

    uint32_t warp_off = (warp > 0) ? sm_scan[warp - 1] : 0u;
    uint32_t incl = wval + warp_off;
    uint32_t excl = incl - csum;

    if (excl < rem_k && incl >= rem_k) {
        uint32_t running = excl;
        #pragma unroll
        for (int j = 0; j < BINS_PER_T; ++j) {
            int bin = hi_bin - j;
            uint32_t c = sm_hist[bin];
            if (running + c >= rem_k) {
                *sm_pivot_bin = static_cast<uint32_t>(bin);
                *sm_above_cnt = running;
                break;
            }
            running += c;
        }
    }
    __syncthreads();
}

template <bool USE_LDCG, bool HAS_IN_IDX>
__device__ __forceinline__ void radix_topk_256(
    const float* __restrict__ in_val,
    const int32_t* __restrict__ in_idx,
    int count,
    int k_eff,
    int base_idx,
    float* out_val,
    int32_t* out_idx,
    uint32_t* sm_u,
    uint32_t* sm_hist,
    uint32_t* sm_scan,
    uint32_t* sm_pivot,
    uint32_t* sm_above,
    uint32_t* sm_out_cnt,
    uint32_t* sm_eq_cnt
) {
    auto load_u = [&](int j) -> uint32_t {
        float v = USE_LDCG ? __ldcg(&in_val[j]) : in_val[j];
        return float_to_ordered_u32(v);
    };
    auto load_id = [&](int j) -> int32_t {
        if constexpr (HAS_IN_IDX) {
            return USE_LDCG ? __ldcg(&in_idx[j]) : in_idx[j];
        } else {
            return base_idx + j;
        }
    };

    uint32_t rem_k = static_cast<uint32_t>(k_eff);
    bool use_smem = (count <= 4096);

    for (int b = threadIdx.x; b < 2048; b += 256) sm_hist[b] = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < count; j += 256) {
        uint32_t u = load_u(j);
        if (use_smem) sm_u[j] = u;
        atomicAdd(&sm_hist[u >> 21], 1u);
    }
    __syncthreads();

    find_radix_pivot_256<2048>(sm_hist, rem_k, sm_scan, sm_pivot, sm_above);
    uint32_t b0 = *sm_pivot;
    uint32_t prefix = b0 << 21;
    rem_k -= *sm_above;

    for (int b = threadIdx.x; b < 2048; b += 256) sm_hist[b] = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < count; j += 256) {
        uint32_t u = use_smem ? sm_u[j] : load_u(j);
        if ((u >> 21) == b0) atomicAdd(&sm_hist[(u >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();

    find_radix_pivot_256<2048>(sm_hist, rem_k, sm_scan, sm_pivot, sm_above);
    uint32_t b1 = *sm_pivot;
    prefix |= (b1 << 10);
    rem_k -= *sm_above;

    for (int b = threadIdx.x; b < 1024; b += 256) sm_hist[b] = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < count; j += 256) {
        uint32_t u = use_smem ? sm_u[j] : load_u(j);
        if ((u >> 10) == (prefix >> 10)) atomicAdd(&sm_hist[u & 0x3FFu], 1u);
    }
    __syncthreads();

    find_radix_pivot_256<1024>(sm_hist, rem_k, sm_scan, sm_pivot, sm_above);
    uint32_t thresh_u = prefix | (*sm_pivot);
    uint32_t eq_quota = rem_k - (*sm_above);

    if (threadIdx.x == 0) {
        *sm_out_cnt = 0u;
        *sm_eq_cnt = 0u;
    }
    __syncthreads();

    for (int j = threadIdx.x; j < count; j += 256) {
        uint32_t u = use_smem ? sm_u[j] : load_u(j);
        if (u > thresh_u) {
            uint32_t pos = atomicAdd(sm_out_cnt, 1u);
            out_val[pos] = ordered_u32_to_float(u);
            out_idx[pos] = load_id(j);
        } else if (u == thresh_u) {
            uint32_t eq_p = atomicAdd(sm_eq_cnt, 1u);
            if (eq_p < eq_quota) {
                uint32_t pos = atomicAdd(sm_out_cnt, 1u);
                out_val[pos] = ordered_u32_to_float(u);
                out_idx[pos] = load_id(j);
            }
        }
    }
    __syncthreads();
}


}


namespace gemma4_norm_internal {

template <int NBINS>
__device__ __forceinline__ void find_radix_pivot_topp_topk_256(
    const unsigned long long* sm_hist_m,
    const uint32_t* sm_hist_c,
    uint64_t rem_mass,
    uint32_t rem_k,
    uint64_t* sm_scan_m,
    uint32_t* sm_scan_c,
    uint32_t* sm_pivot_bin,
    uint64_t* sm_above_m,
    uint32_t* sm_above_c
) {
    constexpr int BINS_PER_T = NBINS / 256;
    int t = threadIdx.x;
    uint64_t cm = 0ULL;
    uint32_t cc = 0u;
    int hi_bin = (255 - t) * BINS_PER_T + (BINS_PER_T - 1);
    #pragma unroll
    for (int j = 0; j < BINS_PER_T; ++j) {
        cm += static_cast<uint64_t>(sm_hist_m[hi_bin - j]);
        cc += sm_hist_c[hi_bin - j];
    }

    int lane = t & 31;
    int warp = t >> 5;
    uint64_t wm = cm;
    uint32_t wc = cc;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint64_t nm = __shfl_up_sync(0xffffffffu, wm, off);
        uint32_t nc = __shfl_up_sync(0xffffffffu, wc, off);
        if (lane >= off) { wm += nm; wc += nc; }
    }
    if (lane == 31) { sm_scan_m[warp] = wm; sm_scan_c[warp] = wc; }
    __syncthreads();

    if (warp == 0) {
        uint64_t vm = (lane < 8) ? sm_scan_m[lane] : 0ULL;
        uint32_t vc = (lane < 8) ? sm_scan_c[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint64_t nm = __shfl_up_sync(0xffffffffu, vm, off);
            uint32_t nc = __shfl_up_sync(0xffffffffu, vc, off);
            if (lane >= off) { vm += nm; vc += nc; }
        }
        if (lane < 8) { sm_scan_m[lane] = vm; sm_scan_c[lane] = vc; }
    }
    __syncthreads();

    uint64_t warp_off_m = (warp > 0) ? sm_scan_m[warp - 1] : 0ULL;
    uint32_t warp_off_c = (warp > 0) ? sm_scan_c[warp - 1] : 0u;
    uint64_t incl_m = wm + warp_off_m;
    uint32_t incl_c = wc + warp_off_c;
    uint64_t excl_m = incl_m - cm;
    uint32_t excl_c = incl_c - cc;

    bool excl_trig = (excl_m >= rem_mass) || (excl_c >= rem_k);
    bool incl_trig = (incl_m >= rem_mass) || (incl_c >= rem_k);
    if (!excl_trig && incl_trig) {
        uint64_t run_m = excl_m;
        uint32_t run_c = excl_c;
        #pragma unroll
        for (int j = 0; j < BINS_PER_T; ++j) {
            int bin = hi_bin - j;
            uint64_t bm = static_cast<uint64_t>(sm_hist_m[bin]);
            uint32_t bc = sm_hist_c[bin];
            if ((run_m + bm >= rem_mass) || (run_c + bc >= rem_k)) {
                *sm_pivot_bin = static_cast<uint32_t>(bin);
                *sm_above_m = run_m;
                *sm_above_c = run_c;
                break;
            }
            run_m += bm;
            run_c += bc;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint64_t block_scan_incl_u64_256(uint64_t val, uint64_t* sm_scan) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    uint64_t wv = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint64_t n = __shfl_up_sync(0xffffffffu, wv, off);
        if (lane >= off) wv += n;
    }
    if (lane == 31) sm_scan[warp] = wv;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < 8) ? sm_scan[lane] : 0ULL;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint64_t n = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += n;
        }
        if (lane < 8) sm_scan[lane] = v;
    }
    __syncthreads();
    return wv + ((warp > 0) ? sm_scan[warp - 1] : 0ULL);
}

__device__ __forceinline__ uint32_t block_scan_incl_u32_256(uint32_t val, uint32_t* sm_scan) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    uint32_t wv = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, wv, off);
        if (lane >= off) wv += n;
    }
    if (lane == 31) sm_scan[warp] = wv;
    __syncthreads();
    if (warp == 0) {
        uint32_t v = (lane < 8) ? sm_scan[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += n;
        }
        if (lane < 8) sm_scan[lane] = v;
    }
    __syncthreads();
    return wv + ((warp > 0) ? sm_scan[warp - 1] : 0u);
}

}

extern "C" {

__global__ void __launch_bounds__(256, 2)
gemma4_sample_topk_topp_self_feed(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    uint64_t rng_seed,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_idx,
    uint32_t* __restrict__ retire_cnt,
    int32_t* __restrict__ d_token_id,
    int32_t* __restrict__ d_out_tokens,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_kv_len,
    int32_t* __restrict__ d_step,
    int32_t* __restrict__ d_stop_flag,
    int32_t ignore_eos
) {
    using namespace gemma4_norm_internal;
    gemma4_tk_internal::pdl_wait();
    __shared__ union {
        struct {
            uint32_t u[4096];
            uint32_t hist[2048];
        } topk;
        struct {
            unsigned long long hist_m[2048];
            uint32_t hist_c[2048];
        } full;
    } sm_work;
    __shared__ uint64_t sm_scan_m[8];
    __shared__ uint32_t sm_scan[8];
    __shared__ uint32_t sm_pivot;
    __shared__ uint32_t sm_above;
    __shared__ uint64_t sm_above_m;
    __shared__ uint32_t sm_out_cnt;
    __shared__ uint32_t sm_eq_cnt;
    __shared__ float sm_top_val[256];
    __shared__ int32_t sm_top_idx[256];
    __shared__ float sm_prob[256];
    __shared__ uint64_t sm_running_m;
    __shared__ uint32_t sm_eq_seen;
    __shared__ int32_t sm_chosen;
    __shared__ bool sm_is_last;

    if (temperature <= 0.0f || top_k == 1) {
        float bv = -3.402823466e+38f;
        int32_t bi = 0x7fffffff;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab_size; i += gridDim.x * blockDim.x) {
            float v = logits[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, offset);
            int32_t oi = __shfl_xor_sync(0xffffffff, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        if (lane == 0) {
            sm_top_val[warp] = bv;
            sm_top_idx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? sm_top_val[lane] : -3.402823466e+38f;
            bi = (lane < 8) ? sm_top_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, offset);
                int32_t oi = __shfl_xor_sync(0xffffffff, bi, offset);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                cand_val[blockIdx.x] = bv;
                cand_idx[blockIdx.x] = bi;
                __threadfence();
                uint32_t ticket = atomicAdd(retire_cnt, 1u);
                sm_is_last = (ticket == static_cast<uint32_t>(gridDim.x - 1));
            }
        }
        __syncthreads();
        if (sm_is_last) {
            bv = -3.402823466e+38f;
            bi = 0x7fffffff;
            for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x) {
                float v = __ldcg(&cand_val[i]);
                int32_t id = __ldcg(&cand_idx[i]);
                if (v > bv || (v == bv && id < bi)) {
                    bv = v;
                    bi = id;
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, offset);
                int32_t oi = __shfl_xor_sync(0xffffffff, bi, offset);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sm_top_val[warp] = bv;
                sm_top_idx[warp] = bi;
            }
            __syncthreads();
            if (warp == 0) {
                bv = (lane < 8) ? sm_top_val[lane] : -3.402823466e+38f;
                bi = (lane < 8) ? sm_top_idx[lane] : 0x7fffffff;
                #pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffff, bv, offset);
                    int32_t oi = __shfl_xor_sync(0xffffffff, bi, offset);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    if (bi == 0x7fffffff) bi = 0;
                    *retire_cnt = 0u;
                    apply_self_feed_update(
                        bi, d_token_id, d_out_tokens, d_pos, d_kv_len, d_step, d_stop_flag, ignore_eos
                    );
                }
            }
        }
        return;
    }

    int chunk = (vocab_size + gridDim.x - 1) / gridDim.x;
    int start = blockIdx.x * chunk;
    int end = min(start + chunk, vocab_size);

    if (top_k > 1 && top_k <= 256) {
        int k = top_k;
        int n = max(0, end - start);
        int k_eff = min(k, n);
        int out_base = blockIdx.x * k;

        if (k_eff > 0) {
            radix_topk_256<false, false>(
                logits + start, nullptr, n, k_eff, start,
                cand_val + out_base, cand_idx + out_base,
                sm_work.topk.u, sm_work.topk.hist, sm_scan, &sm_pivot, &sm_above, &sm_out_cnt, &sm_eq_cnt
            );
        }

        for (int j = k_eff + threadIdx.x; j < k; j += 256) {
            cand_val[out_base + j] = -3.402823466e+38f;
            cand_idx[out_base + j] = 0x7fffffff;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            __threadfence();
            uint32_t ticket = atomicAdd(retire_cnt, 1u);
            sm_is_last = (ticket == static_cast<uint32_t>(gridDim.x - 1));
        }
        __syncthreads();

        if (!sm_is_last) return;

        int total_cands = gridDim.x * k;
        sm_top_val[threadIdx.x] = -3.402823466e+38f;
        sm_top_idx[threadIdx.x] = 0x7fffffff;

        radix_topk_256<true, true>(
            cand_val, cand_idx, total_cands, k, 0,
            sm_top_val, sm_top_idx,
            sm_work.topk.u, sm_work.topk.hist, sm_scan, &sm_pivot, &sm_above, &sm_out_cnt, &sm_eq_cnt
        );

        int tid = threadIdx.x;
        for (int size = 2; size <= 256; size <<= 1) {
            bool dir = ((tid & size) == 0);
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                int partner = tid ^ stride;
                if (partner > tid) {
                    float va = sm_top_val[tid];
                    int32_t ia = sm_top_idx[tid];
                    float vb = sm_top_val[partner];
                    int32_t ib = sm_top_idx[partner];
                    bool a_gt_b = (va > vb) || (va == vb && ia < ib);
                    bool swap_needed = dir ? (!a_gt_b) : a_gt_b;
                    if (swap_needed) {
                        sm_top_val[tid] = vb;
                        sm_top_idx[tid] = ib;
                        sm_top_val[partner] = va;
                        sm_top_idx[partner] = ia;
                    }
                }
                __syncthreads();
            }
        }

        float max_v = sm_top_val[0];
        float inv_t = 1.0f / temperature;
        float w = (tid < k && sm_top_idx[tid] < vocab_size) ? expf((sm_top_val[tid] - max_v) * inv_t) : 0.0f;
        sm_prob[tid] = w;
        __syncthreads();

        if (tid == 0) {
            float sum_w = 0.0f;
            for (int i = 0; i < k; ++i) sum_w += sm_prob[i];
            float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;

            float cum = 0.0f;
            int cutoff = 0;
            for (int i = 0; i < k; ++i) {
                if (sm_top_idx[i] >= vocab_size) break;
                float p = sm_prob[i] * inv_sum;
                sm_prob[i] = p;
                if (i > 0 && cum >= top_p) break;
                cutoff = i;
                cum += p;
            }
            float kept_mass = 0.0f;
            for (int i = 0; i <= cutoff; ++i) kept_mass += sm_prob[i];

            uint64_t rng_step = (d_step != nullptr) ? static_cast<uint64_t>(*d_step) : 0ULL;
            float u = philox4x32_uniform(rng_seed, rng_step);

            float target = u * kept_mass;
            float acc = 0.0f;
            int32_t chosen = sm_top_idx[cutoff];
            for (int i = 0; i <= cutoff; ++i) {
                acc += sm_prob[i];
                if (acc > target) {
                    chosen = sm_top_idx[i];
                    break;
                }
            }
            *retire_cnt = 0u;
            apply_self_feed_update(
                chosen, d_token_id, d_out_tokens, d_pos, d_kv_len, d_step, d_stop_flag, ignore_eos
            );
        }
        return;
    }

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float inv_t = 1.0f / temperature;

    float lm = -3.402823466e+38f;
    for (int i = start + tid; i < end; i += 256) {
        float v = logits[i];
        if (isfinite(v) && v > lm) lm = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, off));
    if (lane == 0) sm_top_val[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? sm_top_val[lane] : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        if (lane == 0) sm_top_val[0] = bm;
    }
    __syncthreads();
    float blk_max = sm_top_val[0];

    float lsum = 0.0f;
    for (int i = start + tid; i < end; i += 256) {
        float v = logits[i];
        if (isfinite(v)) lsum += expf((v - blk_max) * inv_t);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    if (lane == 0) sm_prob[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < 8) ? sm_prob[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bs += __shfl_xor_sync(0xffffffffu, bs, off);
        if (lane == 0) {
            cand_val[blockIdx.x] = blk_max;
            cand_val[gridDim.x + blockIdx.x] = bs;
            __threadfence();
            uint32_t ticket = atomicAdd(retire_cnt, 1u);
            sm_is_last = (ticket == static_cast<uint32_t>(gridDim.x - 1));
        }
    }
    __syncthreads();
    if (!sm_is_last) return;

    if (tid == 0) {
        float gmax = -3.402823466e+38f;
        for (int b = 0; b < gridDim.x; ++b) {
            float m = __ldcg(&cand_val[b]);
            sm_top_val[b] = m;
            sm_prob[b] = __ldcg(&cand_val[gridDim.x + b]);
            if (m > gmax) gmax = m;
        }
        float gsum = 0.0f;
        for (int b = 0; b < gridDim.x; ++b) {
            float bm = sm_prob[b] * expf((sm_top_val[b] - gmax) * inv_t);
            sm_prob[b] = bm;
            gsum += bm;
        }
        sm_top_val[128] = gmax;
        sm_top_val[129] = gsum;
    }
    __syncthreads();

    float max_v = sm_top_val[128];
    float total_sum = sm_top_val[129];
    float inv_total = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    uint64_t rng_step = (d_step != nullptr) ? static_cast<uint64_t>(*d_step) : 0ULL;
    float u_rand = philox4x32_uniform(rng_seed, rng_step);

    constexpr uint64_t MASS_SCALE = (1ULL << 40);

    if (top_k <= 0 && top_p >= 1.0f) {
        if (tid == 0) {
            float target = u_rand * total_sum;
            float acc = 0.0f;
            int chosen_blk = gridDim.x - 1;
            float rem = 0.0f;
            for (int b = 0; b < gridDim.x; ++b) {
                float bm = sm_prob[b];
                if (acc + bm > target) {
                    chosen_blk = b;
                    rem = target - acc;
                    break;
                }
                acc += bm;
            }
            sm_top_idx[0] = chosen_blk;
            sm_top_val[130] = rem;
            sm_running_m = 0ULL;
            sm_chosen = -1;
        }
        __syncthreads();
        int b_star = sm_top_idx[0];
        int bs = b_star * chunk;
        int be = min(bs + chunk, vocab_size);
        float blk_mass = sm_prob[b_star];
        float rem = sm_top_val[130];
        uint64_t target_u64 = (blk_mass > 0.0f)
            ? static_cast<uint64_t>(static_cast<double>(rem / blk_mass) * static_cast<double>(MASS_SCALE))
            : 0ULL;
        float inv_bm = (blk_mass > 0.0f) ? (1.0f / blk_mass) : 0.0f;
        int32_t last_valid = bs;
        for (int base = bs; base < be; base += 256) {
            int i = base + tid;
            uint64_t mi = 0ULL;
            if (i < be) {
                float v = logits[i];
                if (isfinite(v)) {
                    float p = expf((v - max_v) * inv_t) * inv_bm;
                    mi = static_cast<uint64_t>(static_cast<double>(p) * static_cast<double>(MASS_SCALE) + 0.5);
                }
            }
            uint64_t incl = block_scan_incl_u64_256(mi, sm_scan_m);
            uint64_t excl = incl - mi;
            uint64_t g_excl = sm_running_m + excl;
            uint64_t g_incl = sm_running_m + incl;
            if (i < be && mi > 0ULL && g_excl <= target_u64 && target_u64 < g_incl) {
                sm_chosen = i;
            }
            __syncthreads();
            if (tid == 255) sm_running_m += incl;
            __syncthreads();
            if (sm_chosen >= 0) break;
            last_valid = min(base + 255, be - 1);
        }
        if (tid == 0) {
            int32_t chosen = (sm_chosen >= 0) ? sm_chosen : last_valid;
            *retire_cnt = 0u;
            apply_self_feed_update(
                chosen, d_token_id, d_out_tokens, d_pos, d_kv_len, d_step, d_stop_flag, ignore_eos
            );
        }
        return;
    }

    uint32_t k_limit = (top_k > 0) ? static_cast<uint32_t>(top_k) : static_cast<uint32_t>(vocab_size);
    if (k_limit > static_cast<uint32_t>(vocab_size)) k_limit = static_cast<uint32_t>(vocab_size);

    for (int b = tid; b < 2048; b += 256) {
        sm_work.full.hist_m[b] = 0ULL;
        sm_work.full.hist_c[b] = 0u;
    }
    __syncthreads();
    for (int i = tid; i < vocab_size; i += 256) {
        float v = logits[i];
        float fv = isfinite(v) ? v : -3.402823466e+38f;
        uint32_t u = float_to_ordered_u32(fv);
        uint64_t mi = 0ULL;
        if (isfinite(v)) {
            float p = expf((v - max_v) * inv_t) * inv_total;
            mi = static_cast<uint64_t>(static_cast<double>(p) * static_cast<double>(MASS_SCALE) + 0.5);
        }
        uint32_t bin = u >> 21;
        atomicAdd(&sm_work.full.hist_m[bin], static_cast<unsigned long long>(mi));
        atomicAdd(&sm_work.full.hist_c[bin], 1u);
    }
    __syncthreads();

    uint64_t local_m = 0ULL;
    for (int b = tid; b < 2048; b += 256) local_m += static_cast<uint64_t>(sm_work.full.hist_m[b]);
    uint64_t tot_m_scan = block_scan_incl_u64_256(local_m, sm_scan_m);
    if (tid == 255) sm_running_m = tot_m_scan;
    __syncthreads();
    uint64_t total_fix_mass = sm_running_m;
    uint64_t target_mass = (top_p >= 1.0f)
        ? total_fix_mass
        : static_cast<uint64_t>(ceil(static_cast<double>(top_p) * static_cast<double>(total_fix_mass)));
    if (target_mass > total_fix_mass) target_mass = total_fix_mass;
    if (target_mass == 0ULL) target_mass = 1ULL;

    uint64_t rem_mass = target_mass;
    uint32_t rem_k = k_limit;
    uint64_t above_mass_tot = 0ULL;
    uint32_t above_cnt_tot = 0u;

    find_radix_pivot_topp_topk_256<2048>(
        sm_work.full.hist_m, sm_work.full.hist_c, rem_mass, rem_k,
        sm_scan_m, sm_scan, &sm_pivot, &sm_above_m, &sm_above
    );
    uint32_t b0 = sm_pivot;
    uint32_t prefix = b0 << 21;
    above_mass_tot += sm_above_m;
    above_cnt_tot += sm_above;
    rem_mass = (target_mass > above_mass_tot) ? (target_mass - above_mass_tot) : 1ULL;
    rem_k = (k_limit > above_cnt_tot) ? (k_limit - above_cnt_tot) : 1u;

    for (int b = tid; b < 2048; b += 256) {
        sm_work.full.hist_m[b] = 0ULL;
        sm_work.full.hist_c[b] = 0u;
    }
    __syncthreads();
    for (int i = tid; i < vocab_size; i += 256) {
        float v = logits[i];
        float fv = isfinite(v) ? v : -3.402823466e+38f;
        uint32_t u = float_to_ordered_u32(fv);
        if ((u >> 21) == b0) {
            uint64_t mi = 0ULL;
            if (isfinite(v)) {
                float p = expf((v - max_v) * inv_t) * inv_total;
                mi = static_cast<uint64_t>(static_cast<double>(p) * static_cast<double>(MASS_SCALE) + 0.5);
            }
            uint32_t bin = (u >> 10) & 0x7FFu;
            atomicAdd(&sm_work.full.hist_m[bin], static_cast<unsigned long long>(mi));
            atomicAdd(&sm_work.full.hist_c[bin], 1u);
        }
    }
    __syncthreads();

    find_radix_pivot_topp_topk_256<2048>(
        sm_work.full.hist_m, sm_work.full.hist_c, rem_mass, rem_k,
        sm_scan_m, sm_scan, &sm_pivot, &sm_above_m, &sm_above
    );
    uint32_t b1 = sm_pivot;
    prefix |= (b1 << 10);
    above_mass_tot += sm_above_m;
    above_cnt_tot += sm_above;
    rem_mass = (target_mass > above_mass_tot) ? (target_mass - above_mass_tot) : 1ULL;
    rem_k = (k_limit > above_cnt_tot) ? (k_limit - above_cnt_tot) : 1u;

    for (int b = tid; b < 1024; b += 256) {
        sm_work.full.hist_m[b] = 0ULL;
        sm_work.full.hist_c[b] = 0u;
    }
    __syncthreads();
    for (int i = tid; i < vocab_size; i += 256) {
        float v = logits[i];
        float fv = isfinite(v) ? v : -3.402823466e+38f;
        uint32_t u = float_to_ordered_u32(fv);
        if ((u >> 10) == (prefix >> 10)) {
            uint64_t mi = 0ULL;
            if (isfinite(v)) {
                float p = expf((v - max_v) * inv_t) * inv_total;
                mi = static_cast<uint64_t>(static_cast<double>(p) * static_cast<double>(MASS_SCALE) + 0.5);
            }
            uint32_t bin = u & 0x3FFu;
            atomicAdd(&sm_work.full.hist_m[bin], static_cast<unsigned long long>(mi));
            atomicAdd(&sm_work.full.hist_c[bin], 1u);
        }
    }
    __syncthreads();

    find_radix_pivot_topp_topk_256<1024>(
        sm_work.full.hist_m, sm_work.full.hist_c, rem_mass, rem_k,
        sm_scan_m, sm_scan, &sm_pivot, &sm_above_m, &sm_above
    );
    uint32_t b2 = sm_pivot;
    uint32_t thresh_u = prefix | b2;
    above_mass_tot += sm_above_m;
    above_cnt_tot += sm_above;

    uint32_t eq_total = sm_work.full.hist_c[b2];
    uint64_t eq_total_mass = static_cast<uint64_t>(sm_work.full.hist_m[b2]);
    uint64_t m_eq = (eq_total > 0u) ? (eq_total_mass / static_cast<uint64_t>(eq_total)) : 0ULL;
    uint32_t max_by_k = (k_limit > above_cnt_tot) ? (k_limit - above_cnt_tot) : 0u;
    uint32_t need_by_p = (m_eq > 0ULL && target_mass > above_mass_tot)
        ? static_cast<uint32_t>((target_mass - above_mass_tot + m_eq - 1ULL) / m_eq)
        : 1u;
    uint32_t eq_keep = min(eq_total, min(max_by_k, need_by_p));
    if (above_cnt_tot == 0u && eq_keep == 0u) eq_keep = 1u;

    uint64_t kept_mass = above_mass_tot + static_cast<uint64_t>(eq_keep) * m_eq;
    uint64_t target_sample = (kept_mass > 0ULL)
        ? static_cast<uint64_t>(static_cast<double>(u_rand) * static_cast<double>(kept_mass))
        : 0ULL;
    if (kept_mass > 0ULL && target_sample >= kept_mass) target_sample = kept_mass - 1ULL;

    if (tid == 0) {
        sm_running_m = 0ULL;
        sm_eq_seen = 0u;
        sm_chosen = vocab_size;
    }
    __syncthreads();

    for (int base = 0; base < vocab_size; base += 256) {
        int i = base + tid;
        bool valid = (i < vocab_size);
        bool is_gt = false;
        bool is_eq = false;
        uint64_t mi = 0ULL;
        if (valid) {
            float v = logits[i];
            float fv = isfinite(v) ? v : -3.402823466e+38f;
            uint32_t u = float_to_ordered_u32(fv);
            is_gt = (u > thresh_u);
            is_eq = (u == thresh_u);
            if ((is_gt || is_eq) && isfinite(v)) {
                float p = expf((v - max_v) * inv_t) * inv_total;
                mi = static_cast<uint64_t>(static_cast<double>(p) * static_cast<double>(MASS_SCALE) + 0.5);
            }
        }
        uint32_t eq_incl = block_scan_incl_u32_256(is_eq ? 1u : 0u, sm_scan);
        uint32_t eq_rank = sm_eq_seen + eq_incl - (is_eq ? 1u : 0u);
        bool keep = is_gt || (is_eq && eq_rank < eq_keep);
        uint64_t my_m = keep ? mi : 0ULL;
        uint64_t m_incl = block_scan_incl_u64_256(my_m, sm_scan_m);
        uint64_t m_excl = m_incl - my_m;
        uint64_t g_excl = sm_running_m + m_excl;
        uint64_t g_incl = sm_running_m + m_incl;
        if (keep) {
            if (kept_mass == 0ULL) {
                atomicMin(&sm_chosen, i);
            } else if (g_excl <= target_sample && target_sample < g_incl) {
                sm_chosen = i;
            }
        }
        __syncthreads();
        if (tid == 255) {
            sm_running_m += m_incl;
            sm_eq_seen += eq_incl;
        }
        __syncthreads();
        if (sm_chosen < vocab_size) break;
    }

    if (tid == 0) {
        int32_t chosen = (sm_chosen < vocab_size) ? sm_chosen : 0;
        *retire_cnt = 0u;
        apply_self_feed_update(
            chosen, d_token_id, d_out_tokens, d_pos, d_kv_len, d_step, d_stop_flag, ignore_eos
        );
    }
}

__global__ void gemma4_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        dst[i] = __bfloat162float(src[i]);
    }
}

}


namespace gemma4_prefill_util_internal {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float* smem, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wval = (lane < num_warps) ? smem[lane] : 0.0f;
        wval = warp_reduce_sum(wval);
        if (lane == 0) {
            smem[0] = wval;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void block_reduce_sum2_f32(
    float v0,
    float v1,
    float* smem0,
    float* smem1,
    int num_warps,
    float& out0,
    float& out1
) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    if (lane == 0) {
        smem0[warp_id] = v0;
        smem1[warp_id] = v1;
    }
    __syncthreads();
    if (warp_id == 0) {
        float w0 = (lane < num_warps) ? smem0[lane] : 0.0f;
        float w1 = (lane < num_warps) ? smem1[lane] : 0.0f;
        w0 = warp_reduce_sum(w0);
        w1 = warp_reduce_sum(w1);
        if (lane == 0) {
            smem0[0] = w0;
            smem1[0] = w1;
        }
    }
    __syncthreads();
    out0 = smem0[0];
    out1 = smem1[0];
}

__device__ __forceinline__ float gelu_tanh_f32(float g, float u) {
    float g3 = g * g * g;
    float inner = 0.7978845608f * (g + 0.044715f * g3);
    return 0.5f * g * (1.0f + tanhf(inner)) * u;
}

}

extern "C" {

__global__ void gemma4_prefill_embed_lookup_scale(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int num_vec = H >> 3;
    int64_t tok = static_cast<int64_t>(token_ids[m]);
    const uint4* src = reinterpret_cast<const uint4*>(embed_table + tok * H);
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H);
    const __nv_bfloat162 scale2 = __bfloat162bfloat162(__float2bfloat16(53.0f));
    for (int i = tid; i < num_vec; i += blockDim.x) {
        uint4 v = src[i];
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = __hmul2(p[j], scale2);
        }
        dst[i] = v;
    }
}

__global__ void gemma4_prefill_rmsnorm_h2816(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out,
    int M,
    float eps
) {
    using namespace gemma4_prefill_util_internal;
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * 2816);
    uint4* out_row = reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * 2816);

    uint4 xv = x_row[tid];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float xf[8];
    float sum_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(xp[j]);
        xf[2 * j] = f2.x;
        xf[2 * j + 1] = f2.y;
        sum_sq += f2.x * f2.x + f2.y * f2.y;
    }

    __shared__ float smem[16];
    float total_sq = block_reduce_sum_f32(sum_sq, smem, 11);
    float inv = rsqrtf(total_sq * (1.0f / 2816.0f) + eps);

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    if (w != nullptr) {
        uint4 wv = reinterpret_cast<const uint4*>(w)[tid];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            op[j] = __floats2bfloat162_rn((xf[2 * j] * inv) * wf.x, (xf[2 * j + 1] * inv) * wf.y);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            op[j] = __floats2bfloat162_rn(xf[2 * j] * inv, xf[2 * j + 1] * inv);
        }
    }
    out_row[tid] = ov;
}

__global__ void gemma4_prefill_post_attn_residual_pre_ffn(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ w_post_attn,
    const __nv_bfloat16* r1,
    const __nv_bfloat16* __restrict__ w_pre_ffn,
    const __nv_bfloat16* __restrict__ w_pre_ffn_2,
    const __nv_bfloat16* __restrict__ w_router_scale,
    __nv_bfloat16* r2_out,
    __nv_bfloat16* __restrict__ x_mlp_out,
    __nv_bfloat16* __restrict__ x_moe_out,
    __nv_bfloat16* __restrict__ x_router_out,
    int M,
    float eps
) {
    using namespace gemma4_prefill_util_internal;
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int64_t row_off = static_cast<int64_t>(m) * 2816;

    uint4 av = reinterpret_cast<const uint4*>(attn_out + row_off)[tid];
    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
    float af[8];
    float sum_sq1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(ap[j]);
        af[2 * j] = f2.x;
        af[2 * j + 1] = f2.y;
        sum_sq1 += f2.x * f2.x + f2.y * f2.y;
    }

    __shared__ float smem[16];
    float inv1 = rsqrtf(block_reduce_sum_f32(sum_sq1, smem, 11) * (1.0f / 2816.0f) + eps);

    uint4 wpa = reinterpret_cast<const uint4*>(w_post_attn)[tid];
    uint4 r1v = reinterpret_cast<const uint4*>(r1 + row_off)[tid];
    const __nv_bfloat162* wpap = reinterpret_cast<const __nv_bfloat162*>(&wpa);
    const __nv_bfloat162* r1p = reinterpret_cast<const __nv_bfloat162*>(&r1v);

    uint4 r2v;
    __nv_bfloat162* r2p = reinterpret_cast<__nv_bfloat162*>(&r2v);
    float r2f[8];
    float sum_sq2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wpap[j]);
        __nv_bfloat162 n2 = __floats2bfloat162_rn((af[2 * j] * inv1) * wf.x, (af[2 * j + 1] * inv1) * wf.y);
        __nv_bfloat162 s2 = __hadd2(n2, r1p[j]);
        r2p[j] = s2;
        float2 f2 = __bfloat1622float2(s2);
        r2f[2 * j] = f2.x;
        r2f[2 * j + 1] = f2.y;
        sum_sq2 += f2.x * f2.x + f2.y * f2.y;
    }
    reinterpret_cast<uint4*>(r2_out + row_off)[tid] = r2v;

    float inv2 = rsqrtf(block_reduce_sum_f32(sum_sq2, smem, 11) * (1.0f / 2816.0f) + eps);

    uint4 wf1 = reinterpret_cast<const uint4*>(w_pre_ffn)[tid];
    uint4 wf2 = reinterpret_cast<const uint4*>(w_pre_ffn_2)[tid];
    uint4 wrs = reinterpret_cast<const uint4*>(w_router_scale)[tid];
    const __nv_bfloat162* wf1p = reinterpret_cast<const __nv_bfloat162*>(&wf1);
    const __nv_bfloat162* wf2p = reinterpret_cast<const __nv_bfloat162*>(&wf2);
    const __nv_bfloat162* wrsp = reinterpret_cast<const __nv_bfloat162*>(&wrs);

    uint4 o_mlp, o_moe, o_rtr;
    __nv_bfloat162* o_mlpp = reinterpret_cast<__nv_bfloat162*>(&o_mlp);
    __nv_bfloat162* o_moep = reinterpret_cast<__nv_bfloat162*>(&o_moe);
    __nv_bfloat162* o_rtrp = reinterpret_cast<__nv_bfloat162*>(&o_rtr);
    const float root_size = 0.01884445920586586f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float u0 = r2f[2 * j] * inv2;
        float u1 = r2f[2 * j + 1] * inv2;
        float2 f1 = __bfloat1622float2(wf1p[j]);
        float2 f2 = __bfloat1622float2(wf2p[j]);
        o_mlpp[j] = __floats2bfloat162_rn(u0 * f1.x, u1 * f1.y);
        o_moep[j] = __floats2bfloat162_rn(u0 * f2.x, u1 * f2.y);
        __nv_bfloat162 u_bf = __floats2bfloat162_rn(u0, u1);
        __nv_bfloat162 us_bf = __hmul2(u_bf, wrsp[j]);
        float2 usf = __bfloat1622float2(us_bf);
        o_rtrp[j] = __floats2bfloat162_rn(usf.x * root_size, usf.y * root_size);
    }
    reinterpret_cast<uint4*>(x_mlp_out + row_off)[tid] = o_mlp;
    reinterpret_cast<uint4*>(x_moe_out + row_off)[tid] = o_moe;
    reinterpret_cast<uint4*>(x_router_out + row_off)[tid] = o_rtr;
}

__global__ void gemma4_prefill_geglu_tanh_bf16(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int M,
    int I
) {
    using namespace gemma4_prefill_util_internal;
    int vec_per_row = I >> 3;
    int total_vecs = M * vec_per_row;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;
    int m = idx / vec_per_row;
    int c = idx % vec_per_row;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up + static_cast<int64_t>(m) * (2 * I));
    const uint4* u_ptr = reinterpret_cast<const uint4*>(gate_up + static_cast<int64_t>(m) * (2 * I) + I);
    uint4* o_ptr = reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * I);

    uint4 gv = g_ptr[c];
    uint4 uv = u_ptr[c];
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gp[j]);
        float2 uf = __bfloat1622float2(up[j]);
        op[j] = __floats2bfloat162_rn(gelu_tanh_f32(gf.x, uf.x), gelu_tanh_f32(gf.y, uf.y));
    }
    o_ptr[c] = ov;
}

__global__ void gemma4_prefill_logit_softcap_f32(
    const float* in_logits,
    float* out_logits,
    int N,
    float cap
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float inv_cap = 1.0f / cap;
    out_logits[idx] = cap * tanhf(in_logits[idx] * inv_cap);
}

}

namespace gemma4_prefill_opt {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_ptr, const void* gmem_ptr, bool valid) {
    uint32_t saddr = smem_u32(smem_ptr);
    int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_ptr), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_raw(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = smem_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint64_t make_desc_128b(const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
    d |= static_cast<uint64_t>(16u >> 4) << 16;
    d |= static_cast<uint64_t>(1024u >> 4) << 32;
    d |= static_cast<uint64_t>(1) << 62;
    return d;
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void wgmma_m64n64k16_ss_acc(float d[32], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b)
    );
}

__device__ __forceinline__ void wgmma_m64n128k16_ss_acc(float d[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64, %65, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b)
    );
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t saddr = smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t saddr = smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float gelu_tanh(float g, float u) {
    float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (1.0f + tanhf(inner)) * u;
}

__device__ __forceinline__ int warp_scan_incl(int val, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    return val;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

}

extern "C" {

__global__ void gemma4_moe_sort_small(
    const int32_t* __restrict__ top_k_idx,
    int32_t* __restrict__ sorted_tok_slot,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_count,
    int32_t* __restrict__ total_tiles,
    int T,
    int tile_m
) {
    using namespace gemma4_prefill_opt;
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_cur[128];
    __shared__ int32_t w_c[4];
    __shared__ int32_t w_t[4];

    const int tid = threadIdx.x;
    if (tid < 128) s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < T; i += blockDim.x) {
        atomicAdd(&s_cnt[top_k_idx[i]], 1);
    }
    __syncthreads();

    if (tid < 128) {
        int warp = tid >> 5;
        int lane = tid & 31;
        int c = s_cnt[tid];
        int nt = (c + tile_m - 1) / tile_m;
        int sc = warp_scan_incl(c, lane);
        int st = warp_scan_incl(nt, lane);
        if (lane == 31) {
            w_c[warp] = sc;
            w_t[warp] = st;
        }
        __syncthreads();
        int base_c = 0;
        int base_t = 0;
        for (int w = 0; w < warp; ++w) {
            base_c += w_c[w];
            base_t += w_t[w];
        }
        int off_c = base_c + sc - c;
        int off_t = base_t + st - nt;
        s_cur[tid] = off_c;
        if (tid == 127) {
            *total_tiles = base_t + st;
        }
        for (int k = 0; k < nt; ++k) {
            int start = k * tile_m;
            int cnt = c - start;
            if (cnt > tile_m) cnt = tile_m;
            tile_expert[off_t + k] = tid;
            tile_m_start[off_t + k] = off_c + start;
            tile_m_count[off_t + k] = cnt;
        }
    } else {
        __syncthreads();
    }
    __syncthreads();

    for (int i = tid; i < T; i += blockDim.x) {
        int e = top_k_idx[i];
        int pos = atomicAdd(&s_cur[e], 1);
        sorted_tok_slot[pos] = i;
    }
}

__global__ void gemma4_moe_hist_parallel(
    const int32_t* __restrict__ top_k_idx,
    int32_t* __restrict__ d_counts,
    int T
) {
    __shared__ int32_t sc[128];
    const int tid = threadIdx.x;
    if (tid < 128) sc[tid] = 0;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < T; i += stride) {
        atomicAdd(&sc[top_k_idx[i]], 1);
    }
    __syncthreads();

    if (tid < 128 && sc[tid] > 0) {
        atomicAdd(&d_counts[tid], sc[tid]);
    }
}

__global__ void gemma4_moe_prefix_tiles(
    int32_t* __restrict__ d_counts,
    int32_t* __restrict__ d_cursor,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_count,
    int32_t* __restrict__ total_tiles,
    int tile_m
) {
    using namespace gemma4_prefill_opt;
    __shared__ int32_t w_c[4];
    __shared__ int32_t w_t[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int c = d_counts[tid];
    d_counts[tid] = 0;
    int nt = (c + tile_m - 1) / tile_m;

    int sc = warp_scan_incl(c, lane);
    int st = warp_scan_incl(nt, lane);
    if (lane == 31) {
        w_c[warp] = sc;
        w_t[warp] = st;
    }
    __syncthreads();

    int base_c = 0;
    int base_t = 0;
    for (int w = 0; w < warp; ++w) {
        base_c += w_c[w];
        base_t += w_t[w];
    }
    int off_c = base_c + sc - c;
    int off_t = base_t + st - nt;
    d_cursor[tid] = off_c;
    if (tid == 127) {
        *total_tiles = base_t + st;
    }
    for (int k = 0; k < nt; ++k) {
        int start = k * tile_m;
        int cnt = c - start;
        if (cnt > tile_m) cnt = tile_m;
        tile_expert[off_t + k] = tid;
        tile_m_start[off_t + k] = off_c + start;
        tile_m_count[off_t + k] = cnt;
    }
}

__global__ void gemma4_moe_scatter_parallel(
    const int32_t* __restrict__ top_k_idx,
    int32_t* __restrict__ d_cursor,
    int32_t* __restrict__ sorted_tok_slot,
    int T
) {
    __shared__ int32_t sc[128];
    __shared__ int32_t sb[128];
    const int tid = threadIdx.x;
    if (tid < 128) sc[tid] = 0;
    __syncthreads();

    const int idx = blockIdx.x * blockDim.x + tid;
    int e = -1;
    int local_off = 0;
    if (idx < T) {
        e = top_k_idx[idx];
        local_off = atomicAdd(&sc[e], 1);
    }
    __syncthreads();

    if (tid < 128 && sc[tid] > 0) {
        sb[tid] = atomicAdd(&d_cursor[tid], sc[tid]);
    }
    __syncthreads();

    if (idx < T) {
        sorted_tok_slot[sb[e] + local_off] = idx;
    }
}

__global__ void gemma4_moe_tc32_gate_up_geglu(
    const __nv_bfloat16* __restrict__ x_moe,
    const __nv_bfloat16* __restrict__ w_gate_up,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ mid_out,
    int swap_grid
) {
    using namespace gemma4_prefill_opt;
    const int tile_idx = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_idx >= d_num_tiles[0]) return;
    const int n_tile = swap_grid ? blockIdx.x : blockIdx.y;

    const int e = tile_expert[tile_idx];
    const int t_start = tile_start[tile_idx];
    const int m_cnt = tile_count[tile_idx];
    const bool has_hi = (m_cnt > 16);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wk = warp_id >> 2;
    const int wn = warp_id & 3;
    const int group_id = lane >> 2;
    const int t_id = lane & 3;

    __shared__ int32_t sTok[32];
    if (tid < m_cnt) {
        sTok[tid] = sorted_pair_ids[t_start + tid] >> 3;
    }
    __syncthreads();

    extern __shared__ __nv_bfloat16 smem_bf16[];
    __nv_bfloat16* sA = smem_bf16;
    __nv_bfloat16* sBg = smem_bf16 + 4 * 4096;
    __nv_bfloat16* sBu = sBg + 4 * 4096;

    const int64_t expert_stride = 1408LL * 2816LL;
    const __nv_bfloat16* wg_base = w_gate_up + static_cast<int64_t>(e) * expert_stride + static_cast<int64_t>(n_tile * 32) * 2816LL;
    const __nv_bfloat16* wu_base = wg_base + 704LL * 2816LL;

    auto load_stage = [&](int stage, int k_base) {
        {
            int rA = tid >> 4;
            int cA = tid & 15;
            int physA = cA ^ (rA & 7);
            cp_async_cg_16_pred(
                sA + stage * 4096 + rA * 128 + (physA << 3),
                x_moe + static_cast<int64_t>(rA < m_cnt ? sTok[rA] : 0) * 2816LL + k_base + (cA << 3),
                rA < m_cnt);
        }
        if (has_hi) {
            int rA = 16 + (tid >> 4);
            int cA = tid & 15;
            int physA = cA ^ (rA & 7);
            cp_async_cg_16_pred(
                sA + stage * 4096 + rA * 128 + (physA << 3),
                x_moe + static_cast<int64_t>(rA < m_cnt ? sTok[rA] : 0) * 2816LL + k_base + (cA << 3),
                rA < m_cnt);
        }
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int idx = tid + rep * 256;
            int r = idx >> 4;
            int c = idx & 15;
            int phys_c = c ^ (r & 7);
            int off = stage * 4096 + r * 128 + (phys_c << 3);
            cp_async_cg_16_raw(sBg + off, wg_base + static_cast<int64_t>(r) * 2816LL + k_base + (c << 3));
            cp_async_cg_16_raw(sBu + off, wu_base + static_cast<int64_t>(r) * 2816LL + k_base + (c << 3));
        }
        cp_async_commit();
    };

    load_stage(0, 0);
    load_stage(1, 128);
    load_stage(2, 256);

    float ag0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ag1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int ks = 0; ks < 22; ++ks) {
        if (ks + 2 < 22) cp_async_wait<2>();
        else if (ks + 1 < 22) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (ks + 3 < 22) {
            load_stage((ks + 3) & 3, (ks + 3) * 128);
        }

        int cur = ks & 3;
        const __nv_bfloat16* pA = sA + cur * 4096;
        const __nv_bfloat16* pBg = sBg + cur * 4096;
        const __nv_bfloat16* pBu = sBu + cur * 4096;

        int k_off = wk * 64;
#pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int kc = k_off + kk;
            int b_r = wn * 8 + (lane & 7);
            int b_c = (kc >> 3) + ((lane >> 3) & 1);
            int b_off = b_r * 128 + ((b_c ^ (b_r & 7)) << 3);
            uint32_t bg0, bg1, bu0, bu1;
            ldmatrix_x2(bg0, bg1, pBg + b_off);
            ldmatrix_x2(bu0, bu1, pBu + b_off);

            int a_r = lane & 15;
            int a_c = (kc >> 3) + ((lane >> 4) & 1);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, pA + a_r * 128 + ((a_c ^ (a_r & 7)) << 3));
            mma_m16n8k16_bf16(ag0[0], ag0[1], ag0[2], ag0[3], a0, a1, a2, a3, bg0, bg1);
            mma_m16n8k16_bf16(au0[0], au0[1], au0[2], au0[3], a0, a1, a2, a3, bu0, bu1);

            if (has_hi) {
                int a_r2 = 16 + a_r;
                ldmatrix_x4(a0, a1, a2, a3, pA + a_r2 * 128 + ((a_c ^ (a_r2 & 7)) << 3));
                mma_m16n8k16_bf16(ag1[0], ag1[1], ag1[2], ag1[3], a0, a1, a2, a3, bg0, bg1);
                mma_m16n8k16_bf16(au1[0], au1[1], au1[2], au1[3], a0, a1, a2, a3, bu0, bu1);
            }
        }
    }

    __syncthreads();
    float* red_g = reinterpret_cast<float*>(smem_bf16);
    float* red_u = red_g + 1024;
    int r0 = group_id;
    int r1 = group_id + 8;
    int col_l = wn * 8 + t_id * 2;
    if (wk == 1) {
        red_g[r0 * 32 + col_l] = ag0[0];
        red_g[r0 * 32 + col_l + 1] = ag0[1];
        red_g[r1 * 32 + col_l] = ag0[2];
        red_g[r1 * 32 + col_l + 1] = ag0[3];
        red_u[r0 * 32 + col_l] = au0[0];
        red_u[r0 * 32 + col_l + 1] = au0[1];
        red_u[r1 * 32 + col_l] = au0[2];
        red_u[r1 * 32 + col_l + 1] = au0[3];
        if (has_hi) {
            red_g[(r0 + 16) * 32 + col_l] = ag1[0];
            red_g[(r0 + 16) * 32 + col_l + 1] = ag1[1];
            red_g[(r1 + 16) * 32 + col_l] = ag1[2];
            red_g[(r1 + 16) * 32 + col_l + 1] = ag1[3];
            red_u[(r0 + 16) * 32 + col_l] = au1[0];
            red_u[(r0 + 16) * 32 + col_l + 1] = au1[1];
            red_u[(r1 + 16) * 32 + col_l] = au1[2];
            red_u[(r1 + 16) * 32 + col_l + 1] = au1[3];
        }
    }
    __syncthreads();
    if (wk == 0) {
        int col = n_tile * 32 + col_l;
        if (r0 < m_cnt) {
            *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<int64_t>(t_start + r0) * 704LL + col) =
                __floats2bfloat162_rn(
                    gelu_tanh(ag0[0] + red_g[r0 * 32 + col_l], au0[0] + red_u[r0 * 32 + col_l]),
                    gelu_tanh(ag0[1] + red_g[r0 * 32 + col_l + 1], au0[1] + red_u[r0 * 32 + col_l + 1]));
        }
        if (r1 < m_cnt) {
            *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<int64_t>(t_start + r1) * 704LL + col) =
                __floats2bfloat162_rn(
                    gelu_tanh(ag0[2] + red_g[r1 * 32 + col_l], au0[2] + red_u[r1 * 32 + col_l]),
                    gelu_tanh(ag0[3] + red_g[r1 * 32 + col_l + 1], au0[3] + red_u[r1 * 32 + col_l + 1]));
        }
        if (has_hi) {
            if (r0 + 16 < m_cnt) {
                *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<int64_t>(t_start + r0 + 16) * 704LL + col) =
                    __floats2bfloat162_rn(
                        gelu_tanh(ag1[0] + red_g[(r0 + 16) * 32 + col_l], au1[0] + red_u[(r0 + 16) * 32 + col_l]),
                        gelu_tanh(ag1[1] + red_g[(r0 + 16) * 32 + col_l + 1], au1[1] + red_u[(r0 + 16) * 32 + col_l + 1]));
            }
            if (r1 + 16 < m_cnt) {
                *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<int64_t>(t_start + r1 + 16) * 704LL + col) =
                    __floats2bfloat162_rn(
                        gelu_tanh(ag1[2] + red_g[(r1 + 16) * 32 + col_l], au1[2] + red_u[(r1 + 16) * 32 + col_l]),
                        gelu_tanh(ag1[3] + red_g[(r1 + 16) * 32 + col_l + 1], au1[3] + red_u[(r1 + 16) * 32 + col_l + 1]));
            }
        }
    }
}

__global__ void gemma4_moe_tc32_down(
    const __nv_bfloat16* __restrict__ mid_in,
    const __nv_bfloat16* __restrict__ w_down,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ down_tmp,
    int swap_grid
) {
    using namespace gemma4_prefill_opt;
    const int tile_idx = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_idx >= d_num_tiles[0]) return;
    const int n_tile = swap_grid ? blockIdx.x : blockIdx.y;

    const int e = tile_expert[tile_idx];
    const int t_start = tile_start[tile_idx];
    const int m_cnt = tile_count[tile_idx];
    const bool has_hi = (m_cnt > 16);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_id = lane & 3;

    __shared__ int32_t sPair[32];
    if (tid < m_cnt) {
        sPair[tid] = sorted_pair_ids[t_start + tid];
    }
    __syncthreads();

    extern __shared__ __nv_bfloat16 smem_bf16[];
    __nv_bfloat16* sA = smem_bf16;
    __nv_bfloat16* sB = smem_bf16 + 4 * 2048;

    const int64_t expert_stride = 2816LL * 704LL;
    const __nv_bfloat16* wd_base = w_down + static_cast<int64_t>(e) * expert_stride + static_cast<int64_t>(n_tile * 128) * 704LL;

    auto load_stage = [&](int stage, int k_base) {
        {
            int r = tid >> 3;
            int c = tid & 7;
            if (r < 16 || has_hi) {
                int phys_c = c ^ (r & 7);
                cp_async_cg_16_pred(
                    sA + stage * 2048 + r * 64 + (phys_c << 3),
                    mid_in + static_cast<int64_t>(t_start + (r < m_cnt ? r : 0)) * 704LL + k_base + (c << 3),
                    r < m_cnt);
            }
        }
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            int idx = tid + rep * 256;
            int r = idx >> 3;
            int c = idx & 7;
            int phys_c = c ^ (r & 7);
            cp_async_cg_16_raw(
                sB + stage * 8192 + r * 64 + (phys_c << 3),
                wd_base + static_cast<int64_t>(r) * 704LL + k_base + (c << 3));
        }
        cp_async_commit();
    };

    load_stage(0, 0);
    load_stage(1, 64);
    load_stage(2, 128);

    float acc0[2][4] = {{0.0f}};
    float acc1[2][4] = {{0.0f}};

    for (int ks = 0; ks < 11; ++ks) {
        if (ks + 2 < 11) cp_async_wait<2>();
        else if (ks + 1 < 11) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (ks + 3 < 11) {
            load_stage((ks + 3) & 3, (ks + 3) * 64);
        }

        int cur = ks & 3;
        const __nv_bfloat16* pA = sA + cur * 2048;
        const __nv_bfloat16* pB = sB + cur * 8192;

#pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int a_r = lane & 15;
            int a_c = (kk >> 3) + ((lane >> 4) & 1);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, pA + a_r * 64 + ((a_c ^ (a_r & 7)) << 3));
            uint32_t a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            if (has_hi) {
                int a_r2 = 16 + a_r;
                ldmatrix_x4(a4, a5, a6, a7, pA + a_r2 * 64 + ((a_c ^ (a_r2 & 7)) << 3));
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int b_r = warp_id * 16 + ni * 8 + (lane & 7);
                int b_c = (kk >> 3) + ((lane >> 3) & 1);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, pB + b_r * 64 + ((b_c ^ (b_r & 7)) << 3));
                mma_m16n8k16_bf16(acc0[ni][0], acc0[ni][1], acc0[ni][2], acc0[ni][3], a0, a1, a2, a3, b0, b1);
                if (has_hi) {
                    mma_m16n8k16_bf16(acc1[ni][0], acc1[ni][1], acc1[ni][2], acc1[ni][3], a4, a5, a6, a7, b0, b1);
                }
            }
        }
    }

    __syncthreads();
    __nv_bfloat16* sOut = smem_bf16;
    int r0 = group_id;
    int r1 = group_id + 8;
    int w_col = warp_id * 16;
    if (r0 < m_cnt) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c = w_col + ni * 8 + t_id * 2;
            *reinterpret_cast<__nv_bfloat162*>(sOut + r0 * 128 + c) = __floats2bfloat162_rn(acc0[ni][0], acc0[ni][1]);
        }
    }
    if (r1 < m_cnt) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c = w_col + ni * 8 + t_id * 2;
            *reinterpret_cast<__nv_bfloat162*>(sOut + r1 * 128 + c) = __floats2bfloat162_rn(acc0[ni][2], acc0[ni][3]);
        }
    }
    if (has_hi) {
        if (r0 + 16 < m_cnt) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c = w_col + ni * 8 + t_id * 2;
                *reinterpret_cast<__nv_bfloat162*>(sOut + (r0 + 16) * 128 + c) = __floats2bfloat162_rn(acc1[ni][0], acc1[ni][1]);
            }
        }
        if (r1 + 16 < m_cnt) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c = w_col + ni * 8 + t_id * 2;
                *reinterpret_cast<__nv_bfloat162*>(sOut + (r1 + 16) * 128 + c) = __floats2bfloat162_rn(acc1[ni][2], acc1[ni][3]);
            }
        }
    }
    __syncthreads();
    const int col_base = n_tile * 128;
    const int total_u4 = m_cnt * 16;
    for (int idx = tid; idx < total_u4; idx += 256) {
        int r = idx >> 4;
        int c = idx & 15;
        reinterpret_cast<uint4*>(down_tmp + static_cast<int64_t>(sPair[r]) * 2816LL + col_base)[c] =
            reinterpret_cast<const uint4*>(sOut + r * 128)[c];
    }
}

__global__ void gemma4_moe_wgmma_gate_up_geglu_bm64(
    const __nv_bfloat16* __restrict__ x_moe,
    const __nv_bfloat16* __restrict__ gate_up_proj,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ h_sorted
) {
    using namespace gemma4_prefill_opt;
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STAGES = 3;

    const int tile_id = blockIdx.x;
    if (tile_id >= *total_tiles) return;
    const int n_tile = blockIdx.y;

    const int expert = tile_expert[tile_id];
    const int m_start = tile_m_start[tile_id];
    const int m_count = tile_m_count[tile_id];
    const int n_base = n_tile * BN;

    extern __shared__ char smem_raw[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sBg = sA + STAGES * BM * BK;
    __nv_bfloat16* sBu = sBg + STAGES * BN * BK;
    int32_t* sTok = reinterpret_cast<int32_t*>(sBu + STAGES * BN * BK);

    const int tid = threadIdx.x;
    const int warp_in_wg = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    if (tid < BM) {
        sTok[tid] = (tid < m_count) ? (sorted_tok_slot[m_start + tid] >> 3) : -1;
    }
    __syncthreads();

    const __nv_bfloat16* g_base = gate_up_proj + (static_cast<int64_t>(expert) * 1408LL + n_base) * 2816LL;
    const __nv_bfloat16* u_base = g_base + 704LL * 2816LL;

    auto issue_stage = [&](int stage, int kt) {
        const int k_off = kt * BK;
        __nv_bfloat16* dstA_stage = sA + stage * BM * BK;
        __nv_bfloat16* dstBg_stage = sBg + stage * BN * BK;
        __nv_bfloat16* dstBu_stage = sBu + stage * BN * BK;
#pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int tok = sTok[r];
            cp_async_cg_16_pred(
                dstA_stage + r * BK + (sw << 3),
                x_moe + static_cast<int64_t>(tok >= 0 ? tok : 0) * 2816LL + k_off + (c << 3),
                tok >= 0);
            int off = r * BK + (sw << 3);
            cp_async_cg_16_raw(dstBg_stage + off, g_base + static_cast<int64_t>(r) * 2816LL + k_off + (c << 3));
            cp_async_cg_16_raw(dstBu_stage + off, u_base + static_cast<int64_t>(r) * 2816LL + k_off + (c << 3));
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);

    float cg[32];
    float cu[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        cg[i] = 0.0f;
        cu[i] = 0.0f;
    }

    constexpr int NUM_K = 2816 / BK;
    int cur = 0;
    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (kt + 2 < NUM_K) {
            int nxt = cur + 2;
            if (nxt >= 3) nxt -= 3;
            issue_stage(nxt, kt + 2);
        }

        const __nv_bfloat16* pA = sA + cur * BM * BK;
        const __nv_bfloat16* pBg = sBg + cur * BN * BK;
        const __nv_bfloat16* pBu = sBu + cur * BN * BK;
        uint64_t da = make_desc_128b(pA);
        uint64_t dbg = make_desc_128b(pBg);
        uint64_t dbu = make_desc_128b(pBu);

        wgmma_fence();
        wgmma_m64n64k16_ss_acc(cg, da, dbg);
        wgmma_m64n64k16_ss_acc(cu, da, dbu);
        wgmma_m64n64k16_ss_acc(cg, da + 2, dbg + 2);
        wgmma_m64n64k16_ss_acc(cu, da + 2, dbu + 2);
        wgmma_m64n64k16_ss_acc(cg, da + 4, dbg + 4);
        wgmma_m64n64k16_ss_acc(cu, da + 4, dbu + 4);
        wgmma_m64n64k16_ss_acc(cg, da + 6, dbg + 6);
        wgmma_m64n64k16_ss_acc(cu, da + 6, dbu + 6);
        wgmma_commit();
        wgmma_wait<0>();
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int r0 = warp_in_wg * 16 + group_id;
    const int r1 = r0 + 8;
    if (r0 < m_count) {
        __nv_bfloat16* dst0 = h_sorted + static_cast<int64_t>(m_start + r0) * 704LL + n_base;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col = nt * 8 + tid_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + col) = __floats2bfloat162_rn(
                gelu_tanh(cg[nt * 4 + 0], cu[nt * 4 + 0]),
                gelu_tanh(cg[nt * 4 + 1], cu[nt * 4 + 1]));
        }
    }
    if (r1 < m_count) {
        __nv_bfloat16* dst1 = h_sorted + static_cast<int64_t>(m_start + r1) * 704LL + n_base;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col = nt * 8 + tid_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + col) = __floats2bfloat162_rn(
                gelu_tanh(cg[nt * 4 + 2], cu[nt * 4 + 2]),
                gelu_tanh(cg[nt * 4 + 3], cu[nt * 4 + 3]));
        }
    }
}

__global__ void gemma4_moe_wgmma_down_bm64(
    const __nv_bfloat16* __restrict__ h_sorted,
    const __nv_bfloat16* __restrict__ down_proj,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ y_tok_slot
) {
    using namespace gemma4_prefill_opt;
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 3;

    const int tile_id = blockIdx.x;
    if (tile_id >= *total_tiles) return;
    const int n_tile = blockIdx.y;

    const int expert = tile_expert[tile_id];
    const int m_start = tile_m_start[tile_id];
    const int m_count = tile_m_count[tile_id];
    const int n_base = n_tile * BN;

    extern __shared__ char smem_raw[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB = sA + STAGES * BM * BK;
    int32_t* sTs = reinterpret_cast<int32_t*>(sB + STAGES * BN * BK);

    const int tid = threadIdx.x;
    const int warp_in_wg = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    if (tid < BM) {
        sTs[tid] = (tid < m_count) ? sorted_tok_slot[m_start + tid] : -1;
    }
    __syncthreads();

    const __nv_bfloat16* d_base = down_proj + (static_cast<int64_t>(expert) * 2816LL + n_base) * 704LL;

    auto issue_stage = [&](int stage, int kt) {
        const int k_off = kt * BK;
        __nv_bfloat16* dstA_stage = sA + stage * BM * BK;
        __nv_bfloat16* dstB_stage = sB + stage * BN * BK;
#pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            cp_async_cg_16_pred(
                dstA_stage + r * BK + (sw << 3),
                h_sorted + static_cast<int64_t>(m_start + (r < m_count ? r : 0)) * 704LL + k_off + (c << 3),
                r < m_count);
        }
#pragma unroll
        for (int idx = tid; idx < 1024; idx += 128) {
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            cp_async_cg_16_raw(
                dstB_stage + r * BK + (sw << 3),
                d_base + static_cast<int64_t>(r) * 704LL + k_off + (c << 3));
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);

    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

    constexpr int NUM_K = 704 / BK;
    int cur = 0;
    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (kt + 2 < NUM_K) {
            int nxt = cur + 2;
            if (nxt >= 3) nxt -= 3;
            issue_stage(nxt, kt + 2);
        }

        const __nv_bfloat16* pA = sA + cur * BM * BK;
        const __nv_bfloat16* pB = sB + cur * BN * BK;
        uint64_t da = make_desc_128b(pA);
        uint64_t db = make_desc_128b(pB);

        wgmma_fence();
        wgmma_m64n128k16_ss_acc(acc, da, db);
        wgmma_m64n128k16_ss_acc(acc, da + 2, db + 2);
        wgmma_m64n128k16_ss_acc(acc, da + 4, db + 4);
        wgmma_m64n128k16_ss_acc(acc, da + 6, db + 6);
        wgmma_commit();
        wgmma_wait<0>();
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int r0 = warp_in_wg * 16 + group_id;
    const int r1 = r0 + 8;
    if (r0 < m_count) {
        __nv_bfloat16* dst0 = y_tok_slot + static_cast<int64_t>(sTs[r0]) * 2816LL + n_base;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col = nt * 8 + tid_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + col) =
                __floats2bfloat162_rn(acc[nt * 4 + 0], acc[nt * 4 + 1]);
        }
    }
    if (r1 < m_count) {
        __nv_bfloat16* dst1 = y_tok_slot + static_cast<int64_t>(sTs[r1]) * 2816LL + n_base;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col = nt * 8 + tid_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + col) =
                __floats2bfloat162_rn(acc[nt * 4 + 2], acc[nt * 4 + 3]);
        }
    }
}

__global__ void gemma4_moe_wgmma_gu_m128n128(
    const __nv_bfloat16* __restrict__ x_moe,
    const __nv_bfloat16* __restrict__ gate_up_proj,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ h_sorted,
    int swap_grid
) {
    using namespace gemma4_prefill_opt;
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 4;

    const int tile_id = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_id >= *total_tiles) return;
    const int n_tile = swap_grid ? blockIdx.x : blockIdx.y;

    const int expert = tile_expert[tile_id];
    const int m_start = tile_m_start[tile_id];
    const int m_count = tile_m_count[tile_id];
    const int n_base = n_tile * BN;

    extern __shared__ char smem_raw[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB = sA + STAGES * BM * BK;
    int32_t* sTok = reinterpret_cast<int32_t*>(sB + STAGES * (2 * BN) * BK);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int wg_m = wg_id >> 1;
    const int wg_n = wg_id & 1;
    const int wg_tid = tid & 127;
    const int warp_in_wg = wg_tid >> 5;
    const int lane_id = wg_tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    if (tid < BM) {
        sTok[tid] = (tid < m_count) ? (sorted_tok_slot[m_start + tid] >> 3) : -1;
    }
    __syncthreads();

    const __nv_bfloat16* exp_g = gate_up_proj + static_cast<int64_t>(expert) * 1408LL * 2816LL;
    const __nv_bfloat16* exp_u = exp_g + 704LL * 2816LL;

    const __nv_bfloat16* a_base_ptr[2];
    int a_smem_off[2];
    bool a_valid[2];
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int idx = tid + rep * 512;
        int r = idx >> 3;
        int c = idx & 7;
        int sw = c ^ (r & 7);
        int tok = sTok[r];
        a_smem_off[rep] = r * BK + (sw << 3);
        a_valid[rep] = (tok >= 0);
        a_base_ptr[rep] = x_moe + static_cast<int64_t>(tok >= 0 ? tok : 0) * 2816LL + (c << 3);
    }

    const __nv_bfloat16* b_base_ptr[4];
    int b_smem_off[4];
    bool b_valid[4];
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        int idx = tid + rep * 512;
        int r = idx >> 3;
        int c = idx & 7;
        int sw = c ^ (r & 7);
        int half_n = r >> 7;
        int is_up = (r >> 6) & 1;
        int local_r = r & 63;
        int col_idx = n_base + half_n * 64 + local_r;
        bool valid = (col_idx < 704);
        const __nv_bfloat16* src_base = is_up ? exp_u : exp_g;
        b_smem_off[rep] = r * BK + (sw << 3);
        b_valid[rep] = valid;
        b_base_ptr[rep] = src_base + static_cast<int64_t>(valid ? col_idx : 0) * 2816LL + (c << 3);
    }

    auto issue_stage = [&](int stage, int kt) {
        const int k_off = kt * BK;
        __nv_bfloat16* dstA = sA + stage * (BM * BK);
        __nv_bfloat16* dstB = sB + stage * (2 * BN * BK);
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            cp_async_cg_16_pred(dstA + a_smem_off[rep], a_base_ptr[rep] + k_off, a_valid[rep]);
        }
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            cp_async_cg_16_pred(dstB + b_smem_off[rep], b_base_ptr[rep] + k_off, b_valid[rep]);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);

    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

    const bool wg_active = (wg_m * 64 < m_count) && (n_base + wg_n * 64 < 704);
    constexpr int NUM_K = 2816 / BK;

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (kt + 2 < NUM_K) {
            issue_stage((kt + 2) & 3, kt + 2);
        }

        if (wg_active) {
            int cur = kt & 3;
            const __nv_bfloat16* pA = sA + cur * (BM * BK) + wg_m * (64 * BK);
            const __nv_bfloat16* pB = sB + cur * (2 * BN * BK) + wg_n * (128 * BK);
            uint64_t da = make_desc_128b(pA);
            uint64_t db = make_desc_128b(pB);

            wgmma_fence();
            wgmma_m64n128k16_ss_acc(acc, da, db);
            wgmma_m64n128k16_ss_acc(acc, da + 2, db + 2);
            wgmma_m64n128k16_ss_acc(acc, da + 4, db + 4);
            wgmma_m64n128k16_ss_acc(acc, da + 6, db + 6);
            wgmma_commit();
            wgmma_wait<1>();
        }
    }
    if (wg_active) {
        wgmma_wait<0>();
    }

    __syncthreads();
    __nv_bfloat16* sOut = sA;
    if (wg_active) {
        const int r0 = wg_m * 64 + warp_in_wg * 16 + group_id;
        const int r1 = r0 + 8;
        const int c_off = wg_n * 64;
        if (r0 < m_count) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c = c_off + nt * 8 + tid_in_group * 2;
                *reinterpret_cast<__nv_bfloat162*>(sOut + r0 * 128 + c) = __floats2bfloat162_rn(
                    gelu_tanh(acc[nt * 4 + 0], acc[32 + nt * 4 + 0]),
                    gelu_tanh(acc[nt * 4 + 1], acc[32 + nt * 4 + 1]));
            }
        }
        if (r1 < m_count) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c = c_off + nt * 8 + tid_in_group * 2;
                *reinterpret_cast<__nv_bfloat162*>(sOut + r1 * 128 + c) = __floats2bfloat162_rn(
                    gelu_tanh(acc[nt * 4 + 2], acc[32 + nt * 4 + 2]),
                    gelu_tanh(acc[nt * 4 + 3], acc[32 + nt * 4 + 3]));
            }
        }
    }
    __syncthreads();

    const int valid_u4 = (n_base + 128 <= 704) ? 16 : 8;
    const int total_u4 = m_count * valid_u4;
    for (int idx = tid; idx < total_u4; idx += 512) {
        int r = idx / valid_u4;
        int c = idx % valid_u4;
        reinterpret_cast<uint4*>(h_sorted + static_cast<int64_t>(m_start + r) * 704LL + n_base)[c] =
            reinterpret_cast<const uint4*>(sOut + r * 128)[c];
    }
}

__global__ void gemma4_moe_wgmma_dn_m128n256(
    const __nv_bfloat16* __restrict__ h_sorted,
    const __nv_bfloat16* __restrict__ down_proj,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ y_tok_slot,
    int swap_grid
) {
    using namespace gemma4_prefill_opt;
    constexpr int BM = 128;
    constexpr int BN = 256;
    constexpr int BK = 64;
    constexpr int STAGES = 4;

    const int tile_id = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_id >= *total_tiles) return;
    const int n_tile = swap_grid ? blockIdx.x : blockIdx.y;

    const int expert = tile_expert[tile_id];
    const int m_start = tile_m_start[tile_id];
    const int m_count = tile_m_count[tile_id];
    const int n_base = n_tile * BN;

    extern __shared__ char smem_raw[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB = sA + STAGES * BM * BK;
    int32_t* sTs = reinterpret_cast<int32_t*>(sB + STAGES * BN * BK);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int wg_m = wg_id >> 1;
    const int wg_n = wg_id & 1;
    const int wg_tid = tid & 127;
    const int warp_in_wg = wg_tid >> 5;
    const int lane_id = wg_tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    if (tid < BM) {
        sTs[tid] = (tid < m_count) ? sorted_tok_slot[m_start + tid] : -1;
    }
    __syncthreads();

    const __nv_bfloat16* d_base = down_proj + (static_cast<int64_t>(expert) * 2816LL + n_base) * 704LL;

    const __nv_bfloat16* a_base_ptr[2];
    int a_smem_off[2];
    bool a_valid[2];
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int idx = tid + rep * 512;
        int r = idx >> 3;
        int c = idx & 7;
        int sw = c ^ (r & 7);
        a_smem_off[rep] = r * BK + (sw << 3);
        a_valid[rep] = (r < m_count);
        a_base_ptr[rep] = h_sorted + static_cast<int64_t>(m_start + (r < m_count ? r : 0)) * 704LL + (c << 3);
    }

    const __nv_bfloat16* b_base_ptr[4];
    int b_smem_off[4];
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        int idx = tid + rep * 512;
        int r = idx >> 3;
        int c = idx & 7;
        int sw = c ^ (r & 7);
        b_smem_off[rep] = r * BK + (sw << 3);
        b_base_ptr[rep] = d_base + static_cast<int64_t>(r) * 704LL + (c << 3);
    }

    auto issue_stage = [&](int stage, int kt) {
        const int k_off = kt * BK;
        __nv_bfloat16* dstA = sA + stage * (BM * BK);
        __nv_bfloat16* dstB = sB + stage * (BN * BK);
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            cp_async_cg_16_pred(dstA + a_smem_off[rep], a_base_ptr[rep] + k_off, a_valid[rep]);
        }
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            cp_async_cg_16_raw(dstB + b_smem_off[rep], b_base_ptr[rep] + k_off);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);

    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

    const bool wg_active = (wg_m * 64 < m_count);
    constexpr int NUM_K = 704 / BK;

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (kt + 2 < NUM_K) {
            issue_stage((kt + 2) & 3, kt + 2);
        }

        if (wg_active) {
            int cur = kt & 3;
            const __nv_bfloat16* pA = sA + cur * (BM * BK) + wg_m * (64 * BK);
            const __nv_bfloat16* pB = sB + cur * (BN * BK) + wg_n * (128 * BK);
            uint64_t da = make_desc_128b(pA);
            uint64_t db = make_desc_128b(pB);

            wgmma_fence();
            wgmma_m64n128k16_ss_acc(acc, da, db);
            wgmma_m64n128k16_ss_acc(acc, da + 2, db + 2);
            wgmma_m64n128k16_ss_acc(acc, da + 4, db + 4);
            wgmma_m64n128k16_ss_acc(acc, da + 6, db + 6);
            wgmma_commit();
            wgmma_wait<1>();
        }
    }
    if (wg_active) {
        wgmma_wait<0>();
    }

    __syncthreads();
    __nv_bfloat16* sOut = sA;
    if (wg_active) {
        const int r0 = wg_m * 64 + warp_in_wg * 16 + group_id;
        const int r1 = r0 + 8;
        const int c_off = wg_n * 128;
        if (r0 < m_count) {
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int c = c_off + nt * 8 + tid_in_group * 2;
                *reinterpret_cast<__nv_bfloat162*>(sOut + r0 * 256 + c) =
                    __floats2bfloat162_rn(acc[nt * 4 + 0], acc[nt * 4 + 1]);
            }
        }
        if (r1 < m_count) {
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int c = c_off + nt * 8 + tid_in_group * 2;
                *reinterpret_cast<__nv_bfloat162*>(sOut + r1 * 256 + c) =
                    __floats2bfloat162_rn(acc[nt * 4 + 2], acc[nt * 4 + 3]);
            }
        }
    }
    __syncthreads();

    const int total_u4 = m_count * 32;
    for (int idx = tid; idx < total_u4; idx += 512) {
        int r = idx >> 5;
        int c = idx & 31;
        reinterpret_cast<uint4*>(y_tok_slot + static_cast<int64_t>(sTs[r]) * 2816LL + n_base)[c] =
            reinterpret_cast<const uint4*>(sOut + r * 256)[c];
    }
}

__global__ void gemma4_prefill_boundary_b_fused(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ mlp_out,
    const __nv_bfloat16* __restrict__ y_tok_slot,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ w_post_ffn_1,
    const __nv_bfloat16* __restrict__ w_post_ffn_2,
    const __nv_bfloat16* __restrict__ w_post_ffn,
    const __nv_bfloat16* __restrict__ layer_scalar,
    const __nv_bfloat16* __restrict__ w_next_input_ln,
    __nv_bfloat16* __restrict__ out_next_normed,
    __nv_bfloat16* __restrict__ moe_out_dump,
    int M,
    int last_only,
    float eps
) {
    using namespace gemma4_norm_internal;
    __shared__ float sm0[16];
    __shared__ float sm1[16];
    const int row = blockIdx.x;
    const int idx = threadIdx.x;
    const int warp_id = idx >> 5;
    const int lane = idx & 31;
    const size_t row_off = static_cast<size_t>(row) * HIDDEN_SIZE;

    float m1[8];
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(mlp_out + row_off)[idx], m1);
    float sq1 = sum8_sq(m1);

    float m2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint4* y_base = reinterpret_cast<const uint4*>(y_tok_slot + static_cast<size_t>(row) * 8 * HIDDEN_SIZE);
    const float* w_row = topk_weights + static_cast<size_t>(row) * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float wk = w_row[k];
        uint4 v = y_base[k * 352 + idx];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        m2[0] = fmaf(f0.x, wk, m2[0]); m2[1] = fmaf(f0.y, wk, m2[1]);
        m2[2] = fmaf(f1.x, wk, m2[2]); m2[3] = fmaf(f1.y, wk, m2[3]);
        m2[4] = fmaf(f2.x, wk, m2[4]); m2[5] = fmaf(f2.y, wk, m2[5]);
        m2[6] = fmaf(f3.x, wk, m2[6]); m2[7] = fmaf(f3.y, wk, m2[7]);
    }
    uint4 m2_bf = pack_f32_to_u4(m2);
    if (moe_out_dump != nullptr) reinterpret_cast<uint4*>(moe_out_dump + row_off)[idx] = m2_bf;
    unpack_u4_to_f32(m2_bf, m2);
    float sq2 = sum8_sq(m2);

    sq1 = gemma4_prefill_opt::warp_sum_f32(sq1);
    sq2 = gemma4_prefill_opt::warp_sum_f32(sq2);
    if (lane == 0) {
        sm0[warp_id] = sq1;
        sm1[warp_id] = sq2;
    }
    __syncthreads();
    if (warp_id == 0) {
        float v0 = (lane < 11) ? sm0[lane] : 0.0f;
        float v1 = (lane < 11) ? sm1[lane] : 0.0f;
        v0 = gemma4_prefill_opt::warp_sum_f32(v0);
        v1 = gemma4_prefill_opt::warp_sum_f32(v1);
        if (lane == 0) {
            sm0[0] = v0;
            sm1[0] = v1;
        }
    }
    __syncthreads();
    float inv1 = rsqrtf(sm0[0] * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);
    float inv2 = rsqrtf(sm1[0] * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);

    float w1[8], w2[8], h1f[8], h2f[8];
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(w_post_ffn_1)[idx], w1);
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(w_post_ffn_2)[idx], w2);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        h1f[j] = m1[j] * inv1 * w1[j];
        h2f[j] = m2[j] * inv2 * w2[j];
    }
    uint4 h1_u4 = pack_f32_to_u4(h1f);
    uint4 h2_u4 = pack_f32_to_u4(h2f);

    __nv_bfloat162 c0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.x), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.x));
    __nv_bfloat162 c1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.y), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.y));
    __nv_bfloat162 c2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.z), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.z));
    __nv_bfloat162 c3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.w), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.w));
    uint4 comb_u4;
    comb_u4.x = *reinterpret_cast<uint32_t*>(&c0);
    comb_u4.y = *reinterpret_cast<uint32_t*>(&c1);
    comb_u4.z = *reinterpret_cast<uint32_t*>(&c2);
    comb_u4.w = *reinterpret_cast<uint32_t*>(&c3);

    float cf[8];
    unpack_u4_to_f32(comb_u4, cf);
    float sqc = block_reduce_sum_f32<11>(sum8_sq(cf), sm0);
    float invc = rsqrtf(sqc * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);
    float wp[8], pf[8];
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(w_post_ffn)[idx], wp);
#pragma unroll
    for (int j = 0; j < 8; ++j) pf[j] = cf[j] * invc * wp[j];
    uint4 post_u4 = pack_f32_to_u4(pf);

    uint4* res_u4 = reinterpret_cast<uint4*>(residual + row_off);
    uint4 rv = res_u4[idx];
    __nv_bfloat162 r0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.x));
    __nv_bfloat162 r1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.y));
    __nv_bfloat162 r2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.z));
    __nv_bfloat162 r3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.w));

    if (layer_scalar != nullptr) {
        __nv_bfloat16 sc = *layer_scalar;
        __nv_bfloat162 sc2 = __bfloat162bfloat162(sc);
        r0 = __hmul2(r0, sc2);
        r1 = __hmul2(r1, sc2);
        r2 = __hmul2(r2, sc2);
        r3 = __hmul2(r3, sc2);
    }

    uint4 hout_u4;
    hout_u4.x = *reinterpret_cast<uint32_t*>(&r0);
    hout_u4.y = *reinterpret_cast<uint32_t*>(&r1);
    hout_u4.z = *reinterpret_cast<uint32_t*>(&r2);
    hout_u4.w = *reinterpret_cast<uint32_t*>(&r3);
    res_u4[idx] = hout_u4;

    if (out_next_normed != nullptr && w_next_input_ln != nullptr && (last_only == 0 || row == M - 1)) {
        float nf[8];
        unpack_u4_to_f32(hout_u4, nf);
        float sqn = block_reduce_sum_f32<11>(sum8_sq(nf), sm0);
        float invn = rsqrtf(sqn * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);
        float wn[8], on[8];
        unpack_u4_to_f32(reinterpret_cast<const uint4*>(w_next_input_ln)[idx], wn);
#pragma unroll
        for (int j = 0; j < 8; ++j) on[j] = nf[j] * invn * wn[j];
        reinterpret_cast<uint4*>(out_next_normed + row_off)[idx] = pack_f32_to_u4(on);
    }
}

__global__ void gemma4_sliding_kv_stage_prefix(
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ k_prefill_hnd,
    __nv_bfloat16* __restrict__ v_prefill_hnd,
    int src_start,
    int prev_len,
    int prefill_stride
) {
    const int h = blockIdx.y;
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (t >= prev_len) return;
    const int lane = threadIdx.x & 31;
    const int slot = (src_start + t) & 1023;
    const size_t src_off = (static_cast<size_t>(h) * 1024 + slot) * 32 + lane;
    const size_t dst_off = (static_cast<size_t>(h) * prefill_stride + t) * 32 + lane;
    reinterpret_cast<uint4*>(k_prefill_hnd)[dst_off] = reinterpret_cast<const uint4*>(k_cache)[src_off];
    reinterpret_cast<uint4*>(v_prefill_hnd)[dst_off] = reinterpret_cast<const uint4*>(v_cache)[src_off];
}

__global__ void gemma4_attn_qkvn_rope_append_prefill_sliding_fast(
    const __nv_bfloat16* __restrict__ qkv_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ k_prefill_out,
    __nv_bfloat16* __restrict__ v_prefill_out,
    int M,
    int start_pos,
    int prefill_offset,
    int prefill_stride,
    float eps
) {
    using namespace gemma4_prefill_opt;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int warp_id = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int pos = start_pos + m;
    const int slot = pos & 1023;
    const bool write_cache = (m >= M - 1024);
    const bool write_pf = (k_prefill_out != nullptr);
    const int pf_idx = prefill_offset + m;

    const float4 ifr = reinterpret_cast<const float4*>(inv_freq)[lane];
    float s0, c0, s1, c1, s2, c2, s3, c3;
    __sincosf(static_cast<float>(pos) * ifr.x, &s0, &c0);
    __sincosf(static_cast<float>(pos) * ifr.y, &s1, &c1);
    __sincosf(static_cast<float>(pos) * ifr.z, &s2, &c2);
    __sincosf(static_cast<float>(pos) * ifr.w, &s3, &c3);
    const __nv_bfloat162 bc0 = __floats2bfloat162_rn(c0, c1);
    const __nv_bfloat162 bs0 = __floats2bfloat162_rn(s0, s1);
    const __nv_bfloat162 bc1 = __floats2bfloat162_rn(c2, c3);
    const __nv_bfloat162 bs1 = __floats2bfloat162_rn(s2, s3);

    const uint2 qnw_lo = reinterpret_cast<const uint2*>(q_norm_w)[lane];
    const uint2 qnw_hi = reinterpret_cast<const uint2*>(q_norm_w + 128)[lane];
    const float2 qnw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qnw_lo.x));
    const float2 qnw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qnw_lo.y));
    const float2 qnw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qnw_hi.x));
    const float2 qnw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qnw_hi.y));

    const __nv_bfloat16* tok_qkv = qkv_raw + static_cast<size_t>(m) * 8192;

    auto do_q = [&](int h) {
        const __nv_bfloat16* src = tok_qkv + h * 256;
        uint2 lo = reinterpret_cast<const uint2*>(src)[lane];
        uint2 hi = reinterpret_cast<const uint2*>(src + 128)[lane];
        float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.x));
        float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.y));
        float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.x));
        float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.y));
        float sq = a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y
                 + b0.x * b0.x + b0.y * b0.y + b1.x * b1.x + b1.y * b1.y;
        float inv = rsqrtf(warp_sum_f32(sq) * (1.0f / 256.0f) + eps);
        __nv_bfloat162 n0 = __floats2bfloat162_rn(a0.x * inv * qnw0.x, a0.y * inv * qnw0.y);
        __nv_bfloat162 n1 = __floats2bfloat162_rn(a1.x * inv * qnw1.x, a1.y * inv * qnw1.y);
        __nv_bfloat162 n2 = __floats2bfloat162_rn(b0.x * inv * qnw2.x, b0.y * inv * qnw2.y);
        __nv_bfloat162 n3 = __floats2bfloat162_rn(b1.x * inv * qnw3.x, b1.y * inv * qnw3.y);
        __nv_bfloat162 o0 = __hsub2(__hmul2(n0, bc0), __hmul2(n2, bs0));
        __nv_bfloat162 o1 = __hsub2(__hmul2(n1, bc1), __hmul2(n3, bs1));
        __nv_bfloat162 o2 = __hadd2(__hmul2(n2, bc0), __hmul2(n0, bs0));
        __nv_bfloat162 o3 = __hadd2(__hmul2(n3, bc1), __hmul2(n1, bs1));
        __nv_bfloat16* dst = q_out + (static_cast<size_t>(m) * 16 + h) * 256;
        reinterpret_cast<uint2*>(dst)[lane] = uint2{*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1)};
        reinterpret_cast<uint2*>(dst + 128)[lane] = uint2{*reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
    };

    do_q(warp_id);
    do_q(warp_id + 8);

    {
        const int h = warp_id;
        const __nv_bfloat16* src = tok_qkv + 4096 + h * 256;
        uint2 lo = reinterpret_cast<const uint2*>(src)[lane];
        uint2 hi = reinterpret_cast<const uint2*>(src + 128)[lane];
        float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.x));
        float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.y));
        float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.x));
        float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.y));
        float sq = a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y
                 + b0.x * b0.x + b0.y * b0.y + b1.x * b1.x + b1.y * b1.y;
        float inv = rsqrtf(warp_sum_f32(sq) * (1.0f / 256.0f) + eps);
        const uint2 knw_lo = reinterpret_cast<const uint2*>(k_norm_w)[lane];
        const uint2 knw_hi = reinterpret_cast<const uint2*>(k_norm_w + 128)[lane];
        const float2 kw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&knw_lo.x));
        const float2 kw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&knw_lo.y));
        const float2 kw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&knw_hi.x));
        const float2 kw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&knw_hi.y));
        __nv_bfloat162 n0 = __floats2bfloat162_rn(a0.x * inv * kw0.x, a0.y * inv * kw0.y);
        __nv_bfloat162 n1 = __floats2bfloat162_rn(a1.x * inv * kw1.x, a1.y * inv * kw1.y);
        __nv_bfloat162 n2 = __floats2bfloat162_rn(b0.x * inv * kw2.x, b0.y * inv * kw2.y);
        __nv_bfloat162 n3 = __floats2bfloat162_rn(b1.x * inv * kw3.x, b1.y * inv * kw3.y);
        __nv_bfloat162 o0 = __hsub2(__hmul2(n0, bc0), __hmul2(n2, bs0));
        __nv_bfloat162 o1 = __hsub2(__hmul2(n1, bc1), __hmul2(n3, bs1));
        __nv_bfloat162 o2 = __hadd2(__hmul2(n2, bc0), __hmul2(n0, bs0));
        __nv_bfloat162 o3 = __hadd2(__hmul2(n3, bc1), __hmul2(n1, bs1));
        uint2 u_lo{*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1)};
        uint2 u_hi{*reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
        if (write_cache) {
            __nv_bfloat16* kd = k_cache + (static_cast<size_t>(h) * 1024 + slot) * 256;
            reinterpret_cast<uint2*>(kd)[lane] = u_lo;
            reinterpret_cast<uint2*>(kd + 128)[lane] = u_hi;
        }
        if (write_pf) {
            __nv_bfloat16* kp = k_prefill_out + (static_cast<size_t>(h) * prefill_stride + pf_idx) * 256;
            reinterpret_cast<uint2*>(kp)[lane] = u_lo;
            reinterpret_cast<uint2*>(kp + 128)[lane] = u_hi;
        }
    }

    {
        const int h = warp_id;
        const __nv_bfloat16* src = tok_qkv + 6144 + h * 256;
        uint2 lo = reinterpret_cast<const uint2*>(src)[lane];
        uint2 hi = reinterpret_cast<const uint2*>(src + 128)[lane];
        float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.x));
        float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.y));
        float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.x));
        float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.y));
        float sq = a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y
                 + b0.x * b0.x + b0.y * b0.y + b1.x * b1.x + b1.y * b1.y;
        float inv = rsqrtf(warp_sum_f32(sq) * (1.0f / 256.0f) + eps);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x * inv, a0.y * inv);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x * inv, a1.y * inv);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(b0.x * inv, b0.y * inv);
        __nv_bfloat162 o3 = __floats2bfloat162_rn(b1.x * inv, b1.y * inv);
        uint2 u_lo{*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1)};
        uint2 u_hi{*reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
        if (write_cache) {
            __nv_bfloat16* vd = v_cache + (static_cast<size_t>(h) * 1024 + slot) * 256;
            reinterpret_cast<uint2*>(vd)[lane] = u_lo;
            reinterpret_cast<uint2*>(vd + 128)[lane] = u_hi;
        }
        if (write_pf) {
            __nv_bfloat16* vp = v_prefill_out + (static_cast<size_t>(h) * prefill_stride + pf_idx) * 256;
            reinterpret_cast<uint2*>(vp)[lane] = u_lo;
            reinterpret_cast<uint2*>(vp + 128)[lane] = u_hi;
        }
    }
}

__global__ void gemma4_attn_qkvn_rope_append_prefill_global_fast(
    const __nv_bfloat16* __restrict__ qk_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int M,
    int start_pos,
    int max_seq,
    float eps
) {
    using namespace gemma4_prefill_opt;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int half_grp = blockIdx.y;
    const int local_w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = start_pos + m;
    const int q_h = half_grp * 8 + local_w;

    __nv_bfloat162 bc[4], bs[4];
    const bool do_rot = (lane < 8);
    if (do_rot) {
        const float4 f0 = reinterpret_cast<const float4*>(inv_freq)[lane * 2];
        const float4 f1 = reinterpret_cast<const float4*>(inv_freq)[lane * 2 + 1];
        float s[8], c[8];
        __sincosf(static_cast<float>(pos) * f0.x, &s[0], &c[0]);
        __sincosf(static_cast<float>(pos) * f0.y, &s[1], &c[1]);
        __sincosf(static_cast<float>(pos) * f0.z, &s[2], &c[2]);
        __sincosf(static_cast<float>(pos) * f0.w, &s[3], &c[3]);
        __sincosf(static_cast<float>(pos) * f1.x, &s[4], &c[4]);
        __sincosf(static_cast<float>(pos) * f1.y, &s[5], &c[5]);
        __sincosf(static_cast<float>(pos) * f1.z, &s[6], &c[6]);
        __sincosf(static_cast<float>(pos) * f1.w, &s[7], &c[7]);
        bc[0] = __floats2bfloat162_rn(c[0], c[1]); bs[0] = __floats2bfloat162_rn(s[0], s[1]);
        bc[1] = __floats2bfloat162_rn(c[2], c[3]); bs[1] = __floats2bfloat162_rn(s[2], s[3]);
        bc[2] = __floats2bfloat162_rn(c[4], c[5]); bs[2] = __floats2bfloat162_rn(s[4], s[5]);
        bc[3] = __floats2bfloat162_rn(c[6], c[7]); bs[3] = __floats2bfloat162_rn(s[6], s[7]);
    }

    const __nv_bfloat16* tok_qk = qk_raw + static_cast<size_t>(m) * 9216;
    {
        const __nv_bfloat16* src = tok_qk + q_h * 512;
        uint4 lo = reinterpret_cast<const uint4*>(src)[lane];
        uint4 hi = reinterpret_cast<const uint4*>(src + 256)[lane];
        const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lo);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hi);
        float a[8], b[8];
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(lp[j]);
            float2 fb = __bfloat1622float2(hp[j]);
            a[2 * j] = fa.x; a[2 * j + 1] = fa.y;
            b[2 * j] = fb.x; b[2 * j + 1] = fb.y;
            sq += fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y;
        }
        float inv = rsqrtf(warp_sum_f32(sq) * (1.0f / 512.0f) + eps);
        uint4 w_lo = reinterpret_cast<const uint4*>(q_norm_w)[lane];
        uint4 w_hi = reinterpret_cast<const uint4*>(q_norm_w + 256)[lane];
        const __nv_bfloat162* wlp = reinterpret_cast<const __nv_bfloat162*>(&w_lo);
        const __nv_bfloat162* whp = reinterpret_cast<const __nv_bfloat162*>(&w_hi);
        uint4 o_lo, o_hi;
        __nv_bfloat162* olp = reinterpret_cast<__nv_bfloat162*>(&o_lo);
        __nv_bfloat162* ohp = reinterpret_cast<__nv_bfloat162*>(&o_hi);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 w0 = __bfloat1622float2(wlp[j]);
            float2 w1 = __bfloat1622float2(whp[j]);
            __nv_bfloat162 n0 = __floats2bfloat162_rn(a[2 * j] * inv * w0.x, a[2 * j + 1] * inv * w0.y);
            __nv_bfloat162 n1 = __floats2bfloat162_rn(b[2 * j] * inv * w1.x, b[2 * j + 1] * inv * w1.y);
            if (do_rot) {
                olp[j] = __hsub2(__hmul2(n0, bc[j]), __hmul2(n1, bs[j]));
                ohp[j] = __hadd2(__hmul2(n1, bc[j]), __hmul2(n0, bs[j]));
            } else {
                olp[j] = n0;
                ohp[j] = n1;
            }
        }
        __nv_bfloat16* dst = q_out + (static_cast<size_t>(m) * 16 + q_h) * 512;
        reinterpret_cast<uint4*>(dst)[lane] = o_lo;
        reinterpret_cast<uint4*>(dst + 256)[lane] = o_hi;
    }

    if (local_w == 0) {
        const int kv_h = half_grp;
        const __nv_bfloat16* src = tok_qk + 8192 + kv_h * 512;
        uint4 lo = reinterpret_cast<const uint4*>(src)[lane];
        uint4 hi = reinterpret_cast<const uint4*>(src + 256)[lane];
        const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lo);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hi);
        float a[8], b[8];
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(lp[j]);
            float2 fb = __bfloat1622float2(hp[j]);
            a[2 * j] = fa.x; a[2 * j + 1] = fa.y;
            b[2 * j] = fb.x; b[2 * j + 1] = fb.y;
            sq += fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y;
        }
        float inv = rsqrtf(warp_sum_f32(sq) * (1.0f / 512.0f) + eps);
        uint4 v_lo, v_hi;
        __nv_bfloat162* vlp = reinterpret_cast<__nv_bfloat162*>(&v_lo);
        __nv_bfloat162* vhp = reinterpret_cast<__nv_bfloat162*>(&v_hi);
        uint4 w_lo = reinterpret_cast<const uint4*>(k_norm_w)[lane];
        uint4 w_hi = reinterpret_cast<const uint4*>(k_norm_w + 256)[lane];
        const __nv_bfloat162* wlp = reinterpret_cast<const __nv_bfloat162*>(&w_lo);
        const __nv_bfloat162* whp = reinterpret_cast<const __nv_bfloat162*>(&w_hi);
        uint4 k_lo, k_hi;
        __nv_bfloat162* klp = reinterpret_cast<__nv_bfloat162*>(&k_lo);
        __nv_bfloat162* khp = reinterpret_cast<__nv_bfloat162*>(&k_hi);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0x = a[2 * j] * inv, v0y = a[2 * j + 1] * inv;
            float v1x = b[2 * j] * inv, v1y = b[2 * j + 1] * inv;
            vlp[j] = __floats2bfloat162_rn(v0x, v0y);
            vhp[j] = __floats2bfloat162_rn(v1x, v1y);
            float2 w0 = __bfloat1622float2(wlp[j]);
            float2 w1 = __bfloat1622float2(whp[j]);
            __nv_bfloat162 n0 = __floats2bfloat162_rn(v0x * w0.x, v0y * w0.y);
            __nv_bfloat162 n1 = __floats2bfloat162_rn(v1x * w1.x, v1y * w1.y);
            if (do_rot) {
                klp[j] = __hsub2(__hmul2(n0, bc[j]), __hmul2(n1, bs[j]));
                khp[j] = __hadd2(__hmul2(n1, bc[j]), __hmul2(n0, bs[j]));
            } else {
                klp[j] = n0;
                khp[j] = n1;
            }
        }
        const size_t kv_off = (static_cast<size_t>(kv_h) * max_seq + pos) * 512;
        reinterpret_cast<uint4*>(v_cache + kv_off)[lane] = v_lo;
        reinterpret_cast<uint4*>(v_cache + kv_off + 256)[lane] = v_hi;
        reinterpret_cast<uint4*>(k_cache + kv_off)[lane] = k_lo;
        reinterpret_cast<uint4*>(k_cache + kv_off + 256)[lane] = k_hi;
    }
}

}

namespace gemma4_batch_internal {

constexpr int HIDDEN_SIZE = 2816;
constexpr int HIDDEN_VEC4 = HIDDEN_SIZE / 8;
constexpr int DENSE_INTER_SIZE = 2112;
constexpr int DENSE_INTER_VEC4 = DENSE_INTER_SIZE / 8;
constexpr int MOE_INTER_SIZE = 704;
constexpr int MOE_GATE_UP_SIZE = 1408;
constexpr int MOE_INTER_VEC4 = MOE_INTER_SIZE / 8;
constexpr int NUM_EXPERTS = 128;
constexpr int TOP_K = 8;
constexpr float EMBED_SCALE_BF16 = 53.0f;
constexpr float ROUTER_INV_SQRT_H = 0.018844459036110226f;
constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ int min_i32(int a, int b) {
    return a < b ? a : b;
}

__device__ __forceinline__ float fast_tanh_sm90(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gelu_pytorch_tanh(float x) {
    float x3 = x * x * x;
    float inner = 0.7978845608028654f * fmaf(0.044715f, x3, x);
    return 0.5f * x * (1.0f + fast_tanh_sm90(inner));
}

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger() {
    asm volatile("griddepcontrol.launch_dependents;\n" :::);
}

__device__ __forceinline__ int32_t atomic_add_acq_rel_gpu(int32_t* ptr, int32_t val) {
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                 : "=r"(old)
                 : "l"(ptr), "r"(val)
                 : "memory");
    return old;
}

__device__ __forceinline__ void store_relaxed_gpu_i32(int32_t* ptr, int32_t val) {
    asm volatile("st.relaxed.gpu.b32 [%0], %1;\n"
                 :: "l"(ptr), "r"(val)
                 : "memory");
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void cp_async_cg_16_evict(void* smem_dst, const void* gmem_src, uint64_t policy) {
    uint32_t dst = smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_src), "l"(policy));
}

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t dst = smem_u32addr(smem_dst);
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    __builtin_memcpy(&out, &v, sizeof(out));
    return out;
}

__device__ __forceinline__ int swizzle_chunk(int row, int col_chunk) {
    return (col_chunk & ~7) | ((col_chunk ^ row) & 7);
}

__device__ __forceinline__ float warp_reduce_sum_xor(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_down(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void unpack_u4_to_f32(uint4 v, float out[8]) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_f32_to_u4(const float in[8]) {
    uint4 v;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
    v.x = *reinterpret_cast<uint32_t*>(&b0);
    v.y = *reinterpret_cast<uint32_t*>(&b1);
    v.z = *reinterpret_cast<uint32_t*>(&b2);
    v.w = *reinterpret_cast<uint32_t*>(&b3);
    return v;
}

__device__ __forceinline__ float dot_f8_u4(const float w[8], uint4 x, float acc) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
    acc = fmaf(w[0], f0.x, acc);
    acc = fmaf(w[1], f0.y, acc);
    acc = fmaf(w[2], f1.x, acc);
    acc = fmaf(w[3], f1.y, acc);
    acc = fmaf(w[4], f2.x, acc);
    acc = fmaf(w[5], f2.y, acc);
    acc = fmaf(w[6], f3.x, acc);
    acc = fmaf(w[7], f3.y, acc);
    return acc;
}

__device__ __forceinline__ float sum8_sq(const float v[8]) {
    float s = fmaf(v[0], v[0], v[1] * v[1]);
    s = fmaf(v[2], v[2], s);
    s = fmaf(v[3], v[3], s);
    s = fmaf(v[4], v[4], s);
    s = fmaf(v[5], v[5], s);
    s = fmaf(v[6], v[6], s);
    s = fmaf(v[7], v[7], s);
    return s;
}

template <int NWARPS>
__device__ __forceinline__ float block_reduce_sum_f32(float val, float* sm_buf) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) sm_buf[warp] = val;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < NWARPS) ? sm_buf[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) sm_buf[0] = total;
    }
    __syncthreads();
    return sm_buf[0];
}

template <int HEAD_DIM, int NUM_Q_HEADS, int NUM_KV_HEADS, int ROTARY_PAIRS, bool K_EQ_V, bool IS_RING>
__device__ __forceinline__ void batch_qkvn_rope_append_impl(
    const __nv_bfloat16* __restrict__ q_raw,
    int32_t q_stride,
    const __nv_bfloat16* __restrict__ k_raw,
    int32_t k_stride,
    const __nv_bfloat16* __restrict__ v_raw,
    int32_t v_stride,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t cache_cap,
    float eps
) {
    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int NUM_WARPS = HALF_DIM / 32;

    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;

    pdl_wait();
    pdl_trigger();

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int head_block = static_cast<int>(blockIdx.x);

    const int pos = *d_pos;
    const int slot = IS_RING ? (pos % cache_cap) : pos;

    __shared__ float warp_sums[NUM_WARPS];

    if (head_block < NUM_Q_HEADS) {
        const int h = head_block;
        const size_t src_off = static_cast<size_t>(b) * q_stride + static_cast<size_t>(h) * HEAD_DIM;
        const size_t dst_off = (static_cast<size_t>(b) * NUM_Q_HEADS + h) * HEAD_DIM;
        const __nv_bfloat16* src = q_raw + src_off;
        __nv_bfloat16* dst = q_out + dst_off;

        float x0 = __bfloat162float(src[tid]);
        float x1 = __bfloat162float(src[tid + HALF_DIM]);

        float sq = warp_reduce_sum_xor(x0 * x0 + x1 * x1);
        if (lane_id == 0) warp_sums[warp_id] = sq;
        __syncthreads();

        float total_sq = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        total_sq = warp_reduce_sum_xor(total_sq);
        float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(HEAD_DIM)) + eps);

        float n0 = x0 * inv_rms * __bfloat162float(q_norm_w[tid]);
        float n1 = x1 * inv_rms * __bfloat162float(q_norm_w[tid + HALF_DIM]);

        float o0 = n0;
        float o1 = n1;
        if (ROTARY_PAIRS == HALF_DIM || tid < ROTARY_PAIRS) {
            float angle = static_cast<float>(pos) * inv_freq[tid];
            float s, c;
            __sincosf(angle, &s, &c);
            o0 = n0 * c - n1 * s;
            o1 = n1 * c + n0 * s;
        }

        dst[tid] = __float2bfloat16(o0);
        dst[tid + HALF_DIM] = __float2bfloat16(o1);
        return;
    }

    const int kv_block = head_block - NUM_Q_HEADS;
    const size_t batch_kv_base = static_cast<size_t>(b) * NUM_KV_HEADS * cache_cap * HEAD_DIM;

    if (K_EQ_V || kv_block < NUM_KV_HEADS) {
        const int h = kv_block;
        const size_t src_off = static_cast<size_t>(b) * k_stride + static_cast<size_t>(h) * HEAD_DIM;
        const __nv_bfloat16* src = k_raw + src_off;

        float x0 = __bfloat162float(src[tid]);
        float x1 = __bfloat162float(src[tid + HALF_DIM]);

        float sq = warp_reduce_sum_xor(x0 * x0 + x1 * x1);
        if (lane_id == 0) warp_sums[warp_id] = sq;
        __syncthreads();

        float total_sq = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        total_sq = warp_reduce_sum_xor(total_sq);
        float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(HEAD_DIM)) + eps);

        float v0 = x0 * inv_rms;
        float v1 = x1 * inv_rms;

        if constexpr (K_EQ_V) {
            const size_t v_off = batch_kv_base + (static_cast<size_t>(h) * cache_cap + slot) * HEAD_DIM;
            v_cache[v_off + tid] = __float2bfloat16(v0);
            v_cache[v_off + tid + HALF_DIM] = __float2bfloat16(v1);
        }

        float n0 = v0 * __bfloat162float(k_norm_w[tid]);
        float n1 = v1 * __bfloat162float(k_norm_w[tid + HALF_DIM]);

        float k0 = n0;
        float k1 = n1;
        if (ROTARY_PAIRS == HALF_DIM || tid < ROTARY_PAIRS) {
            float angle = static_cast<float>(pos) * inv_freq[tid];
            float s, c;
            __sincosf(angle, &s, &c);
            k0 = n0 * c - n1 * s;
            k1 = n1 * c + n0 * s;
        }

        const size_t k_off = batch_kv_base + (static_cast<size_t>(h) * cache_cap + slot) * HEAD_DIM;
        k_cache[k_off + tid] = __float2bfloat16(k0);
        k_cache[k_off + tid + HALF_DIM] = __float2bfloat16(k1);
        return;
    }

    if constexpr (!K_EQ_V) {
        const int h = kv_block - NUM_KV_HEADS;
        const size_t src_off = static_cast<size_t>(b) * v_stride + static_cast<size_t>(h) * HEAD_DIM;
        const __nv_bfloat16* src = v_raw + src_off;

        float x0 = __bfloat162float(src[tid]);
        float x1 = __bfloat162float(src[tid + HALF_DIM]);

        float sq = warp_reduce_sum_xor(x0 * x0 + x1 * x1);
        if (lane_id == 0) warp_sums[warp_id] = sq;
        __syncthreads();

        float total_sq = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        total_sq = warp_reduce_sum_xor(total_sq);
        float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(HEAD_DIM)) + eps);

        const size_t v_off = batch_kv_base + (static_cast<size_t>(h) * cache_cap + slot) * HEAD_DIM;
        v_cache[v_off + tid] = __float2bfloat16(x0 * inv_rms);
        v_cache[v_off + tid + HALF_DIM] = __float2bfloat16(x1 * inv_rms);
    }
}

template <int SLIDING_WINDOW, bool IS_RING, int MIN_TOK_PER_SPLIT>
__device__ __forceinline__ void decode_compute_range(
    int seq_len,
    int max_splits,
    int& kv_start,
    int& kv_end,
    int& active_splits
) {
    if constexpr (SLIDING_WINDOW > 0) {
        if constexpr (IS_RING) {
            kv_start = 0;
            kv_end = (seq_len < SLIDING_WINDOW) ? seq_len : SLIDING_WINDOW;
        } else {
            kv_start = (seq_len > SLIDING_WINDOW) ? (seq_len - SLIDING_WINDOW) : 0;
            kv_end = seq_len;
        }
    } else {
        kv_start = 0;
        kv_end = seq_len;
    }
    int eff_len = kv_end - kv_start;
    int s = (eff_len + MIN_TOK_PER_SPLIT - 1) / MIN_TOK_PER_SPLIT;
    if (s < 1) s = 1;
    if (s > max_splits) s = max_splits;
    active_splits = s;
}

template <int GQA_GROUP, int NUM_WARPS, int SLIDING_WINDOW, int CACHE_CAP>
__device__ __forceinline__ void batch_decode_splitkv_d256_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ partial_o,
    float2* __restrict__ partial_ml,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t max_splits,
    float scale
) {
    constexpr int HEAD_DIM = 256;
    constexpr int NUM_Q_HEADS = 16;
    constexpr int NUM_KV_HEADS = 8;
    constexpr int ELEMS_PER_THREAD = 8;
    constexpr int MIN_TOK_PER_SPLIT = 16;

    const int b = static_cast<int>(blockIdx.z);
    if (b >= B) return;

    pdl_wait();

    const int kv_h = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    const int seq_len = (*d_pos) + 1;
    int kv_start, kv_end, active_splits;
    decode_compute_range<SLIDING_WINDOW, true, MIN_TOK_PER_SPLIT>(
        seq_len, max_splits, kv_start, kv_end, active_splits
    );
    if (split_id >= active_splits) return;

    const int eff_len = kv_end - kv_start;
    const int t_begin = kv_start + (eff_len * split_id) / active_splits;
    const int t_end = kv_start + (eff_len * (split_id + 1)) / active_splits;

    const float scale_log2e = scale * kLog2E;
    const int q_head_base = kv_h * GQA_GROUP;

    const __nv_bfloat16* q_b = q + static_cast<size_t>(b) * NUM_Q_HEADS * HEAD_DIM;
    const size_t kv_b_off = static_cast<size_t>(b) * NUM_KV_HEADS * CACHE_CAP * HEAD_DIM;
    const uint4* k_head = reinterpret_cast<const uint4*>(k_cache + kv_b_off + static_cast<size_t>(kv_h) * CACHE_CAP * HEAD_DIM);
    const uint4* v_head = reinterpret_cast<const uint4*>(v_cache + kv_b_off + static_cast<size_t>(kv_h) * CACHE_CAP * HEAD_DIM);

    float q_reg[GQA_GROUP][ELEMS_PER_THREAD];
    float o_acc[GQA_GROUP][ELEMS_PER_THREAD];
    float m_val[GQA_GROUP];
    float l_val[GQA_GROUP];

#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        const uint4 qv = reinterpret_cast<const uint4*>(q_b + static_cast<size_t>(q_head_base + g) * HEAD_DIM)[lane_id];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q2[i]);
            q_reg[g][2 * i] = f.x * scale_log2e;
            q_reg[g][2 * i + 1] = f.y * scale_log2e;
        }
#pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            o_acc[g][i] = 0.0f;
        }
        m_val[g] = -INFINITY;
        l_val[g] = 0.0f;
    }

    int t = t_begin + warp_id;
    constexpr int STEP2 = NUM_WARPS * 2;
    for (; t + NUM_WARPS < t_end; t += STEP2) {
        const uint4 kv0 = k_head[static_cast<size_t>(t) * 32 + lane_id];
        const uint4 kv1 = k_head[static_cast<size_t>(t + NUM_WARPS) * 32 + lane_id];
        const uint4 vv0 = v_head[static_cast<size_t>(t) * 32 + lane_id];
        const uint4 vv1 = v_head[static_cast<size_t>(t + NUM_WARPS) * 32 + lane_id];

        const __nv_bfloat162* k0p = reinterpret_cast<const __nv_bfloat162*>(&kv0);
        const __nv_bfloat162* k1p = reinterpret_cast<const __nv_bfloat162*>(&kv1);
        const __nv_bfloat162* v0p = reinterpret_cast<const __nv_bfloat162*>(&vv0);
        const __nv_bfloat162* v1p = reinterpret_cast<const __nv_bfloat162*>(&vv1);

        float kf0[8], kf1[8], vf0[8], vf1[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fk0 = __bfloat1622float2(k0p[i]);
            kf0[2 * i] = fk0.x;
            kf0[2 * i + 1] = fk0.y;
            float2 fk1 = __bfloat1622float2(k1p[i]);
            kf1[2 * i] = fk1.x;
            kf1[2 * i + 1] = fk1.y;
            float2 fv0 = __bfloat1622float2(v0p[i]);
            vf0[2 * i] = fv0.x;
            vf0[2 * i + 1] = fv0.y;
            float2 fv1 = __bfloat1622float2(v1p[i]);
            vf1[2 * i] = fv1.x;
            vf1[2 * i + 1] = fv1.y;
        }

#pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            float dot0 = 0.0f;
            float dot1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot0 = fmaf(q_reg[g][i], kf0[i], dot0);
                dot1 = fmaf(q_reg[g][i], kf1[i], dot1);
            }
            dot0 = warp_reduce_sum_xor(dot0);
            dot1 = warp_reduce_sum_xor(dot1);

            float m_new = fmaxf(m_val[g], fmaxf(dot0, dot1));
            float alpha = (m_val[g] == -INFINITY) ? 0.0f : fast_exp2f(m_val[g] - m_new);
            float p0 = fast_exp2f(dot0 - m_new);
            float p1 = fast_exp2f(dot1 - m_new);
            l_val[g] = fmaf(l_val[g], alpha, p0 + p1);
            m_val[g] = m_new;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_acc[g][i] = fmaf(p1, vf1[i], fmaf(p0, vf0[i], o_acc[g][i] * alpha));
            }
        }
    }

    if (t < t_end) {
        const uint4 kv = k_head[static_cast<size_t>(t) * 32 + lane_id];
        const uint4 vv = v_head[static_cast<size_t>(t) * 32 + lane_id];
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);

        float kf[8], vf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fk = __bfloat1622float2(k2[i]);
            kf[2 * i] = fk.x;
            kf[2 * i + 1] = fk.y;
            float2 fv = __bfloat1622float2(v2[i]);
            vf[2 * i] = fv.x;
            vf[2 * i + 1] = fv.y;
        }

#pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q_reg[g][i], kf[i], dot);
            }
            dot = warp_reduce_sum_xor(dot);

            float m_new = fmaxf(m_val[g], dot);
            float alpha = (m_val[g] == -INFINITY) ? 0.0f : fast_exp2f(m_val[g] - m_new);
            float p = fast_exp2f(dot - m_new);
            l_val[g] = fmaf(l_val[g], alpha, p);
            m_val[g] = m_new;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_acc[g][i] = fmaf(p, vf[i], o_acc[g][i] * alpha);
            }
        }
    }

    __shared__ float smem_m[GQA_GROUP][NUM_WARPS];
    __shared__ float smem_l[GQA_GROUP][NUM_WARPS];
    __shared__ float smem_o[GQA_GROUP][NUM_WARPS][HEAD_DIM];

#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        if (lane_id == 0) {
            smem_m[g][warp_id] = m_val[g];
            smem_l[g][warp_id] = l_val[g];
        }
#pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            smem_o[g][warp_id][lane_id * ELEMS_PER_THREAD + i] = o_acc[g][i];
        }
    }
    __syncthreads();
    pdl_trigger();

    const size_t ml_b_off = static_cast<size_t>(b) * NUM_Q_HEADS * max_splits;
#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        if (warp_id == g) {
            float m_blk = -INFINITY;
#pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                m_blk = fmaxf(m_blk, smem_m[g][w]);
            }

            float scales[NUM_WARPS];
            float l_blk = 0.0f;
#pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float mw = smem_m[g][w];
                float sw = (mw == -INFINITY) ? 0.0f : fast_exp2f(mw - m_blk);
                scales[w] = sw;
                l_blk += smem_l[g][w] * sw;
            }

            const size_t slot_idx = ml_b_off + static_cast<size_t>(q_head_base + g) * max_splits + split_id;
            float4* dst4 = reinterpret_cast<float4*>(partial_o + slot_idx * HEAD_DIM);
            float out8[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane_id * 8 + i;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    sum = fmaf(smem_o[g][w][d], scales[w], sum);
                }
                out8[i] = sum;
            }
            dst4[lane_id * 2] = make_float4(out8[0], out8[1], out8[2], out8[3]);
            dst4[lane_id * 2 + 1] = make_float4(out8[4], out8[5], out8[6], out8[7]);
            if (lane_id == 0) {
                partial_ml[slot_idx] = make_float2(m_blk, l_blk);
            }
        }
    }
}

template <int TILE_KV, int STAGES>
__device__ __forceinline__ void batch_decode_splitkv_d512_tc_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ partial_o,
    float2* __restrict__ partial_ml,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t max_seq,
    int32_t max_splits,
    float scale,
    char* smem_raw
) {
    constexpr int HEAD_DIM = 512;
    constexpr int NUM_Q_HEADS = 16;
    constexpr int NUM_KV_HEADS = 2;
    constexpr int GQA_GROUP = 8;
    constexpr int WARPS_D = 4;
    constexpr int NUM_THREADS = WARPS_D * 32;
    constexpr int D_PER_WARP = HEAD_DIM / WARPS_D;
    constexpr int CHUNKS_D = HEAD_DIM / 8;
    constexpr int K_STEPS_Q = D_PER_WARP / 16;
    constexpr int N_TILES_S = TILE_KV / 8;
    constexpr int K_STEPS_V = TILE_KV / 16;
    constexpr int N_TILES_O = D_PER_WARP / 8;
    constexpr int MIN_TOK_PER_SPLIT = 16;

    const int b = static_cast<int>(blockIdx.z);
    if (b >= B) return;

    pdl_wait();

    const int kv_h = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_d = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;
    const int d_offset = warp_d * D_PER_WARP;

    const int seq_len = (*d_pos) + 1;
    int kv_start, kv_end, active_splits;
    decode_compute_range<0, false, MIN_TOK_PER_SPLIT>(
        seq_len, max_splits, kv_start, kv_end, active_splits
    );
    if (split_id >= active_splits) return;

    const int eff_len = kv_end - kv_start;
    const int t_begin = kv_start + (eff_len * split_id) / active_splits;
    const int t_end = kv_start + (eff_len * (split_id + 1)) / active_splits;

    const int q_h = kv_h * GQA_GROUP + group_id;
    const __nv_bfloat16* q_b = q + static_cast<size_t>(b) * NUM_Q_HEADS * HEAD_DIM;
    const uint32_t* q_row_u32 = reinterpret_cast<const uint32_t*>(q_b + static_cast<size_t>(q_h) * HEAD_DIM + d_offset);

    uint32_t q_frag[K_STEPS_Q][2];
#pragma unroll
    for (int ks = 0; ks < K_STEPS_Q; ++ks) {
        q_frag[ks][0] = q_row_u32[ks * 8 + tid_in_group];
        q_frag[ks][1] = q_row_u32[ks * 8 + 4 + tid_in_group];
    }

    float o_acc[N_TILES_O][2];
#pragma unroll
    for (int n = 0; n < N_TILES_O; ++n) {
        o_acc[n][0] = 0.0f;
        o_acc[n][1] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    const float scale_log2e = scale * kLog2E;

    constexpr int STAGE_U4 = TILE_KV * CHUNKS_D;
    uint4* k_smem = reinterpret_cast<uint4*>(smem_raw);
    uint4* v_smem = k_smem + STAGES * STAGE_U4;
    float* s_smem = reinterpret_cast<float*>(v_smem + STAGES * STAGE_U4);

    const size_t kv_b_off = static_cast<size_t>(b) * NUM_KV_HEADS * max_seq * HEAD_DIM;
    const uint4* k_head = reinterpret_cast<const uint4*>(k_cache + kv_b_off + static_cast<size_t>(kv_h) * max_seq * HEAD_DIM);
    const uint4* v_head = reinterpret_cast<const uint4*>(v_cache + kv_b_off + static_cast<size_t>(kv_h) * max_seq * HEAD_DIM);

    auto issue_tile = [&](int stage, int tile_t) {
        uint4* k_dst = k_smem + stage * STAGE_U4;
        uint4* v_dst = v_smem + stage * STAGE_U4;
        if (tile_t + TILE_KV <= t_end) {
#pragma unroll
            for (int idx = tid; idx < STAGE_U4; idx += NUM_THREADS) {
                int row = idx / CHUNKS_D;
                int col = idx % CHUNKS_D;
                int g_t = tile_t + row;
                int sw_col = swizzle_chunk(row, col);
                cp_async_cg_16_z(&k_dst[row * CHUNKS_D + sw_col], k_head + static_cast<size_t>(g_t) * CHUNKS_D + col, true);
                cp_async_cg_16_z(&v_dst[row * CHUNKS_D + sw_col], v_head + static_cast<size_t>(g_t) * CHUNKS_D + col, true);
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < STAGE_U4; idx += NUM_THREADS) {
                int row = idx / CHUNKS_D;
                int col = idx % CHUNKS_D;
                int g_t = tile_t + row;
                bool valid = (g_t < t_end);
                int sw_col = swizzle_chunk(row, col);
                const uint4* k_src = valid ? (k_head + static_cast<size_t>(g_t) * CHUNKS_D + col) : k_head;
                const uint4* v_src = valid ? (v_head + static_cast<size_t>(g_t) * CHUNKS_D + col) : v_head;
                cp_async_cg_16_z(&k_dst[row * CHUNKS_D + sw_col], k_src, valid);
                cp_async_cg_16_z(&v_dst[row * CHUNKS_D + sw_col], v_src, valid);
            }
        }
        cp_async_commit();
    };

    const int k_ld_row = ((lane_id >> 4) * 8) + (lane_id & 7);
    const int k_ld_c_off = (lane_id >> 3) & 1;
    const int v_ld_row_off = lane_id & 15;
    const int v_ld_c_off = lane_id >> 4;

    const int num_tiles = (t_end - t_begin + TILE_KV - 1) / TILE_KV;
    if (num_tiles > 0) issue_tile(0, t_begin);
    if (num_tiles > 1) issue_tile(1, t_begin + TILE_KV);

    int cur_stage = 0;
    int next_pref_stage = 2;
    for (int tile = 0; tile < num_tiles; ++tile) {
        if (tile + 1 < num_tiles) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint4* k_cur = k_smem + cur_stage * STAGE_U4;
        const uint4* v_cur = v_smem + cur_stage * STAGE_U4;

        float s_acc[N_TILES_S][2];
#pragma unroll
        for (int nt = 0; nt < N_TILES_S; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < K_STEPS_Q; ++ks) {
            int k_chunk = (d_offset + ks * 16) / 8;
            uint32_t a0 = q_frag[ks][0];
            uint32_t a2 = q_frag[ks][1];
#pragma unroll
            for (int nt = 0; nt < N_TILES_S; nt += 2) {
                int kr = nt * 8 + k_ld_row;
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(
                    b0, b1, b2, b3,
                    &k_cur[kr * CHUNKS_D + swizzle_chunk(kr, k_chunk + k_ld_c_off)]
                );
                float z2 = 0.0f, z3 = 0.0f;
                mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], z2, z3, a0, 0u, a2, 0u, b0, b1);
                z2 = 0.0f; z3 = 0.0f;
                mma_m16n8k16_bf16(s_acc[nt + 1][0], s_acc[nt + 1][1], z2, z3, a0, 0u, a2, 0u, b2, b3);
            }
        }

        constexpr int S_STRIDE = N_TILES_S * 2 * 32;
        float* s_dst = s_smem + warp_d * S_STRIDE;
#pragma unroll
        for (int nt = 0; nt < N_TILES_S; ++nt) {
            s_dst[(nt * 2 + 0) * 32 + lane_id] = s_acc[nt][0];
            s_dst[(nt * 2 + 1) * 32 + lane_id] = s_acc[nt][1];
        }
        __syncthreads();

        if (tile + 2 < num_tiles) {
            issue_tile(next_pref_stage, t_begin + (tile + 2) * TILE_KV);
            next_pref_stage = (next_pref_stage == 2) ? 0 : (next_pref_stage + 1);
        }

        int tile_t = t_begin + tile * TILE_KV;
        int tile_len = min_i32(TILE_KV, t_end - tile_t);

        float mt = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < N_TILES_S; ++nt) {
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int wd = 0; wd < WARPS_D; ++wd) {
                sum0 += s_smem[wd * S_STRIDE + (nt * 2 + 0) * 32 + lane_id];
                sum1 += s_smem[wd * S_STRIDE + (nt * 2 + 1) * 32 + lane_id];
            }
            int k0 = nt * 8 + 2 * tid_in_group;
            s_acc[nt][0] = (k0 < tile_len) ? (sum0 * scale_log2e) : -INFINITY;
            s_acc[nt][1] = (k0 + 1 < tile_len) ? (sum1 * scale_log2e) : -INFINITY;
            mt = fmaxf(mt, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        }

        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));

        float m_new = fmaxf(m_val, mt);
        float alpha = (m_val == -INFINITY || m_new == m_val) ? 1.0f : fast_exp2f(m_val - m_new);
        float m_safe = (m_new == -INFINITY) ? 0.0f : m_new;

#pragma unroll
        for (int n = 0; n < N_TILES_O; ++n) {
            o_acc[n][0] *= alpha;
            o_acc[n][1] *= alpha;
        }

        float lt = 0.0f;
        uint32_t p_reg[K_STEPS_V][2];
#pragma unroll
        for (int ks = 0; ks < K_STEPS_V; ++ks) {
            int nt0 = ks * 2;
            int nt1 = ks * 2 + 1;
            float p00 = fast_exp2f(s_acc[nt0][0] - m_safe);
            float p01 = fast_exp2f(s_acc[nt0][1] - m_safe);
            float p20 = fast_exp2f(s_acc[nt1][0] - m_safe);
            float p21 = fast_exp2f(s_acc[nt1][1] - m_safe);
            lt += (p00 + p01) + (p20 + p21);
            p_reg[ks][0] = pack_bf16x2(p00, p01);
            p_reg[ks][1] = pack_bf16x2(p20, p21);
        }

        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        l_val = fmaf(l_val, alpha, lt);
        m_val = m_new;

#pragma unroll
        for (int ks = 0; ks < K_STEPS_V; ++ks) {
            int vr = ks * 16 + v_ld_row_off;
            uint32_t pa0 = p_reg[ks][0];
            uint32_t pa2 = p_reg[ks][1];
#pragma unroll
            for (int nt = 0; nt < N_TILES_O; nt += 2) {
                int d_chunk = (d_offset + nt * 8) / 8;
                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(
                    vb0, vb1, vb2, vb3,
                    &v_cur[vr * CHUNKS_D + swizzle_chunk(vr, d_chunk + v_ld_c_off)]
                );
                float z2 = 0.0f, z3 = 0.0f;
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], z2, z3, pa0, 0u, pa2, 0u, vb0, vb1);
                z2 = 0.0f; z3 = 0.0f;
                mma_m16n8k16_bf16(o_acc[nt + 1][0], o_acc[nt + 1][1], z2, z3, pa0, 0u, pa2, 0u, vb2, vb3);
            }
        }
        cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    }

    pdl_trigger();
    const size_t slot_idx = (static_cast<size_t>(b) * NUM_Q_HEADS + q_h) * max_splits + split_id;
    float* dst = partial_o + slot_idx * HEAD_DIM;
#pragma unroll
    for (int n = 0; n < N_TILES_O; ++n) {
        int col = d_offset + n * 8 + 2 * tid_in_group;
        *reinterpret_cast<float2*>(dst + col) = make_float2(o_acc[n][0], o_acc[n][1]);
    }
    if (warp_d == 0 && tid_in_group == 0) {
        partial_ml[slot_idx] = make_float2(m_val, l_val);
    }
}

template <int HEAD_DIM, int SLIDING_WINDOW, bool IS_RING, int MIN_TOK_PER_SPLIT>
__device__ __forceinline__ void batch_decode_splitkv_reduce_impl(
    const float* __restrict__ partial_o,
    const float2* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t max_splits
) {
    constexpr int NUM_Q_HEADS = 16;
    const int b = static_cast<int>(blockIdx.z);
    if (b >= B) return;

    pdl_wait();
    pdl_trigger();

    const int q_h = static_cast<int>(blockIdx.x);
    const int d_block = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int d2 = d_block * blockDim.x + tid;

    const int seq_len = (*d_pos) + 1;
    int kv_start, kv_end, active_splits;
    decode_compute_range<SLIDING_WINDOW, IS_RING, MIN_TOK_PER_SPLIT>(
        seq_len, max_splits, kv_start, kv_end, active_splits
    );

    const size_t q_slot_base = (static_cast<size_t>(b) * NUM_Q_HEADS + q_h) * max_splits;
    const float2* ml_base = partial_ml + q_slot_base;
    const float2* o_base = reinterpret_cast<const float2*>(partial_o + q_slot_base * HEAD_DIM);
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(
        out + (static_cast<size_t>(b) * NUM_Q_HEADS + q_h) * HEAD_DIM
    );

    if (active_splits == 1) {
        float2 ml = ml_base[0];
        float inv_l = (ml.y > 0.0f) ? (1.0f / ml.y) : 0.0f;
        float2 v = o_base[d2];
        out2[d2] = __floats2bfloat162_rn(v.x * inv_l, v.y * inv_l);
        return;
    }

    constexpr int D2 = HEAD_DIM / 2;
    __shared__ float s_w[256];
    __shared__ float s_m_tmp[256];
    __shared__ float s_l_tmp[256];

    float local_m = -INFINITY;
    for (int s = tid; s < active_splits; s += blockDim.x) {
        float2 ml = ml_base[s];
        s_m_tmp[s] = ml.x;
        s_l_tmp[s] = ml.y;
        local_m = fmaxf(local_m, ml.x);
    }
    local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, 16));
    local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, 8));
    local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, 4));
    local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, 2));
    local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, 1));

    float local_l = 0.0f;
    for (int s = tid; s < active_splits; s += blockDim.x) {
        float ms = s_m_tmp[s];
        float w = (ms == -INFINITY) ? 0.0f : fast_exp2f(ms - local_m);
        s_w[s] = w;
        local_l += s_l_tmp[s] * w;
    }
    local_l = warp_reduce_sum_xor(local_l);
    __syncwarp();

    const float inv_l = (local_l > 0.0f) ? (1.0f / local_l) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    int s = 0;
    for (; s + 3 < active_splits; s += 4) {
        float w0 = s_w[s];
        float w1 = s_w[s + 1];
        float w2 = s_w[s + 2];
        float w3 = s_w[s + 3];
        float2 v0 = o_base[static_cast<size_t>(s) * D2 + d2];
        float2 v1 = o_base[static_cast<size_t>(s + 1) * D2 + d2];
        float2 v2 = o_base[static_cast<size_t>(s + 2) * D2 + d2];
        float2 v3 = o_base[static_cast<size_t>(s + 3) * D2 + d2];
        acc0 = fmaf(v0.x, w0, fmaf(v1.x, w1, fmaf(v2.x, w2, fmaf(v3.x, w3, acc0))));
        acc1 = fmaf(v0.y, w0, fmaf(v1.y, w1, fmaf(v2.y, w2, fmaf(v3.y, w3, acc1))));
    }
    for (; s < active_splits; ++s) {
        float w = s_w[s];
        float2 v = o_base[static_cast<size_t>(s) * D2 + d2];
        acc0 = fmaf(v.x, w, acc0);
        acc1 = fmaf(v.y, w, acc1);
    }

    out2[d2] = __floats2bfloat162_rn(acc0 * inv_l, acc1 * inv_l);
}

template <int BM_TILE>
__device__ __forceinline__ void batch_moe_router_sort_impl(
    const __nv_bfloat16* __restrict__ x_router,
    const __nv_bfloat16* __restrict__ router_proj,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    float* __restrict__ logits_scratch,
    int32_t* __restrict__ done_counter,
    int32_t* __restrict__ top_k_idx,
    float* __restrict__ top_k_weights,
    int32_t* __restrict__ sorted_tok_slot,
    float* __restrict__ sorted_weight,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_count,
    int32_t* __restrict__ total_tiles,
    int32_t B
) {
    __shared__ float smem_part[32][8];
    __shared__ int is_last;

    const int e = static_cast<int>(blockIdx.x);
    const int b_grp = static_cast<int>(blockIdx.y);
    const int b_splits = static_cast<int>(gridDim.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint4* row = reinterpret_cast<const uint4*>(router_proj) + static_cast<size_t>(e) * HIDDEN_VEC4;
    float w0[8], w1[8];
    unpack_u4_to_f32(ld_cs_u4(row + tid), w0);
    const bool has1 = (tid + 256 < HIDDEN_VEC4);
    if (has1) unpack_u4_to_f32(ld_cs_u4(row + tid + 256), w1);

    pdl_wait();

    const int b_chunk = (B + b_splits - 1) / b_splits;
    const int b_start = b_grp * b_chunk;
    const int b_end = min_i32(B, b_start + b_chunk);

    const uint4* xr_base = reinterpret_cast<const uint4*>(x_router);
    for (int base = b_start; base < b_end; base += 32) {
        const int cnt = min_i32(32, b_end - base);
        for (int i = 0; i < cnt; ++i) {
            const uint4* xr = xr_base + static_cast<size_t>(base + i) * HIDDEN_VEC4;
            float acc = dot_f8_u4(w0, ld_ca_u4(xr + tid), 0.0f);
            if (has1) acc = dot_f8_u4(w1, ld_ca_u4(xr + tid + 256), acc);
            acc = warp_reduce_sum_down(acc);
            if (lane == 0) smem_part[i][warp_id] = acc;
        }
        __syncthreads();
        if (tid < cnt) {
            float sum = smem_part[tid][0] + smem_part[tid][1] + smem_part[tid][2] + smem_part[tid][3] +
                        smem_part[tid][4] + smem_part[tid][5] + smem_part[tid][6] + smem_part[tid][7];
            logits_scratch[(base + tid) * NUM_EXPERTS + e] = __bfloat162float(__float2bfloat16(sum));
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence();
        int finished = atomic_add_acq_rel_gpu(done_counter, 1) + 1;
        is_last = (finished == static_cast<int>(gridDim.x * gridDim.y));
        if (is_last) store_relaxed_gpu_i32(done_counter, 0);
    }
    __syncthreads();

    if (!is_last) return;

    __shared__ int32_t smem_cnt[NUM_EXPERTS];
    __shared__ int32_t smem_off[NUM_EXPERTS];
    __shared__ int32_t smem_cur[NUM_EXPERTS];
    __shared__ int32_t smem_toff[NUM_EXPERTS];
    __shared__ int32_t smem_wsum[4];
    __shared__ int32_t smem_wtsum[4];
    __shared__ int32_t smem_tki[512];
    __shared__ float smem_tkw[512];

    if (tid < NUM_EXPERTS) smem_cnt[tid] = 0;
    __syncthreads();

    for (int b = warp_id; b < B; b += 8) {
        const float* lg = logits_scratch + b * NUM_EXPERTS;
        float v0 = __ldcg(&lg[lane]);
        float v1 = __ldcg(&lg[lane + 32]);
        float v2 = __ldcg(&lg[lane + 64]);
        float v3 = __ldcg(&lg[lane + 96]);
        int i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96;

        float my_sel_val = 0.0f;
        int my_sel_idx = 0;
#pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            float bv = v0; int bi = i0;
            if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
            if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
            if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                int oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == k) { my_sel_val = bv; my_sel_idx = bi; }
            if (i0 == bi) v0 = -1e30f;
            if (i1 == bi) v1 = -1e30f;
            if (i2 == bi) v2 = -1e30f;
            if (i3 == bi) v3 = -1e30f;
        }
        float max_v = __shfl_sync(0xffffffffu, my_sel_val, 0);
        float p = (lane < TOP_K) ? expf(my_sel_val - max_v) : 0.0f;
        float sum = p;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (lane < TOP_K) {
            float wt = (p / sum) * __bfloat162float(per_expert_scale[my_sel_idx]);
            int slot = b * TOP_K + lane;
            if (slot < 512) {
                smem_tki[slot] = my_sel_idx;
                smem_tkw[slot] = wt;
            }
            if (top_k_idx != nullptr) top_k_idx[slot] = my_sel_idx;
            if (top_k_weights != nullptr) top_k_weights[slot] = wt;
            atomicAdd(&smem_cnt[my_sel_idx], 1);
        }
    }
    __syncthreads();

    if (tid < NUM_EXPERTS) {
        int c = smem_cnt[tid];
        int nt = (c + BM_TILE - 1) / BM_TILE;
        int wc = c, wnt = nt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int nc = __shfl_up_sync(0xffffffffu, wc, off);
            int nnt = __shfl_up_sync(0xffffffffu, wnt, off);
            if (lane >= off) { wc += nc; wnt += nnt; }
        }
        if (lane == 31) {
            smem_wsum[warp_id] = wc;
            smem_wtsum[warp_id] = wnt;
        }
        smem_off[tid] = wc - c;
        smem_toff[tid] = wnt - nt;
    }
    __syncthreads();

    if (tid < NUM_EXPERTS) {
        int base_c = 0, base_t = 0;
        for (int w = 0; w < warp_id; ++w) {
            base_c += smem_wsum[w];
            base_t += smem_wtsum[w];
        }
        int c = smem_cnt[tid];
        int base_m = smem_off[tid] + base_c;
        int tb = smem_toff[tid] + base_t;
        smem_cur[tid] = base_m;
        int nt = (c + BM_TILE - 1) / BM_TILE;
        for (int k = 0; k < nt; ++k) {
            tile_expert[tb + k] = tid;
            tile_m_start[tb + k] = base_m + k * BM_TILE;
            tile_m_count[tb + k] = min_i32(BM_TILE, c - k * BM_TILE);
        }
        if (tid == NUM_EXPERTS - 1) {
            *total_tiles = tb + nt;
        }
    }
    __syncthreads();

    const int T = B * TOP_K;
    pdl_trigger();
    for (int i = tid; i < T; i += 256) {
        int ex = (i < 512) ? smem_tki[i] : top_k_idx[i];
        float wt = (i < 512) ? smem_tkw[i] : top_k_weights[i];
        int pos = atomicAdd(&smem_cur[ex], 1);
        sorted_tok_slot[pos] = i;
        sorted_weight[pos] = wt;
    }
}

}

extern "C" {

__global__ void gemma4_batch_embed_decode_self_feed(
    const int32_t* __restrict__ d_token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ h_norm_out,
    int32_t B,
    float eps
) {
    using namespace gemma4_batch_internal;
    __shared__ float sm[16];
    int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    pdl_wait();
    pdl_trigger();
    int32_t tid = d_token_ids[b];
    int idx = threadIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(embed_table + static_cast<size_t>(tid) * HIDDEN_SIZE);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual_out + static_cast<size_t>(b) * HIDDEN_SIZE);

    const __nv_bfloat162 scale2 = __float2bfloat162_rn(EMBED_SCALE_BF16);
    uint4 v = src[idx];
    __nv_bfloat162 b0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.x), scale2);
    __nv_bfloat162 b1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.y), scale2);
    __nv_bfloat162 b2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.z), scale2);
    __nv_bfloat162 b3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.w), scale2);
    uint4 scaled_u4;
    scaled_u4.x = *reinterpret_cast<uint32_t*>(&b0);
    scaled_u4.y = *reinterpret_cast<uint32_t*>(&b1);
    scaled_u4.z = *reinterpret_cast<uint32_t*>(&b2);
    scaled_u4.w = *reinterpret_cast<uint32_t*>(&b3);
    res_u4[idx] = scaled_u4;

    if (h_norm_out != nullptr) {
        uint4* out_u4 = reinterpret_cast<uint4*>(h_norm_out + static_cast<size_t>(b) * HIDDEN_SIZE);
        float xf[8];
        unpack_u4_to_f32(scaled_u4, xf);
        float total_sq = block_reduce_sum_f32<11>(sum8_sq(xf), sm);
        float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);
        float of[8];
        if (norm_weight != nullptr) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_weight);
            float wf[8];
            unpack_u4_to_f32(w_u4[idx], wf);
#pragma unroll
            for (int j = 0; j < 8; ++j) of[j] = xf[j] * inv_rms * wf[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) of[j] = xf[j] * inv_rms;
        }
        out_u4[idx] = pack_f32_to_u4(of);
    }
}

__global__ void gemma4_batch_boundary_a(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ w_post_attn,
    const __nv_bfloat16* __restrict__ w_pre_ffn,
    const __nv_bfloat16* __restrict__ w_pre_ffn_2,
    const __nv_bfloat16* __restrict__ w_router_scale,
    __nv_bfloat16* __restrict__ out_mlp,
    __nv_bfloat16* __restrict__ out_moe,
    __nv_bfloat16* __restrict__ out_router,
    int32_t B,
    float eps
) {
    using namespace gemma4_batch_internal;
    __shared__ float sm[16];
    int row = static_cast<int>(blockIdx.x);
    if (row >= B) return;
    pdl_wait();
    pdl_trigger();
    int idx = threadIdx.x;
    size_t row_off = static_cast<size_t>(row) * HIDDEN_SIZE;

    const uint4* ao_u4 = reinterpret_cast<const uint4*>(attn_out + row_off);
    const uint4* wpa_u4 = reinterpret_cast<const uint4*>(w_post_attn);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual + row_off);

    float af[8];
    unpack_u4_to_f32(ao_u4[idx], af);
    float sq_a = block_reduce_sum_f32<11>(sum8_sq(af), sm);
    float inv_rms_a = rsqrtf(sq_a * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);

    float wpa[8];
    unpack_u4_to_f32(wpa_u4[idx], wpa);
    float post_f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) post_f[j] = af[j] * inv_rms_a * wpa[j];
    uint4 post_u4 = pack_f32_to_u4(post_f);

    uint4 rv = res_u4[idx];
    __nv_bfloat162 s0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.x));
    __nv_bfloat162 s1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.y));
    __nv_bfloat162 s2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.z));
    __nv_bfloat162 s3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.w));
    uint4 new_res_u4;
    new_res_u4.x = *reinterpret_cast<uint32_t*>(&s0);
    new_res_u4.y = *reinterpret_cast<uint32_t*>(&s1);
    new_res_u4.z = *reinterpret_cast<uint32_t*>(&s2);
    new_res_u4.w = *reinterpret_cast<uint32_t*>(&s3);
    res_u4[idx] = new_res_u4;

    float rf[8];
    unpack_u4_to_f32(new_res_u4, rf);
    float sq_r = block_reduce_sum_f32<11>(sum8_sq(rf), sm);
    float inv_rms_r = rsqrtf(sq_r * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);

    if (out_mlp != nullptr) {
        const uint4* w1_u4 = reinterpret_cast<const uint4*>(w_pre_ffn);
        uint4* o1_u4 = reinterpret_cast<uint4*>(out_mlp + row_off);
        float w1[8], o1[8];
        unpack_u4_to_f32(w1_u4[idx], w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) o1[j] = rf[j] * inv_rms_r * w1[j];
        o1_u4[idx] = pack_f32_to_u4(o1);
    }

    if (out_moe != nullptr) {
        const uint4* w2_u4 = reinterpret_cast<const uint4*>(w_pre_ffn_2);
        uint4* o2_u4 = reinterpret_cast<uint4*>(out_moe + row_off);
        float w2[8], o2[8];
        unpack_u4_to_f32(w2_u4[idx], w2);
#pragma unroll
        for (int j = 0; j < 8; ++j) o2[j] = rf[j] * inv_rms_r * w2[j];
        o2_u4[idx] = pack_f32_to_u4(o2);
    }

    if (out_router != nullptr) {
        const uint4* wr_u4 = reinterpret_cast<const uint4*>(w_router_scale);
        uint4* or_u4 = reinterpret_cast<uint4*>(out_router + row_off);
        float rn[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) rn[j] = rf[j] * inv_rms_r;
        uint4 rn_u4 = pack_f32_to_u4(rn);
        uint4 wr = wr_u4[idx];
        __nv_bfloat162 m0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rn_u4.x), *reinterpret_cast<const __nv_bfloat162*>(&wr.x));
        __nv_bfloat162 m1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rn_u4.y), *reinterpret_cast<const __nv_bfloat162*>(&wr.y));
        __nv_bfloat162 m2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rn_u4.z), *reinterpret_cast<const __nv_bfloat162*>(&wr.z));
        __nv_bfloat162 m3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&rn_u4.w), *reinterpret_cast<const __nv_bfloat162*>(&wr.w));
        uint4 m_u4;
        m_u4.x = *reinterpret_cast<uint32_t*>(&m0);
        m_u4.y = *reinterpret_cast<uint32_t*>(&m1);
        m_u4.z = *reinterpret_cast<uint32_t*>(&m2);
        m_u4.w = *reinterpret_cast<uint32_t*>(&m3);
        float mf[8];
        unpack_u4_to_f32(m_u4, mf);
#pragma unroll
        for (int j = 0; j < 8; ++j) mf[j] *= ROUTER_INV_SQRT_H;
        or_u4[idx] = pack_f32_to_u4(mf);
    }
}

__global__ void gemma4_batch_boundary_b(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ mlp_out,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ w_post_ffn_1,
    const __nv_bfloat16* __restrict__ w_post_ffn_2,
    const __nv_bfloat16* __restrict__ w_post_ffn,
    const __nv_bfloat16* __restrict__ layer_scalar,
    const __nv_bfloat16* __restrict__ w_next_input_ln,
    __nv_bfloat16* __restrict__ out_next_normed,
    int32_t B,
    float eps
) {
    using namespace gemma4_batch_internal;
    __shared__ float sm[16];
    int row = static_cast<int>(blockIdx.x);
    if (row >= B) return;
    pdl_wait();
    pdl_trigger();
    int idx = threadIdx.x;
    size_t row_off = static_cast<size_t>(row) * HIDDEN_SIZE;

    float m1[8];
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(mlp_out + row_off)[idx], m1);
    float sq1 = block_reduce_sum_f32<11>(sum8_sq(m1), sm);
    float inv1 = rsqrtf(sq1 * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);
    float w1[8], h1f[8];
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(w_post_ffn_1)[idx], w1);
#pragma unroll
    for (int j = 0; j < 8; ++j) h1f[j] = m1[j] * inv1 * w1[j];
    uint4 h1_u4 = pack_f32_to_u4(h1f);

    float m2[8];
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(moe_out + row_off)[idx], m2);
    float sq2 = block_reduce_sum_f32<11>(sum8_sq(m2), sm);
    float inv2 = rsqrtf(sq2 * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);
    float w2[8], h2f[8];
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(w_post_ffn_2)[idx], w2);
#pragma unroll
    for (int j = 0; j < 8; ++j) h2f[j] = m2[j] * inv2 * w2[j];
    uint4 h2_u4 = pack_f32_to_u4(h2f);

    __nv_bfloat162 c0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.x), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.x));
    __nv_bfloat162 c1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.y), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.y));
    __nv_bfloat162 c2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.z), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.z));
    __nv_bfloat162 c3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&h1_u4.w), *reinterpret_cast<const __nv_bfloat162*>(&h2_u4.w));
    uint4 comb_u4;
    comb_u4.x = *reinterpret_cast<uint32_t*>(&c0);
    comb_u4.y = *reinterpret_cast<uint32_t*>(&c1);
    comb_u4.z = *reinterpret_cast<uint32_t*>(&c2);
    comb_u4.w = *reinterpret_cast<uint32_t*>(&c3);

    float cf[8];
    unpack_u4_to_f32(comb_u4, cf);
    float sqc = block_reduce_sum_f32<11>(sum8_sq(cf), sm);
    float invc = rsqrtf(sqc * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);
    float wp[8], pf[8];
    unpack_u4_to_f32(reinterpret_cast<const uint4*>(w_post_ffn)[idx], wp);
#pragma unroll
    for (int j = 0; j < 8; ++j) pf[j] = cf[j] * invc * wp[j];
    uint4 post_u4 = pack_f32_to_u4(pf);

    uint4* res_u4 = reinterpret_cast<uint4*>(residual + row_off);
    uint4 rv = res_u4[idx];
    __nv_bfloat162 r0 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.x));
    __nv_bfloat162 r1 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.y));
    __nv_bfloat162 r2 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.z));
    __nv_bfloat162 r3 = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w), *reinterpret_cast<const __nv_bfloat162*>(&post_u4.w));

    if (layer_scalar != nullptr) {
        __nv_bfloat16 sc = *layer_scalar;
        __nv_bfloat162 sc2 = __bfloat162bfloat162(sc);
        r0 = __hmul2(r0, sc2);
        r1 = __hmul2(r1, sc2);
        r2 = __hmul2(r2, sc2);
        r3 = __hmul2(r3, sc2);
    }

    uint4 hout_u4;
    hout_u4.x = *reinterpret_cast<uint32_t*>(&r0);
    hout_u4.y = *reinterpret_cast<uint32_t*>(&r1);
    hout_u4.z = *reinterpret_cast<uint32_t*>(&r2);
    hout_u4.w = *reinterpret_cast<uint32_t*>(&r3);
    res_u4[idx] = hout_u4;

    if (out_next_normed != nullptr && w_next_input_ln != nullptr) {
        float nf[8];
        unpack_u4_to_f32(hout_u4, nf);
        float sqn = block_reduce_sum_f32<11>(sum8_sq(nf), sm);
        float invn = rsqrtf(sqn * (1.0f / static_cast<float>(HIDDEN_SIZE)) + eps);
        float wn[8], on[8];
        unpack_u4_to_f32(reinterpret_cast<const uint4*>(w_next_input_ln)[idx], wn);
#pragma unroll
        for (int j = 0; j < 8; ++j) on[j] = nf[j] * invn * wn[j];
        reinterpret_cast<uint4*>(out_next_normed + row_off)[idx] = pack_f32_to_u4(on);
    }
}

__global__ void gemma4_batch_qkvn_rope_append_sliding(
    const __nv_bfloat16* __restrict__ q_raw,
    int32_t q_stride,
    const __nv_bfloat16* __restrict__ k_raw,
    int32_t k_stride,
    const __nv_bfloat16* __restrict__ v_raw,
    int32_t v_stride,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq_sliding,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    float eps
) {
    gemma4_batch_internal::batch_qkvn_rope_append_impl<256, 16, 8, 128, false, true>(
        q_raw, q_stride, k_raw, k_stride, v_raw, v_stride,
        q_norm_w, k_norm_w, inv_freq_sliding,
        q_out, k_cache, v_cache, d_pos, B, 1024, eps
    );
}

__global__ void gemma4_batch_qkvn_rope_append_global(
    const __nv_bfloat16* __restrict__ q_raw,
    int32_t q_stride,
    const __nv_bfloat16* __restrict__ k_raw,
    int32_t k_stride,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq_global,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t max_seq,
    float eps
) {
    gemma4_batch_internal::batch_qkvn_rope_append_impl<512, 16, 2, 64, true, false>(
        q_raw, q_stride, k_raw, k_stride, nullptr, 0,
        q_norm_w, k_norm_w, inv_freq_global,
        q_out, k_cache, v_cache, d_pos, B, max_seq, eps
    );
}

__global__ void gemma4_batch_attn_decode_sliding_split(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ partial_o,
    float2* __restrict__ partial_ml,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t max_splits,
    float scale
) {
    gemma4_batch_internal::batch_decode_splitkv_d256_impl<2, 8, 1024, 1024>(
        q, k_cache, v_cache, partial_o, partial_ml, d_pos, B, max_splits, scale
    );
}

__global__ void gemma4_batch_attn_decode_sliding_reduce(
    const float* __restrict__ partial_o,
    const float2* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t max_splits
) {
    gemma4_batch_internal::batch_decode_splitkv_reduce_impl<256, 1024, true, 16>(
        partial_o, partial_ml, out, d_pos, B, max_splits
    );
}

__global__ void gemma4_batch_attn_decode_global_split(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ partial_o,
    float2* __restrict__ partial_ml,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t max_seq,
    int32_t max_splits,
    float scale
) {
    extern __shared__ char gemma4_batch_smem_raw[];
    gemma4_batch_internal::batch_decode_splitkv_d512_tc_impl<16, 3>(
        q, k_cache, v_cache, partial_o, partial_ml, d_pos, B, max_seq, max_splits, scale, gemma4_batch_smem_raw
    );
}

__global__ void gemma4_batch_attn_decode_global_reduce(
    const float* __restrict__ partial_o,
    const float2* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int32_t B,
    int32_t max_splits
) {
    gemma4_batch_internal::batch_decode_splitkv_reduce_impl<512, 0, false, 16>(
        partial_o, partial_ml, out, d_pos, B, max_splits
    );
}

__global__ void gemma4_batch_geglu_tanh_bf16(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int32_t B
) {
    using namespace gemma4_batch_internal;
    int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    int c = threadIdx.x;
    if (c >= DENSE_INTER_VEC4) return;
    pdl_wait();
    pdl_trigger();

    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up + static_cast<size_t>(b) * (2 * DENSE_INTER_SIZE));
    const uint4* u_ptr = reinterpret_cast<const uint4*>(gate_up + static_cast<size_t>(b) * (2 * DENSE_INTER_SIZE) + DENSE_INTER_SIZE);
    uint4* o_ptr = reinterpret_cast<uint4*>(out + static_cast<size_t>(b) * DENSE_INTER_SIZE);

    uint4 gv = g_ptr[c];
    uint4 uv = u_ptr[c];
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gp[j]);
        float2 uf = __bfloat1622float2(up[j]);
        op[j] = __floats2bfloat162_rn(gelu_pytorch_tanh(gf.x) * uf.x, gelu_pytorch_tanh(gf.y) * uf.y);
    }
    o_ptr[c] = ov;
}

__global__ void gemma4_batch_softcap_argmax_self_feed(
    const void* __restrict__ logits,
    int32_t logits_is_f32,
    int32_t B,
    int32_t vocab_size,
    float softcap,
    float* __restrict__ blk_max_val,
    int32_t* __restrict__ blk_max_idx,
    uint32_t* __restrict__ retire_cnt,
    float* __restrict__ d_out_max_val,
    int32_t* __restrict__ d_token_ids,
    int32_t* __restrict__ d_out_tokens,
    int32_t out_stride,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_kv_len,
    int32_t* __restrict__ d_step,
    int32_t* __restrict__ d_stop_flags,
    int32_t ignore_eos
) {
    using namespace gemma4_batch_internal;
    const int bx = static_cast<int>(blockIdx.x);
    const int blocks_per_seq = static_cast<int>(gridDim.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;

    pdl_wait();
    pdl_trigger();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    float bv = -3.402823466e+38f;
    int32_t bi = 0x7fffffff;

    auto update_max = [&](float raw, int32_t idx) {
        float val = (softcap > 0.0f) ? (softcap * fast_tanh_sm90(raw * inv_softcap)) : raw;
        if (val > bv || (val == bv && idx < bi)) {
            bv = val;
            bi = idx;
        }
    };

    if (logits_is_f32) {
        const float* row = reinterpret_cast<const float*>(logits) + static_cast<size_t>(b) * vocab_size;
        const int vec_n = vocab_size >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int stride = blocks_per_seq * blockDim.x;
        for (int vi = bx * blockDim.x + tid; vi < vec_n; vi += stride) {
            float4 v = row4[vi];
            int32_t base = vi << 2;
            update_max(v.x, base);
            update_max(v.y, base + 1);
            update_max(v.z, base + 2);
            update_max(v.w, base + 3);
        }
        int tail = (vec_n << 2) + bx * blockDim.x + tid;
        if (tail < vocab_size) {
            update_max(row[tail], tail);
        }
    } else {
        const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(logits) + static_cast<size_t>(b) * vocab_size;
        const int vec_n = vocab_size >> 3;
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        const int stride = blocks_per_seq * blockDim.x;
        for (int vi = bx * blockDim.x + tid; vi < vec_n; vi += stride) {
            uint4 u = row8[vi];
            float vf[8];
            unpack_u4_to_f32(u, vf);
            int32_t base = vi << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                update_max(vf[j], base + j);
            }
        }
        int tail = (vec_n << 3) + bx * blockDim.x + tid;
        if (tail < vocab_size) {
            update_max(__bfloat162float(row[tail]), tail);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ bool sm_is_last;

    if (lane == 0) {
        sm_v[warp] = bv;
        sm_i[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
        bv = (lane < 8) ? sm_v[lane] : -3.402823466e+38f;
        bi = (lane < 8) ? sm_i[lane] : 0x7fffffff;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            const int slot = b * blocks_per_seq + bx;
            blk_max_val[slot] = bv;
            blk_max_idx[slot] = bi;
            __threadfence();
            uint32_t ticket = atomicAdd(retire_cnt, 1u);
            sm_is_last = (ticket == static_cast<uint32_t>(blocks_per_seq * B - 1));
        }
    }
    __syncthreads();

    if (!sm_is_last) return;

    const int32_t step = (d_step != nullptr) ? (*d_step) : 0;

    for (int sb = warp; sb < B; sb += 8) {
        float sbv = -3.402823466e+38f;
        int32_t sbi = 0x7fffffff;
        const int base = sb * blocks_per_seq;
        for (int i = lane; i < blocks_per_seq; i += 32) {
            float v = __ldcg(&blk_max_val[base + i]);
            int32_t id = __ldcg(&blk_max_idx[base + i]);
            if (v > sbv || (v == sbv && id < sbi)) {
                sbv = v;
                sbi = id;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, sbv, offset);
            int32_t oi = __shfl_xor_sync(0xffffffffu, sbi, offset);
            if (ov > sbv || (ov == sbv && oi < sbi)) {
                sbv = ov;
                sbi = oi;
            }
        }
        if (lane == 0) {
            if (sbi == 0x7fffffff) sbi = 0;
            if (d_out_max_val != nullptr) d_out_max_val[sb] = sbv;
            if (d_out_tokens != nullptr) d_out_tokens[static_cast<size_t>(sb) * out_stride + step] = sbi;
            if (d_token_ids != nullptr) d_token_ids[sb] = sbi;
            if (d_stop_flags != nullptr && ignore_eos == 0) {
                if (sbi == 1 || sbi == 106 || sbi == 50) {
                    d_stop_flags[sb] = 1;
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        *retire_cnt = 0u;
        if (d_pos != nullptr) *d_pos = (*d_pos) + 1;
        if (d_kv_len != nullptr) *d_kv_len = (*d_kv_len) + 1;
        if (d_step != nullptr) *d_step = step + 1;
    }
}

__global__ void gemma4_batch_moe_router_sort_bm4(
    const __nv_bfloat16* __restrict__ x_router,
    const __nv_bfloat16* __restrict__ router_proj,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    float* __restrict__ logits_scratch,
    int32_t* __restrict__ done_counter,
    int32_t* __restrict__ top_k_idx,
    float* __restrict__ top_k_weights,
    int32_t* __restrict__ sorted_tok_slot,
    float* __restrict__ sorted_weight,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_count,
    int32_t* __restrict__ total_tiles,
    int32_t B
) {
    gemma4_batch_internal::batch_moe_router_sort_impl<4>(
        x_router, router_proj, per_expert_scale, logits_scratch, done_counter,
        top_k_idx, top_k_weights, sorted_tok_slot, sorted_weight,
        tile_expert, tile_m_start, tile_m_count, total_tiles, B
    );
}

__global__ void gemma4_batch_moe_router_sort_bm16(
    const __nv_bfloat16* __restrict__ x_router,
    const __nv_bfloat16* __restrict__ router_proj,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    float* __restrict__ logits_scratch,
    int32_t* __restrict__ done_counter,
    int32_t* __restrict__ top_k_idx,
    float* __restrict__ top_k_weights,
    int32_t* __restrict__ sorted_tok_slot,
    float* __restrict__ sorted_weight,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_count,
    int32_t* __restrict__ total_tiles,
    int32_t B
) {
    gemma4_batch_internal::batch_moe_router_sort_impl<16>(
        x_router, router_proj, per_expert_scale, logits_scratch, done_counter,
        top_k_idx, top_k_weights, sorted_tok_slot, sorted_weight,
        tile_expert, tile_m_start, tile_m_count, total_tiles, B
    );
}

__global__ void gemma4_batch_moe_gate_up_gelu_simt_bm4(
    const __nv_bfloat16* __restrict__ x_norm2,
    const __nv_bfloat16* __restrict__ gate_up_proj,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ h_sorted
) {
    using namespace gemma4_batch_internal;
    constexpr int WARPS = 8;

    const int n_tile = static_cast<int>(blockIdx.x);
    const int tile_id = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int j = n_tile * WARPS + warp_id;

    pdl_wait();

    if (tile_id >= *total_tiles) return;

    const int expert = tile_expert[tile_id];
    const int m_start = tile_m_start[tile_id];
    const int m_count = tile_m_count[tile_id];

    int toks[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        toks[m] = (m < m_count) ? (sorted_tok_slot[m_start + m] >> 3) : 0;
    }

    const uint4* x_base = reinterpret_cast<const uint4*>(x_norm2);
    const size_t expert_base = static_cast<size_t>(expert) * MOE_GATE_UP_SIZE * HIDDEN_VEC4;
    const uint4* g_row = reinterpret_cast<const uint4*>(gate_up_proj) + expert_base + static_cast<size_t>(j) * HIDDEN_VEC4;
    const uint4* u_row = g_row + static_cast<size_t>(MOE_INTER_SIZE) * HIDDEN_VEC4;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (m_count == 1) {
        const uint4* x0 = x_base + static_cast<size_t>(toks[0]) * HIDDEN_VEC4;
        uint4 g_cur = ld_cs_u4(g_row + lane);
        uint4 u_cur = ld_cs_u4(u_row + lane);
#pragma unroll
        for (int k = 0; k < 11; ++k) {
            uint4 g_nxt, u_nxt;
            if (k + 1 < 11) {
                g_nxt = ld_cs_u4(g_row + (k + 1) * 32 + lane);
                u_nxt = ld_cs_u4(u_row + (k + 1) * 32 + lane);
            }
            float xf[8];
            unpack_u4_to_f32(ld_ca_u4(x0 + k * 32 + lane), xf);
            ga[0] = dot_f8_u4(xf, g_cur, ga[0]);
            ua[0] = dot_f8_u4(xf, u_cur, ua[0]);
            g_cur = g_nxt;
            u_cur = u_nxt;
        }
    } else if (m_count == 2) {
        const uint4* x0 = x_base + static_cast<size_t>(toks[0]) * HIDDEN_VEC4;
        const uint4* x1 = x_base + static_cast<size_t>(toks[1]) * HIDDEN_VEC4;
        uint4 g_cur = ld_cs_u4(g_row + lane);
        uint4 u_cur = ld_cs_u4(u_row + lane);
#pragma unroll
        for (int k = 0; k < 11; ++k) {
            uint4 g_nxt, u_nxt;
            if (k + 1 < 11) {
                g_nxt = ld_cs_u4(g_row + (k + 1) * 32 + lane);
                u_nxt = ld_cs_u4(u_row + (k + 1) * 32 + lane);
            }
            float gf[8], uf[8];
            unpack_u4_to_f32(g_cur, gf);
            unpack_u4_to_f32(u_cur, uf);
            uint4 xv0 = ld_ca_u4(x0 + k * 32 + lane);
            uint4 xv1 = ld_ca_u4(x1 + k * 32 + lane);
            ga[0] = dot_f8_u4(gf, xv0, ga[0]);
            ua[0] = dot_f8_u4(uf, xv0, ua[0]);
            ga[1] = dot_f8_u4(gf, xv1, ga[1]);
            ua[1] = dot_f8_u4(uf, xv1, ua[1]);
            g_cur = g_nxt;
            u_cur = u_nxt;
        }
    } else {
        uint4 g_cur = ld_cs_u4(g_row + lane);
        uint4 u_cur = ld_cs_u4(u_row + lane);
        for (int k = 0; k < 11; ++k) {
            uint4 g_nxt, u_nxt;
            if (k + 1 < 11) {
                g_nxt = ld_cs_u4(g_row + (k + 1) * 32 + lane);
                u_nxt = ld_cs_u4(u_row + (k + 1) * 32 + lane);
            }
            float gf[8], uf[8];
            unpack_u4_to_f32(g_cur, gf);
            unpack_u4_to_f32(u_cur, uf);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_count) {
                    uint4 xv = ld_ca_u4(x_base + static_cast<size_t>(toks[m]) * HIDDEN_VEC4 + k * 32 + lane);
                    ga[m] = dot_f8_u4(gf, xv, ga[m]);
                    ua[m] = dot_f8_u4(uf, xv, ua[m]);
                }
            }
            g_cur = g_nxt;
            u_cur = u_nxt;
        }
    }

    pdl_trigger();
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_count) {
            float gv = warp_reduce_sum_down(ga[m]);
            float uv = warp_reduce_sum_down(ua[m]);
            if (lane == 0) {
                h_sorted[static_cast<size_t>(m_start + m) * MOE_INTER_SIZE + j] =
                    __float2bfloat16(gelu_pytorch_tanh(gv) * uv);
            }
        }
    }
}

__global__ void gemma4_batch_moe_down_simt_bm4(
    const __nv_bfloat16* __restrict__ h_sorted,
    const __nv_bfloat16* __restrict__ down_proj,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ sorted_weight,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ y_tok_slot
) {
    using namespace gemma4_batch_internal;
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_WARP = 4;
    constexpr int BN = WARPS * ROWS_PER_WARP;

    const int n_tile = static_cast<int>(blockIdx.x);
    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= *total_tiles) return;

    const int expert = tile_expert[tile_id];
    const int m_start = tile_m_start[tile_id];
    const int m_count = tile_m_count[tile_id];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int ts[4];
    float wt[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        ts[m] = (m < m_count) ? sorted_tok_slot[m_start + m] : 0;
        wt[m] = (m < m_count) ? sorted_weight[m_start + m] : 0.0f;
    }

    const uint4* h_base = reinterpret_cast<const uint4*>(h_sorted);
    const size_t expert_base = static_cast<size_t>(expert) * HIDDEN_SIZE * MOE_INTER_VEC4;
    const uint4* d_exp = reinterpret_cast<const uint4*>(down_proj) + expert_base;

    const int r_base = n_tile * BN + warp_id * ROWS_PER_WARP;
    const uint4* row0 = d_exp + static_cast<size_t>(r_base) * MOE_INTER_VEC4;
    uint4 a0 = ld_cs_u4(row0 + lane);
    uint4 a1 = ld_cs_u4(row0 + 32 + lane);
    uint4 a2 = (lane < 24) ? ld_cs_u4(row0 + 64 + lane) : uint4{0u, 0u, 0u, 0u};

    pdl_wait();

#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
        uint4 b0, b1, b2;
        if (rw + 1 < ROWS_PER_WARP) {
            const uint4* rown = d_exp + static_cast<size_t>(r_base + rw + 1) * MOE_INTER_VEC4;
            b0 = ld_cs_u4(rown + lane);
            b1 = ld_cs_u4(rown + 32 + lane);
            b2 = (lane < 24) ? ld_cs_u4(rown + 64 + lane) : uint4{0u, 0u, 0u, 0u};
        }
        float w0[8], w1[8], w2[8];
        unpack_u4_to_f32(a0, w0);
        unpack_u4_to_f32(a1, w1);
        if (lane < 24) unpack_u4_to_f32(a2, w2);

#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_count) {
                const uint4* hr = h_base + static_cast<size_t>(m_start + m) * MOE_INTER_VEC4;
                float acc = dot_f8_u4(w0, ld_ca_u4(hr + lane), 0.0f);
                acc = dot_f8_u4(w1, ld_ca_u4(hr + 32 + lane), acc);
                if (lane < 24) acc = dot_f8_u4(w2, ld_ca_u4(hr + 64 + lane), acc);
                acc = warp_reduce_sum_down(acc);
                if (lane == 0) {
                    y_tok_slot[static_cast<size_t>(ts[m]) * HIDDEN_SIZE + (r_base + rw)] =
                        __float2bfloat16(acc * wt[m]);
                }
            }
        }
        a0 = b0; a1 = b1; a2 = b2;
    }
    pdl_trigger();
}

__global__ void gemma4_batch_moe_gate_up_gelu_tc_bm16(
    const __nv_bfloat16* __restrict__ x_norm2,
    const __nv_bfloat16* __restrict__ gate_up_proj,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ h_sorted
) {
    using namespace gemma4_batch_internal;
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STAGES = 3;

    const int n_tile = static_cast<int>(blockIdx.x);
    const int tile_id = static_cast<int>(blockIdx.y);

    pdl_wait();

    if (tile_id >= *total_tiles) return;

    const int expert = tile_expert[tile_id];
    const int m_start = tile_m_start[tile_id];
    const int m_count = tile_m_count[tile_id];
    const int n_base_blk = n_tile * BN;

    extern __shared__ char gemma4_batch_smem_raw[];
    __nv_bfloat16* smem_bf16 = reinterpret_cast<__nv_bfloat16*>(gemma4_batch_smem_raw);
    __nv_bfloat16 (*smem_A)[BM][BK] = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(smem_bf16);
    __nv_bfloat16 (*smem_Bg)[BN][BK] = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(smem_bf16 + STAGES * BM * BK);
    __nv_bfloat16 (*smem_Bu)[BN][BK] = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(smem_bf16 + STAGES * (BM + BN) * BK);

    __shared__ int32_t smem_tok[BM];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (tid < BM) smem_tok[tid] = (tid < m_count) ? (sorted_tok_slot[m_start + tid] >> 3) : -1;
    __syncthreads();

    const uint64_t policy = l2_evict_first_policy();
    const __nv_bfloat16* g_base = gate_up_proj + (static_cast<size_t>(expert) * MOE_GATE_UP_SIZE + n_base_blk) * HIDDEN_SIZE;
    const __nv_bfloat16* u_base = g_base + static_cast<size_t>(MOE_INTER_SIZE) * HIDDEN_SIZE;

    auto issue_stage = [&](int stage, int kt) {
        const int k_off = kt * BK;
        if (tid < 128) {
            int r = tid >> 3;
            int ch = tid & 7;
            int sw = ch ^ (r & 7);
            int tok = smem_tok[r];
            cp_async_cg_16_z(&smem_A[stage][r][sw * 8],
                             x_norm2 + static_cast<size_t>(tok >= 0 ? tok : 0) * HIDDEN_SIZE + k_off + ch * 8,
                             tok >= 0);
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 3;
            int ch = idx & 7;
            int sw = ch ^ (r & 7);
            cp_async_cg_16_evict(&smem_Bg[stage][r][sw * 8], g_base + static_cast<size_t>(r) * HIDDEN_SIZE + k_off + ch * 8, policy);
            cp_async_cg_16_evict(&smem_Bu[stage][r][sw * 8], u_base + static_cast<size_t>(r) * HIDDEN_SIZE + k_off + ch * 8, policy);
        }
        cp_async_commit();
    };

    const int num_k = HIDDEN_SIZE / BK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue_stage(s, s);

    float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int w_n = warp_id * 8;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = kt % STAGES;
        int prefetch_kt = kt + STAGES - 1;
        if (prefetch_kt < num_k) {
            issue_stage(prefetch_kt % STAGES, prefetch_kt);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = num_k - 1 - kt;
            if (rem == 1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int ch_b = (kk * 2) + ((lane >> 3) & 1);
            int rb = w_n + (lane & 7);
            uint32_t bg0, bg1, bu0, bu1;
            const __nv_bfloat16* ptr_bg = &smem_Bg[cur][rb][(ch_b ^ (rb & 7)) * 8];
            const __nv_bfloat16* ptr_bu = &smem_Bu[cur][rb][(ch_b ^ (rb & 7)) * 8];
            ldmatrix_x4(bg0, bg1, bu0, bu1, (lane < 16) ? ptr_bg : ptr_bu);

            int row_a = lane & 15;
            int ch_a = (kk * 2) + ((lane >> 4) & 1);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smem_A[cur][row_a][(ch_a ^ (row_a & 7)) * 8]);

            mma_m16n8k16_bf16(cg[0], cg[1], cg[2], cg[3], a0, a1, a2, a3, bg0, bg1);
            mma_m16n8k16_bf16(cu[0], cu[1], cu[2], cu[3], a0, a1, a2, a3, bu0, bu1);
        }
        __syncthreads();
    }

    pdl_trigger();
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col = n_base_blk + w_n + t * 2;
    int r0 = g;
    int r1 = g + 8;
    if (r0 < m_count) {
        *reinterpret_cast<__nv_bfloat162*>(h_sorted + static_cast<size_t>(m_start + r0) * MOE_INTER_SIZE + col) =
            __floats2bfloat162_rn(gelu_pytorch_tanh(cg[0]) * cu[0], gelu_pytorch_tanh(cg[1]) * cu[1]);
    }
    if (r1 < m_count) {
        *reinterpret_cast<__nv_bfloat162*>(h_sorted + static_cast<size_t>(m_start + r1) * MOE_INTER_SIZE + col) =
            __floats2bfloat162_rn(gelu_pytorch_tanh(cg[2]) * cu[2], gelu_pytorch_tanh(cg[3]) * cu[3]);
    }
}

__global__ void gemma4_batch_moe_down_tc_bm16(
    const __nv_bfloat16* __restrict__ h_sorted,
    const __nv_bfloat16* __restrict__ down_proj,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ sorted_weight,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ y_tok_slot
) {
    using namespace gemma4_batch_internal;
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 3;

    const int n_tile = static_cast<int>(blockIdx.x);
    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= *total_tiles) return;

    const int expert = tile_expert[tile_id];
    const int m_start = tile_m_start[tile_id];
    const int m_count = tile_m_count[tile_id];
    const int n_base_blk = n_tile * BN;

    extern __shared__ char gemma4_batch_smem_raw[];
    __nv_bfloat16* smem_bf16 = reinterpret_cast<__nv_bfloat16*>(gemma4_batch_smem_raw);
    __nv_bfloat16 (*smem_A)[BM][BK] = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(smem_bf16);
    __nv_bfloat16 (*smem_B)[BN][BK] = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(smem_bf16 + STAGES * BM * BK);

    __shared__ int32_t smem_ts[BM];
    __shared__ float smem_w[BM];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (tid < BM) {
        if (tid < m_count) {
            smem_ts[tid] = sorted_tok_slot[m_start + tid];
            smem_w[tid] = sorted_weight[m_start + tid];
        } else {
            smem_ts[tid] = -1;
            smem_w[tid] = 0.0f;
        }
    }
    __syncthreads();

    pdl_wait();

    const uint64_t policy = l2_evict_first_policy();
    const __nv_bfloat16* d_base = down_proj + (static_cast<size_t>(expert) * HIDDEN_SIZE + n_base_blk) * MOE_INTER_SIZE;

    auto issue_stage = [&](int stage, int kt) {
        const int k_off = kt * BK;
        if (tid < 128) {
            int r = tid >> 3;
            int ch = tid & 7;
            int sw = ch ^ (r & 7);
            cp_async_cg_16_z(&smem_A[stage][r][sw * 8],
                             h_sorted + static_cast<size_t>(m_start + (r < m_count ? r : 0)) * MOE_INTER_SIZE + k_off + ch * 8,
                             r < m_count);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 3;
            int ch = idx & 7;
            int sw = ch ^ (r & 7);
            cp_async_cg_16_evict(&smem_B[stage][r][sw * 8], d_base + static_cast<size_t>(r) * MOE_INTER_SIZE + k_off + ch * 8, policy);
        }
        cp_async_commit();
    };

    const int num_k = MOE_INTER_SIZE / BK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue_stage(s, s);

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int w_n = warp_id * 16;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = kt % STAGES;
        int prefetch_kt = kt + STAGES - 1;
        if (prefetch_kt < num_k) {
            issue_stage(prefetch_kt % STAGES, prefetch_kt);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = num_k - 1 - kt;
            if (rem == 1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int rb = w_n + (lane & 7) + ((lane >> 4) ? 8 : 0);
            int ch_b = (kk * 2) + ((lane >> 3) & 1);
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &smem_B[cur][rb][(ch_b ^ (rb & 7)) * 8]);

            int row_a = lane & 15;
            int ch_a = (kk * 2) + ((lane >> 4) & 1);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smem_A[cur][row_a][(ch_a ^ (row_a & 7)) * 8]);

            mma_m16n8k16_bf16(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    pdl_trigger();
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col0 = n_base_blk + w_n + t * 2;
    const int col1 = col0 + 8;
    int r0 = g;
    int r1 = g + 8;
    if (r0 < m_count) {
        __nv_bfloat16* dst = y_tok_slot + static_cast<size_t>(smem_ts[r0]) * HIDDEN_SIZE;
        float wt = smem_w[r0];
        *reinterpret_cast<__nv_bfloat162*>(dst + col0) = __floats2bfloat162_rn(c0[0] * wt, c0[1] * wt);
        *reinterpret_cast<__nv_bfloat162*>(dst + col1) = __floats2bfloat162_rn(c1[0] * wt, c1[1] * wt);
    }
    if (r1 < m_count) {
        __nv_bfloat16* dst = y_tok_slot + static_cast<size_t>(smem_ts[r1]) * HIDDEN_SIZE;
        float wt = smem_w[r1];
        *reinterpret_cast<__nv_bfloat162*>(dst + col0) = __floats2bfloat162_rn(c0[2] * wt, c0[3] * wt);
        *reinterpret_cast<__nv_bfloat162*>(dst + col1) = __floats2bfloat162_rn(c1[2] * wt, c1[3] * wt);
    }
}

__global__ void gemma4_batch_moe_reduce_finalize(
    const __nv_bfloat16* __restrict__ y_tok_slot,
    __nv_bfloat16* __restrict__ y_out,
    int32_t B
) {
    using namespace gemma4_batch_internal;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int tid = threadIdx.x;

    pdl_wait();
    pdl_trigger();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const uint4* base = reinterpret_cast<const uint4*>(y_tok_slot + static_cast<size_t>(b) * TOP_K * HIDDEN_SIZE);
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        uint4 v = base[k * HIDDEN_VEC4 + tid];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
        s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
    }
    uint4* yo = reinterpret_cast<uint4*>(y_out + static_cast<size_t>(b) * HIDDEN_SIZE);
    __nv_bfloat162 r0 = __floats2bfloat162_rn(s0, s1);
    __nv_bfloat162 r1 = __floats2bfloat162_rn(s2, s3);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(s4, s5);
    __nv_bfloat162 r3 = __floats2bfloat162_rn(s6, s7);
    yo[tid] = uint4{*reinterpret_cast<uint32_t*>(&r0), *reinterpret_cast<uint32_t*>(&r1),
                    *reinterpret_cast<uint32_t*>(&r2), *reinterpret_cast<uint32_t*>(&r3)};
}

}
"####;

pub const NUM_LAYERS: usize = 30;
pub const NUM_SLIDING_LAYERS: usize = 25;
pub const NUM_GLOBAL_LAYERS: usize = 5;
pub const HIDDEN_SIZE: usize = 2816;
pub const VOCAB_SIZE: usize = 262_144;
pub const ALIGN_BYTES: usize = 256;

pub const NUM_Q_HEADS: usize = 16;
pub const SLIDING_KV_HEADS: usize = 8;
pub const SLIDING_HEAD_DIM: usize = 256;
pub const SLIDING_WINDOW: usize = 1024;
pub const SLIDING_Q_DIM: usize = NUM_Q_HEADS * SLIDING_HEAD_DIM;
pub const SLIDING_KV_DIM: usize = SLIDING_KV_HEADS * SLIDING_HEAD_DIM;

pub const GLOBAL_KV_HEADS: usize = 2;
pub const GLOBAL_HEAD_DIM: usize = 512;
pub const GLOBAL_Q_DIM: usize = NUM_Q_HEADS * GLOBAL_HEAD_DIM;
pub const GLOBAL_KV_DIM: usize = GLOBAL_KV_HEADS * GLOBAL_HEAD_DIM;

pub const DENSE_INTERMEDIATE_SIZE: usize = 2112;
pub const NUM_EXPERTS: usize = 128;
pub const TOP_K_EXPERTS: usize = 8;
pub const MOE_INTERMEDIATE_SIZE: usize = 704;

pub const RMS_NORM_EPS: f32 = 1e-6;
pub const FINAL_LOGIT_SOFTCAP: f32 = 30.0;
pub const SLIDING_ROPE_THETA: f32 = 10_000.0;
pub const GLOBAL_ROPE_THETA: f32 = 1_000_000.0;
pub const GLOBAL_PARTIAL_ROTARY_FACTOR: f32 = 0.25;
pub const SLIDING_ROTARY_PAIRS: usize = 128;
pub const GLOBAL_ROTARY_PAIRS: usize = 64;

pub const SPLIT_KV_MAX_SPLITS: usize = 256;
pub const LM_HEAD_BLOCKS: usize = 264;
pub const SAMPLE_SCRATCH_BYTES: usize = 131_072;
pub const DEFAULT_CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
pub const PREFILL_CHUNK_SIZE: usize = 2048;

pub const DEFAULT_NVCC_FLAGS: &[&str] = &[
    "-arch=sm_90a",
    "--cubin",
    "-O3",
    "--use_fast_math",
    "-std=c++20",
];

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;
const CPU_SET_WORDS: usize = 1024 / (8 * size_of::<usize>());

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CpuSet {
    bits: [usize; CPU_SET_WORDS],
}

const _: () = {
    assert!(size_of::<CpuSet>() == 128);
};

impl CpuSet {
    pub fn empty() -> Self {
        Self { bits: [0usize; CPU_SET_WORDS] }
    }

    pub fn set(&mut self, cpu: usize) {
        let wbits = 8 * size_of::<usize>();
        let word = cpu / wbits;
        if word < CPU_SET_WORDS {
            self.bits[word] |= 1usize << (cpu % wbits);
        }
    }

    pub fn contains(&self, cpu: usize) -> bool {
        let wbits = 8 * size_of::<usize>();
        let word = cpu / wbits;
        word < CPU_SET_WORDS && (self.bits[word] & (1usize << (cpu % wbits))) != 0
    }

    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const CpuSet) -> c_int;
}

pub fn parse_cpulist(spec: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in spec.trim().split(',') {
        let item = part.trim();
        if item.is_empty() {
            continue;
        }
        if let Some((lo, hi)) = item.split_once('-') {
            if let (Ok(a), Ok(b)) = (lo.trim().parse::<usize>(), hi.trim().parse::<usize>()) {
                if a <= b {
                    cpus.extend(a..=b);
                }
            }
        } else if let Ok(c) = item.parse::<usize>() {
            cpus.push(c);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

pub fn format_cpulist(cpus: &[usize]) -> String {
    if cpus.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let (mut start, mut prev) = (cpus[0], cpus[0]);
    for &c in &cpus[1..] {
        if c == prev + 1 {
            prev = c;
            continue;
        }
        if !out.is_empty() {
            out.push(',');
        }
        if start == prev {
            out.push_str(&start.to_string());
        } else {
            out.push_str(&format!("{start}-{prev}"));
        }
        start = c;
        prev = c;
    }
    if !out.is_empty() {
        out.push(',');
    }
    if start == prev {
        out.push_str(&start.to_string());
    } else {
        out.push_str(&format!("{start}-{prev}"));
    }
    out
}

pub fn read_numa_node_cpulist(node: i32) -> Option<Vec<usize>> {
    if node < 0 {
        return None;
    }
    let raw = fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist")).ok()?;
    let cpus = parse_cpulist(&raw);
    (!cpus.is_empty()).then_some(cpus)
}

pub fn discover_numa_for_pci(pci_bus_id: &str) -> Option<(i32, Vec<usize>)> {
    let lower = pci_bus_id.trim().to_ascii_lowercase();
    let mut cands = vec![lower.clone()];
    if let Some(short) = lower.strip_prefix("0000") {
        if short.as_bytes().get(4) == Some(&b':') {
            cands.push(short.to_string());
        }
    }
    for cand in cands {
        if let Ok(raw) = fs::read_to_string(format!("/sys/bus/pci/devices/{cand}/numa_node")) {
            if let Ok(node) = raw.trim().parse::<i32>() {
                if let Some(cpus) = read_numa_node_cpulist(node) {
                    return Some((node, cpus));
                }
            }
        }
    }
    None
}

pub fn fallback_numa_cpus(device_ordinal: i32, world_size: usize) -> (i32, Vec<usize>) {
    if let Some(cpus) = read_numa_node_cpulist(device_ordinal) {
        return (device_ordinal, cpus);
    }
    let total = thread::available_parallelism().map(|n| n.get()).unwrap_or(80);
    let splits = world_size.max(1);
    let idx = (device_ordinal.max(0) as usize) % splits;
    let base = total / splits;
    let rem = total % splits;
    let start = idx * base + idx.min(rem);
    let len = base + usize::from(idx < rem);
    (idx as i32, (start..start + len).collect())
}

pub fn pin_current_thread(cpus: &[usize]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    let mut set = CpuSet::empty();
    for &c in cpus {
        set.set(c);
    }
    set.count() > 0 && unsafe { sched_setaffinity(0, size_of::<CpuSet>(), &set) == 0 }
}

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuGraphNode = *mut c_void;

pub type CublasStatus = c_int;
pub type CublasHandle = *mut c_void;
pub type CublasLtHandle = *mut c_void;
pub type CublasLtMatmulDesc = *mut c_void;
pub type CublasLtMatrixLayout = *mut c_void;
pub type CublasLtMatmulPreference = *mut c_void;

pub const CUDA_SUCCESS: CuResult = 0;
pub const CUDA_ERROR_NOT_READY: CuResult = 600;
pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

pub const CU_STREAM_DEFAULT: c_uint = 0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;

pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;

pub const CU_MEMHOSTALLOC_DEFAULT: c_uint = 0;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 2;
pub const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 4;

pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CU_GRAPH_NODE_TYPE_KERNEL: c_int = 0;
pub const CU_GRAPH_NODE_TYPE_MEMCPY: c_int = 1;
pub const CU_GRAPH_NODE_TYPE_MEMSET: c_int = 2;
pub const CU_GRAPH_NODE_TYPE_HOST: c_int = 3;
pub const CU_GRAPH_NODE_TYPE_GRAPH: c_int = 4;
pub const CU_GRAPH_NODE_TYPE_EMPTY: c_int = 5;

pub const CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH: c_ulonglong = 1;
pub const CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD: c_ulonglong = 2;
pub const CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH: c_ulonglong = 4;
pub const CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY: c_ulonglong = 8;

pub const CU_GRAPH_EXEC_UPDATE_SUCCESS: c_int = 0;

pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;

pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH: c_int = 120;

pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_64F: c_int = 1;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_8I: c_int = 3;
pub const CUDA_R_8U: c_int = 8;
pub const CUDA_R_32I: c_int = 10;
pub const CUDA_R_16BF: c_int = 14;
pub const CUDA_R_8F_E4M3: c_int = 28;
pub const CUDA_R_8F_E5M2: c_int = 29;

pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_OP_C: c_int = 2;

pub const CUBLAS_COMPUTE_16F: c_int = 64;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_COMPUTE_32F_FAST_16F: c_int = 74;
pub const CUBLAS_COMPUTE_32F_FAST_16BF: c_int = 75;
pub const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;

pub const CUBLASLT_ORDER_COL: c_int = 0;
pub const CUBLASLT_ORDER_ROW: c_int = 1;

pub const CUBLASLT_MATRIX_LAYOUT_TYPE: c_int = 0;
pub const CUBLASLT_MATRIX_LAYOUT_ORDER: c_int = 1;
pub const CUBLASLT_MATRIX_LAYOUT_ROWS: c_int = 2;
pub const CUBLASLT_MATRIX_LAYOUT_COLS: c_int = 3;
pub const CUBLASLT_MATRIX_LAYOUT_LD: c_int = 4;
pub const CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: c_int = 5;
pub const CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: c_int = 6;

pub const CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: c_int = 0;
pub const CUBLASLT_MATMUL_DESC_SCALE_TYPE: c_int = 1;
pub const CUBLASLT_MATMUL_DESC_POINTER_MODE: c_int = 2;
pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_DESC_EPILOGUE: c_int = 7;
pub const CUBLASLT_MATMUL_DESC_BIAS_POINTER: c_int = 8;
pub const CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET: c_int = 15;
pub const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
pub const CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: c_int = 26;

pub const CUBLASLT_EPILOGUE_DEFAULT: c_int = 1;
pub const CUBLASLT_EPILOGUE_RELU: c_int = 2;
pub const CUBLASLT_EPILOGUE_BIAS: c_int = 4;
pub const CUBLASLT_EPILOGUE_GELU: c_int = 32;
pub const CUBLASLT_EPILOGUE_GELU_BIAS: c_int = 36;

pub const CUBLASLT_MATMUL_PREF_SEARCH_MODE: c_int = 0;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
pub const CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: c_int = 3;
pub const CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT: c_int = 9;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CudaKernelNodeParamsV2 {
    pub func: CuFunction,
    pub grid_dim_x: c_uint,
    pub grid_dim_y: c_uint,
    pub grid_dim_z: c_uint,
    pub block_dim_x: c_uint,
    pub block_dim_y: c_uint,
    pub block_dim_z: c_uint,
    pub shared_mem_bytes: c_uint,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: *mut c_void,
    pub ctx: CuContext,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: CublasStatus,
    pub waves_count: c_float,
    pub reserved: [c_int; 4],
}

pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_int = 4;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuClusterDim {
    pub x: c_uint,
    pub y: c_uint,
    pub z: c_uint,
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub union CuLaunchAttributeValue {
    pub pad: [u64; 8],
    pub cluster_dim: CuClusterDim,
    pub programmatic_stream_serialization_allowed: c_int,
    pub cooperative: c_int,
    pub priority: c_int,
    pub shared_mem_carveout: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuLaunchAttribute {
    pub id: c_int,
    pub pad: [u8; 4],
    pub value: CuLaunchAttributeValue,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuLaunchConfig {
    pub grid_dim_x: c_uint,
    pub grid_dim_y: c_uint,
    pub grid_dim_z: c_uint,
    pub block_dim_x: c_uint,
    pub block_dim_y: c_uint,
    pub block_dim_z: c_uint,
    pub shared_mem_bytes: c_uint,
    pub h_stream: CuStream,
    pub attrs: *mut CuLaunchAttribute,
    pub num_attrs: c_uint,
}

impl CuLaunchAttribute {
    pub fn pdl_enabled() -> Self {
        Self {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0u8; 4],
            value: CuLaunchAttributeValue {
                programmatic_stream_serialization_allowed: 1,
            },
        }
    }

    pub fn cluster_dim(x: u32, y: u32, z: u32) -> Self {
        Self {
            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            pad: [0u8; 4],
            value: CuLaunchAttributeValue {
                cluster_dim: CuClusterDim { x, y, z },
            },
        }
    }
}

const _: () = {
    assert!(size_of::<CuLaunchAttributeValue>() == 64);
    assert!(size_of::<CuLaunchAttribute>() == 72);
    assert!(size_of::<CuLaunchConfig>() == 56);
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuGraphExecUpdateResultInfo {
    pub result: c_int,
    pub error_node: CuGraphNode,
    pub error_from_node: CuGraphNode,
}

const _: () = {
    assert!(size_of::<CudaKernelNodeParamsV2>() == 72);
    assert!(size_of::<CublasLtMatmulAlgo>() == 64);
    assert!(size_of::<CublasLtMatmulHeuristicResult>() == 96);
    assert!(size_of::<CuGraphExecUpdateResultInfo>() == 24);
};

#[inline]
pub const fn is_global_layer(layer_idx: usize) -> bool {
    layer_idx % 6 == 5
}

#[inline]
pub const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

pub struct DynLib {
    handle: *mut c_void,
}

impl DynLib {
    pub fn open(candidates: &[&str]) -> Self {
        let mut errors = Vec::new();
        for name in candidates {
            let cname = CString::new(*name).unwrap();
            let handle = unsafe { dlopen(cname.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if !handle.is_null() {
                return Self { handle };
            }
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "unknown dlopen error".to_string()
            } else {
                unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned()
            };
            errors.push(format!("{name}: {msg}"));
        }
        panic!("failed to load library: {}", errors.join(" | "));
    }

    pub unsafe fn sym<T>(&self, name: &str) -> T {
        let cname = CString::new(name).unwrap();
        let ptr = dlsym(self.handle, cname.as_ptr());
        if ptr.is_null() {
            let err = dlerror();
            let msg = if err.is_null() {
                "symbol not found".to_string()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            };
            panic!("dlsym({name}) failed: {msg}");
        }
        transmute_copy::<*mut c_void, T>(&ptr)
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
            self.handle = null_mut();
        }
    }
}

pub struct CudaApi {
    _lib: DynLib,
    pub init: unsafe extern "C" fn(c_uint) -> CuResult,
    pub device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub device_get_pci_bus_id: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub device_total_mem_v2: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    pub device_primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    pub device_primary_ctx_release_v2: unsafe extern "C" fn(CuDevice) -> CuResult,
    pub ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    pub ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    pub ctx_get_stream_priority_range: unsafe extern "C" fn(*mut c_int, *mut c_int) -> CuResult,
    pub mem_get_info_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    pub mem_alloc_v2: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    pub memcpy_htod_v2: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub memcpy_dtoh_v2: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub memcpy_dtod_v2: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    pub memcpy_htod_async_v2:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub memcpy_dtoh_async_v2:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    pub memcpy_dtod_async_v2:
        unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    pub memset_d8_v2: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    pub memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult,
    pub memset_d32_v2: unsafe extern "C" fn(CuDevicePtr, c_uint, usize) -> CuResult,
    pub memset_d32_async: unsafe extern "C" fn(CuDevicePtr, c_uint, usize, CuStream) -> CuResult,
    pub stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub stream_create_with_priority: unsafe extern "C" fn(*mut CuStream, c_uint, c_int) -> CuResult,
    pub stream_destroy_v2: unsafe extern "C" fn(CuStream) -> CuResult,
    pub stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    pub stream_wait_event: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,
    pub event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    pub event_destroy_v2: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub event_record: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    pub event_query: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub event_synchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub event_elapsed_time_v2: unsafe extern "C" fn(*mut c_float, CuEvent, CuEvent) -> CuResult,
    pub module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    pub module_load_data_ex: unsafe extern "C" fn(
        *mut CuModule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CuResult,
    pub module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub func_set_attribute: unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult,
    pub launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    pub launch_kernel_ex: unsafe extern "C" fn(
        *const CuLaunchConfig,
        CuFunction,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    pub stream_begin_capture_v2: unsafe extern "C" fn(CuStream, c_int) -> CuResult,
    pub stream_end_capture: unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult,
    pub graph_instantiate_with_flags:
        unsafe extern "C" fn(*mut CuGraphExec, CuGraph, c_ulonglong) -> CuResult,
    pub graph_upload: unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult,
    pub graph_launch: unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult,
    pub graph_destroy: unsafe extern "C" fn(CuGraph) -> CuResult,
    pub graph_exec_destroy: unsafe extern "C" fn(CuGraphExec) -> CuResult,
    pub graph_get_nodes: unsafe extern "C" fn(CuGraph, *mut CuGraphNode, *mut usize) -> CuResult,
    pub graph_node_get_type: unsafe extern "C" fn(CuGraphNode, *mut c_int) -> CuResult,
    pub graph_kernel_node_get_params_v2:
        unsafe extern "C" fn(CuGraphNode, *mut CudaKernelNodeParamsV2) -> CuResult,
    pub graph_exec_kernel_node_set_params_v2:
        unsafe extern "C" fn(CuGraphExec, CuGraphNode, *const CudaKernelNodeParamsV2) -> CuResult,
    pub graph_exec_update_v2:
        unsafe extern "C" fn(CuGraphExec, CuGraph, *mut CuGraphExecUpdateResultInfo) -> CuResult,
    pub get_error_name: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
    pub get_error_string: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
}

impl CudaApi {
    pub fn load() -> Self {
        let lib = DynLib::open(&["libcuda.so.1", "libcuda.so"]);
        unsafe {
            Self {
                init: lib.sym("cuInit"),
                device_get_count: lib.sym("cuDeviceGetCount"),
                device_get: lib.sym("cuDeviceGet"),
                device_get_pci_bus_id: lib.sym("cuDeviceGetPCIBusId"),
                device_get_attribute: lib.sym("cuDeviceGetAttribute"),
                device_total_mem_v2: lib.sym("cuDeviceTotalMem_v2"),
                device_primary_ctx_retain: lib.sym("cuDevicePrimaryCtxRetain"),
                device_primary_ctx_release_v2: lib.sym("cuDevicePrimaryCtxRelease_v2"),
                ctx_set_current: lib.sym("cuCtxSetCurrent"),
                ctx_synchronize: lib.sym("cuCtxSynchronize"),
                ctx_get_stream_priority_range: lib.sym("cuCtxGetStreamPriorityRange"),
                mem_get_info_v2: lib.sym("cuMemGetInfo_v2"),
                mem_alloc_v2: lib.sym("cuMemAlloc_v2"),
                mem_free_v2: lib.sym("cuMemFree_v2"),
                mem_host_alloc: lib.sym("cuMemHostAlloc"),
                mem_free_host: lib.sym("cuMemFreeHost"),
                memcpy_htod_v2: lib.sym("cuMemcpyHtoD_v2"),
                memcpy_dtoh_v2: lib.sym("cuMemcpyDtoH_v2"),
                memcpy_dtod_v2: lib.sym("cuMemcpyDtoD_v2"),
                memcpy_htod_async_v2: lib.sym("cuMemcpyHtoDAsync_v2"),
                memcpy_dtoh_async_v2: lib.sym("cuMemcpyDtoHAsync_v2"),
                memcpy_dtod_async_v2: lib.sym("cuMemcpyDtoDAsync_v2"),
                memset_d8_v2: lib.sym("cuMemsetD8_v2"),
                memset_d8_async: lib.sym("cuMemsetD8Async"),
                memset_d32_v2: lib.sym("cuMemsetD32_v2"),
                memset_d32_async: lib.sym("cuMemsetD32Async"),
                stream_create: lib.sym("cuStreamCreate"),
                stream_create_with_priority: lib.sym("cuStreamCreateWithPriority"),
                stream_destroy_v2: lib.sym("cuStreamDestroy_v2"),
                stream_synchronize: lib.sym("cuStreamSynchronize"),
                stream_wait_event: lib.sym("cuStreamWaitEvent"),
                event_create: lib.sym("cuEventCreate"),
                event_destroy_v2: lib.sym("cuEventDestroy_v2"),
                event_record: lib.sym("cuEventRecord"),
                event_query: lib.sym("cuEventQuery"),
                event_synchronize: lib.sym("cuEventSynchronize"),
                event_elapsed_time_v2: lib.sym("cuEventElapsedTime_v2"),
                module_load_data: lib.sym("cuModuleLoadData"),
                module_load_data_ex: lib.sym("cuModuleLoadDataEx"),
                module_unload: lib.sym("cuModuleUnload"),
                module_get_function: lib.sym("cuModuleGetFunction"),
                func_set_attribute: lib.sym("cuFuncSetAttribute"),
                launch_kernel: lib.sym("cuLaunchKernel"),
                launch_kernel_ex: lib.sym("cuLaunchKernelEx"),
                stream_begin_capture_v2: lib.sym("cuStreamBeginCapture_v2"),
                stream_end_capture: lib.sym("cuStreamEndCapture"),
                graph_instantiate_with_flags: lib.sym("cuGraphInstantiateWithFlags"),
                graph_upload: lib.sym("cuGraphUpload"),
                graph_launch: lib.sym("cuGraphLaunch"),
                graph_destroy: lib.sym("cuGraphDestroy"),
                graph_exec_destroy: lib.sym("cuGraphExecDestroy"),
                graph_get_nodes: lib.sym("cuGraphGetNodes"),
                graph_node_get_type: lib.sym("cuGraphNodeGetType"),
                graph_kernel_node_get_params_v2: lib.sym("cuGraphKernelNodeGetParams_v2"),
                graph_exec_kernel_node_set_params_v2: lib.sym("cuGraphExecKernelNodeSetParams_v2"),
                graph_exec_update_v2: lib.sym("cuGraphExecUpdate_v2"),
                get_error_name: lib.sym("cuGetErrorName"),
                get_error_string: lib.sym("cuGetErrorString"),
                _lib: lib,
            }
        }
    }

    pub fn check(&self, code: CuResult, op: &str) {
        if code != CUDA_SUCCESS {
            let mut name_ptr: *const c_char = null();
            let mut msg_ptr: *const c_char = null();
            unsafe {
                (self.get_error_name)(code, &mut name_ptr);
                (self.get_error_string)(code, &mut msg_ptr);
            }
            let name = if name_ptr.is_null() {
                "UNKNOWN"
            } else {
                unsafe { CStr::from_ptr(name_ptr) }
                    .to_str()
                    .unwrap_or("UNKNOWN")
            };
            let msg = if msg_ptr.is_null() {
                ""
            } else {
                unsafe { CStr::from_ptr(msg_ptr) }.to_str().unwrap_or("")
            };
            panic!("CUDA error in {op}: {code} ({name}: {msg})");
        }
    }

    pub fn alloc(&self, bytes: usize) -> CuDevicePtr {
        let mut ptr: CuDevicePtr = 0;
        self.check(unsafe { (self.mem_alloc_v2)(&mut ptr, bytes) }, "cuMemAlloc_v2");
        ptr
    }

    pub fn free(&self, ptr: CuDevicePtr) {
        if ptr != 0 {
            self.check(unsafe { (self.mem_free_v2)(ptr) }, "cuMemFree_v2");
        }
    }

    pub fn mem_info(&self) -> (usize, usize) {
        let mut free: usize = 0;
        let mut total: usize = 0;
        self.check(
            unsafe { (self.mem_get_info_v2)(&mut free, &mut total) },
            "cuMemGetInfo_v2",
        );
        (free, total)
    }

    pub fn memcpy_htod<T>(&self, dst: CuDevicePtr, src: &[T]) {
        let bytes = std::mem::size_of_val(src);
        if bytes > 0 {
            self.check(
                unsafe { (self.memcpy_htod_v2)(dst, src.as_ptr() as *const c_void, bytes) },
                "cuMemcpyHtoD_v2",
            );
        }
    }

    pub fn memcpy_dtoh<T>(&self, dst: &mut [T], src: CuDevicePtr) {
        let bytes = std::mem::size_of_val(dst);
        if bytes > 0 {
            self.check(
                unsafe { (self.memcpy_dtoh_v2)(dst.as_mut_ptr() as *mut c_void, src, bytes) },
                "cuMemcpyDtoH_v2",
            );
        }
    }

    pub fn memcpy_dtod(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) {
        if bytes > 0 {
            self.check(
                unsafe { (self.memcpy_dtod_v2)(dst, src, bytes) },
                "cuMemcpyDtoD_v2",
            );
        }
    }

    pub fn memcpy_htod_async(
        &self,
        dst: CuDevicePtr,
        src: *const c_void,
        bytes: usize,
        stream: CuStream,
    ) {
        if bytes > 0 {
            self.check(
                unsafe { (self.memcpy_htod_async_v2)(dst, src, bytes, stream) },
                "cuMemcpyHtoDAsync_v2",
            );
        }
    }

    pub fn memcpy_dtoh_async(
        &self,
        dst: *mut c_void,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) {
        if bytes > 0 {
            self.check(
                unsafe { (self.memcpy_dtoh_async_v2)(dst, src, bytes, stream) },
                "cuMemcpyDtoHAsync_v2",
            );
        }
    }

    pub fn memcpy_dtod_async(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) {
        if bytes > 0 {
            self.check(
                unsafe { (self.memcpy_dtod_async_v2)(dst, src, bytes, stream) },
                "cuMemcpyDtoDAsync_v2",
            );
        }
    }

    pub fn memset_d8(&self, dst: CuDevicePtr, val: u8, bytes: usize) {
        if bytes > 0 {
            self.check(
                unsafe { (self.memset_d8_v2)(dst, val, bytes) },
                "cuMemsetD8_v2",
            );
        }
    }

    pub fn memset_d8_async(&self, dst: CuDevicePtr, val: u8, bytes: usize, stream: CuStream) {
        if bytes > 0 {
            self.check(
                unsafe { (self.memset_d8_async)(dst, val, bytes, stream) },
                "cuMemsetD8Async",
            );
        }
    }

    pub fn memset_d32_async(&self, dst: CuDevicePtr, val: u32, count: usize, stream: CuStream) {
        if count > 0 {
            self.check(
                unsafe { (self.memset_d32_async)(dst, val, count, stream) },
                "cuMemsetD32Async",
            );
        }
    }

    pub fn get_stream_priority_range(&self) -> (c_int, c_int) {
        let mut least: c_int = 0;
        let mut greatest: c_int = 0;
        self.check(
            unsafe { (self.ctx_get_stream_priority_range)(&mut least, &mut greatest) },
            "cuCtxGetStreamPriorityRange",
        );
        (least, greatest)
    }

    pub fn create_stream(&self, flags: c_uint) -> CuStream {
        let mut s: CuStream = null_mut();
        self.check(unsafe { (self.stream_create)(&mut s, flags) }, "cuStreamCreate");
        s
    }

    pub fn create_stream_with_priority(&self, flags: c_uint, priority: c_int) -> CuStream {
        let mut s: CuStream = null_mut();
        self.check(
            unsafe { (self.stream_create_with_priority)(&mut s, flags, priority) },
            "cuStreamCreateWithPriority",
        );
        s
    }

    pub fn destroy_stream(&self, stream: CuStream) {
        if !stream.is_null() {
            self.check(unsafe { (self.stream_destroy_v2)(stream) }, "cuStreamDestroy_v2");
        }
    }

    pub fn stream_sync(&self, stream: CuStream) {
        self.check(
            unsafe { (self.stream_synchronize)(stream) },
            "cuStreamSynchronize",
        );
    }

    pub fn stream_wait_event(&self, stream: CuStream, event: CuEvent) {
        self.check(
            unsafe { (self.stream_wait_event)(stream, event, 0) },
            "cuStreamWaitEvent",
        );
    }

    pub fn create_event(&self, flags: c_uint) -> CuEvent {
        let mut ev: CuEvent = null_mut();
        self.check(unsafe { (self.event_create)(&mut ev, flags) }, "cuEventCreate");
        ev
    }

    pub fn destroy_event(&self, event: CuEvent) {
        if !event.is_null() {
            self.check(unsafe { (self.event_destroy_v2)(event) }, "cuEventDestroy_v2");
        }
    }

    pub fn event_record(&self, event: CuEvent, stream: CuStream) {
        self.check(
            unsafe { (self.event_record)(event, stream) },
            "cuEventRecord",
        );
    }

    pub fn event_query(&self, event: CuEvent) -> bool {
        let rc = unsafe { (self.event_query)(event) };
        if rc == CUDA_SUCCESS {
            true
        } else if rc == CUDA_ERROR_NOT_READY {
            false
        } else {
            self.check(rc, "cuEventQuery");
            false
        }
    }

    pub fn event_sync(&self, event: CuEvent) {
        self.check(
            unsafe { (self.event_synchronize)(event) },
            "cuEventSynchronize",
        );
    }

    pub fn event_elapsed_ms(&self, start: CuEvent, end: CuEvent) -> f32 {
        let mut ms: c_float = 0.0;
        self.check(
            unsafe { (self.event_elapsed_time_v2)(&mut ms, start, end) },
            "cuEventElapsedTime_v2",
        );
        ms
    }

    pub fn set_func_max_dynamic_smem(&self, func: CuFunction, smem_bytes: i32) {
        self.check(
            unsafe {
                (self.func_set_attribute)(
                    func,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem_bytes,
                )
            },
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        );
    }

    pub fn launch(
        &self,
        func: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) {
        self.check(
            unsafe {
                (self.launch_kernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    smem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel",
        );
    }

    pub fn launch_pdl(
        &self,
        func: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) {
        let mut attr = CuLaunchAttribute::pdl_enabled();
        let cfg = CuLaunchConfig {
            grid_dim_x: grid.0,
            grid_dim_y: grid.1,
            grid_dim_z: grid.2,
            block_dim_x: block.0,
            block_dim_y: block.1,
            block_dim_z: block.2,
            shared_mem_bytes: smem_bytes,
            h_stream: stream,
            attrs: &mut attr as *mut CuLaunchAttribute,
            num_attrs: 1,
        };
        self.check(
            unsafe { (self.launch_kernel_ex)(&cfg, func, params.as_mut_ptr(), null_mut()) },
            "cuLaunchKernelEx",
        );
    }

    pub fn device_count(&self) -> i32 {
        let mut count: c_int = 0;
        self.check(unsafe { (self.device_get_count)(&mut count) }, "cuDeviceGetCount");
        count
    }

    pub fn device_pci_bus_id(&self, device: CuDevice) -> Option<String> {
        let mut buf = [0 as c_char; 64];
        let rc = unsafe { (self.device_get_pci_bus_id)(buf.as_mut_ptr(), 64, device) };
        if rc == CUDA_SUCCESS {
            Some(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
        } else {
            None
        }
    }

    pub fn set_func_preferred_smem_carveout(&self, func: CuFunction, carveout: i32) {
        self.check(
            unsafe {
                (self.func_set_attribute)(
                    func,
                    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    carveout,
                )
            },
            "cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)",
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_pdl_cluster(
        &self,
        func: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        cluster: (u32, u32, u32),
        smem_bytes: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) {
        let mut attrs = [
            CuLaunchAttribute::cluster_dim(cluster.0, cluster.1, cluster.2),
            CuLaunchAttribute::pdl_enabled(),
        ];
        let cfg = CuLaunchConfig {
            grid_dim_x: grid.0,
            grid_dim_y: grid.1,
            grid_dim_z: grid.2,
            block_dim_x: block.0,
            block_dim_y: block.1,
            block_dim_z: block.2,
            shared_mem_bytes: smem_bytes,
            h_stream: stream,
            attrs: attrs.as_mut_ptr(),
            num_attrs: 2,
        };
        self.check(
            unsafe { (self.launch_kernel_ex)(&cfg, func, params.as_mut_ptr(), null_mut()) },
            "cuLaunchKernelEx(cluster+pdl)",
        );
    }
}

pub struct CublasApi {
    _lib: DynLib,
    pub create_v2: unsafe extern "C" fn(*mut CublasHandle) -> CublasStatus,
    pub destroy_v2: unsafe extern "C" fn(CublasHandle) -> CublasStatus,
    pub set_stream_v2: unsafe extern "C" fn(CublasHandle, CuStream) -> CublasStatus,
    pub set_workspace_v2: unsafe extern "C" fn(CublasHandle, *mut c_void, usize) -> CublasStatus,
    pub gemm_ex: unsafe extern "C" fn(
        CublasHandle,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> CublasStatus,
    pub gemm_strided_batched_ex: unsafe extern "C" fn(
        CublasHandle,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        i64,
        *const c_void,
        c_int,
        c_int,
        i64,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        i64,
        c_int,
        c_int,
        c_int,
    ) -> CublasStatus,
    pub get_status_string: unsafe extern "C" fn(CublasStatus) -> *const c_char,
}

impl CublasApi {
    pub fn load() -> Self {
        let lib = DynLib::open(&[
            "libcublas.so.13",
            "libcublas.so",
            "/usr/local/cuda/lib64/libcublas.so",
        ]);
        unsafe {
            Self {
                create_v2: lib.sym("cublasCreate_v2"),
                destroy_v2: lib.sym("cublasDestroy_v2"),
                set_stream_v2: lib.sym("cublasSetStream_v2"),
                set_workspace_v2: lib.sym("cublasSetWorkspace_v2"),
                gemm_ex: lib.sym("cublasGemmEx"),
                gemm_strided_batched_ex: lib.sym("cublasGemmStridedBatchedEx"),
                get_status_string: lib.sym("cublasGetStatusString"),
                _lib: lib,
            }
        }
    }

    pub fn check(&self, status: CublasStatus, op: &str) {
        if status != CUBLAS_STATUS_SUCCESS {
            let ptr = unsafe { (self.get_status_string)(status) };
            let name = if ptr.is_null() {
                "UNKNOWN"
            } else {
                unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
            };
            panic!("cuBLAS error in {op}: {status} ({name})");
        }
    }
}

pub struct CublasLtApi {
    _lib: DynLib,
    pub create: unsafe extern "C" fn(*mut CublasLtHandle) -> CublasStatus,
    pub destroy: unsafe extern "C" fn(CublasLtHandle) -> CublasStatus,
    pub matmul: unsafe extern "C" fn(
        CublasLtHandle,
        CublasLtMatmulDesc,
        *const c_void,
        *const c_void,
        CublasLtMatrixLayout,
        *const c_void,
        CublasLtMatrixLayout,
        *const c_void,
        *const c_void,
        CublasLtMatrixLayout,
        *mut c_void,
        CublasLtMatrixLayout,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        CuStream,
    ) -> CublasStatus,
    pub matmul_desc_create:
        unsafe extern "C" fn(*mut CublasLtMatmulDesc, c_int, c_int) -> CublasStatus,
    pub matmul_desc_destroy: unsafe extern "C" fn(CublasLtMatmulDesc) -> CublasStatus,
    pub matmul_desc_set_attribute:
        unsafe extern "C" fn(CublasLtMatmulDesc, c_int, *const c_void, usize) -> CublasStatus,
    pub matrix_layout_create:
        unsafe extern "C" fn(*mut CublasLtMatrixLayout, c_int, u64, u64, i64) -> CublasStatus,
    pub matrix_layout_destroy: unsafe extern "C" fn(CublasLtMatrixLayout) -> CublasStatus,
    pub matrix_layout_set_attribute:
        unsafe extern "C" fn(CublasLtMatrixLayout, c_int, *const c_void, usize) -> CublasStatus,
    pub matmul_preference_create:
        unsafe extern "C" fn(*mut CublasLtMatmulPreference) -> CublasStatus,
    pub matmul_preference_destroy:
        unsafe extern "C" fn(CublasLtMatmulPreference) -> CublasStatus,
    pub matmul_preference_set_attribute:
        unsafe extern "C" fn(CublasLtMatmulPreference, c_int, *const c_void, usize) -> CublasStatus,
    pub matmul_algo_get_heuristic: unsafe extern "C" fn(
        CublasLtHandle,
        CublasLtMatmulDesc,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        CublasLtMatmulPreference,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> CublasStatus,
}

impl CublasLtApi {
    pub fn load() -> Self {
        let lib = DynLib::open(&[
            "libcublasLt.so.13",
            "libcublasLt.so",
            "/usr/local/cuda/lib64/libcublasLt.so",
        ]);
        unsafe {
            Self {
                create: lib.sym("cublasLtCreate"),
                destroy: lib.sym("cublasLtDestroy"),
                matmul: lib.sym("cublasLtMatmul"),
                matmul_desc_create: lib.sym("cublasLtMatmulDescCreate"),
                matmul_desc_destroy: lib.sym("cublasLtMatmulDescDestroy"),
                matmul_desc_set_attribute: lib.sym("cublasLtMatmulDescSetAttribute"),
                matrix_layout_create: lib.sym("cublasLtMatrixLayoutCreate"),
                matrix_layout_destroy: lib.sym("cublasLtMatrixLayoutDestroy"),
                matrix_layout_set_attribute: lib.sym("cublasLtMatrixLayoutSetAttribute"),
                matmul_preference_create: lib.sym("cublasLtMatmulPreferenceCreate"),
                matmul_preference_destroy: lib.sym("cublasLtMatmulPreferenceDestroy"),
                matmul_preference_set_attribute: lib.sym("cublasLtMatmulPreferenceSetAttribute"),
                matmul_algo_get_heuristic: lib.sym("cublasLtMatmulAlgoGetHeuristic"),
                _lib: lib,
            }
        }
    }

    pub fn check(&self, status: CublasStatus, op: &str) {
        if status != CUBLAS_STATUS_SUCCESS {
            panic!("cuBLASLt error in {op}: status={status}");
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DeviceInfo {
    pub ordinal: c_int,
    pub cc_major: c_int,
    pub cc_minor: c_int,
    pub sm_count: c_int,
    pub l2_cache_bytes: c_int,
    pub total_mem_bytes: usize,
    pub max_threads_per_block: c_int,
    pub warp_size: c_int,
    pub max_smem_per_sm: c_int,
    pub max_smem_per_block_optin: c_int,
    pub cluster_launch: c_int,
}

pub struct CachedLtPlan {
    pub desc: CublasLtMatmulDesc,
    pub lay_a: CublasLtMatrixLayout,
    pub lay_b: CublasLtMatrixLayout,
    pub lay_c: CublasLtMatrixLayout,
    pub algo: CublasLtMatmulAlgo,
    pub ws_size: usize,
}

pub struct SharedCudaLibs {
    pub cuda: CudaApi,
    pub cublas: CublasApi,
    pub cublaslt: CublasLtApi,
}

unsafe impl Send for SharedCudaLibs {}
unsafe impl Sync for SharedCudaLibs {}

impl SharedCudaLibs {
    pub fn load_and_init() -> Arc<Self> {
        let cuda = CudaApi::load();
        let cublas = CublasApi::load();
        let cublaslt = CublasLtApi::load();
        cuda.check(unsafe { (cuda.init)(0) }, "cuInit");
        Arc::new(Self {
            cuda,
            cublas,
            cublaslt,
        })
    }
}

pub struct CudaRuntime {
    pub libs: Arc<SharedCudaLibs>,
    pub device: CuDevice,
    pub context: CuContext,
    pub info: DeviceInfo,
    pub numa_node: i32,
    pub numa_cpus: Vec<usize>,
    pub pinned_affinity: bool,
    pub cublas_handle: CublasHandle,
    pub cublaslt_handle: CublasLtHandle,
    pub cublas_workspace: CuDevicePtr,
    pub cublas_workspace_bytes: usize,
    pub lt_plans: RefCell<HashMap<(i32, i32, i32, c_int, usize), CachedLtPlan>>,
}

impl Deref for CudaRuntime {
    type Target = SharedCudaLibs;

    fn deref(&self) -> &Self::Target {
        &self.libs
    }
}

impl CudaRuntime {
    pub fn new(device_ordinal: c_int, cublas_workspace_bytes: usize) -> Self {
        let libs = SharedCudaLibs::load_and_init();
        Self::new_with_libs(libs, device_ordinal, 1, true, cublas_workspace_bytes)
    }

    pub fn new_with_libs(
        libs: Arc<SharedCudaLibs>,
        device_ordinal: c_int,
        world_size: usize,
        numa_pin: bool,
        cublas_workspace_bytes: usize,
    ) -> Self {
        let cuda = &libs.cuda;
        let cublas = &libs.cublas;
        let cublaslt = &libs.cublaslt;

        let mut device: CuDevice = 0;
        cuda.check(
            unsafe { (cuda.device_get)(&mut device, device_ordinal) },
            "cuDeviceGet",
        );

        let (numa_node, numa_cpus) = cuda
            .device_pci_bus_id(device)
            .and_then(|pci| discover_numa_for_pci(&pci))
            .unwrap_or_else(|| fallback_numa_cpus(device_ordinal, world_size));
        let pinned_affinity = numa_pin && pin_current_thread(&numa_cpus);

        let attr = |a: c_int| -> c_int {
            let mut val: c_int = 0;
            cuda.check(
                unsafe { (cuda.device_get_attribute)(&mut val, a, device) },
                "cuDeviceGetAttribute",
            );
            val
        };

        let mut total_mem_bytes: usize = 0;
        cuda.check(
            unsafe { (cuda.device_total_mem_v2)(&mut total_mem_bytes, device) },
            "cuDeviceTotalMem_v2",
        );

        let info = DeviceInfo {
            ordinal: device_ordinal,
            cc_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
            cc_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
            sm_count: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
            l2_cache_bytes: attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE),
            total_mem_bytes,
            max_threads_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
            warp_size: attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE),
            max_smem_per_sm: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR),
            max_smem_per_block_optin: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
            cluster_launch: attr(CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH),
        };

        let mut context: CuContext = null_mut();
        cuda.check(
            unsafe { (cuda.device_primary_ctx_retain)(&mut context, device) },
            "cuDevicePrimaryCtxRetain",
        );
        cuda.check(unsafe { (cuda.ctx_set_current)(context) }, "cuCtxSetCurrent");

        let cublas_workspace = if cublas_workspace_bytes > 0 {
            cuda.alloc(cublas_workspace_bytes)
        } else {
            0
        };

        let mut cublas_handle: CublasHandle = null_mut();
        cublas.check(
            unsafe { (cublas.create_v2)(&mut cublas_handle) },
            "cublasCreate_v2",
        );
        if cublas_workspace != 0 {
            cublas.check(
                unsafe {
                    (cublas.set_workspace_v2)(
                        cublas_handle,
                        cublas_workspace as *mut c_void,
                        cublas_workspace_bytes,
                    )
                },
                "cublasSetWorkspace_v2",
            );
        }

        let mut cublaslt_handle: CublasLtHandle = null_mut();
        cublaslt.check(
            unsafe { (cublaslt.create)(&mut cublaslt_handle) },
            "cublasLtCreate",
        );

        Self {
            libs,
            device,
            context,
            info,
            numa_node,
            numa_cpus,
            pinned_affinity,
            cublas_handle,
            cublaslt_handle,
            cublas_workspace,
            cublas_workspace_bytes,
            lt_plans: RefCell::new(HashMap::new()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tune_lt_plan_bf16_rowmajor(
        &self,
        stream: CuStream,
        m: i32,
        n: i32,
        k: i32,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        out_dtype: c_int,
        ws_offset: usize,
        ws_limit: usize,
    ) {
        let key = (m, n, k, out_dtype, ws_limit);
        if self.lt_plans.borrow().contains_key(&key) {
            return;
        }
        let mut desc: CublasLtMatmulDesc = null_mut();
        let mut lay_a: CublasLtMatrixLayout = null_mut();
        let mut lay_b: CublasLtMatrixLayout = null_mut();
        let mut lay_c: CublasLtMatrixLayout = null_mut();
        let mut pref: CublasLtMatmulPreference = null_mut();
        unsafe {
            self.cublaslt.check(
                (self.cublaslt.matmul_desc_create)(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                "matmul_desc_create",
            );
            let op_t = CUBLAS_OP_T;
            let op_n = CUBLAS_OP_N;
            self.cublaslt.check(
                (self.cublaslt.matmul_desc_set_attribute)(
                    desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    &op_t as *const c_int as *const c_void,
                    size_of::<c_int>(),
                ),
                "desc_transa",
            );
            self.cublaslt.check(
                (self.cublaslt.matmul_desc_set_attribute)(
                    desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    &op_n as *const c_int as *const c_void,
                    size_of::<c_int>(),
                ),
                "desc_transb",
            );
            self.cublaslt.check(
                (self.cublaslt.matrix_layout_create)(
                    &mut lay_a,
                    CUDA_R_16BF,
                    k as u64,
                    n as u64,
                    k as i64,
                ),
                "layout_a",
            );
            self.cublaslt.check(
                (self.cublaslt.matrix_layout_create)(
                    &mut lay_b,
                    CUDA_R_16BF,
                    k as u64,
                    m as u64,
                    k as i64,
                ),
                "layout_b",
            );
            self.cublaslt.check(
                (self.cublaslt.matrix_layout_create)(
                    &mut lay_c,
                    out_dtype,
                    n as u64,
                    m as u64,
                    n as i64,
                ),
                "layout_c",
            );
            self.cublaslt.check(
                (self.cublaslt.matmul_preference_create)(&mut pref),
                "pref_create",
            );
            self.cublaslt.check(
                (self.cublaslt.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &ws_limit as *const usize as *const c_void,
                    size_of::<usize>(),
                ),
                "pref_ws",
            );
            let mut results = [CublasLtMatmulHeuristicResult::default(); 32];
            let mut returned: c_int = 0;
            self.cublaslt.check(
                (self.cublaslt.matmul_algo_get_heuristic)(
                    self.cublaslt_handle,
                    desc,
                    lay_a,
                    lay_b,
                    lay_c,
                    lay_c,
                    pref,
                    results.len() as c_int,
                    results.as_mut_ptr(),
                    &mut returned,
                ),
                "algo_heuristic(tune)",
            );
            let _ = (self.cublaslt.matmul_preference_destroy)(pref);
            assert!(returned > 0, "cuBLASLt returned 0 algos for ({m},{n},{k})");

            let ev0 = self.cuda.create_event(CU_EVENT_DEFAULT);
            let ev1 = self.cuda.create_event(CU_EVENT_DEFAULT);
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let ws_ptr = (self.cublas_workspace + ws_offset as u64) as *mut c_void;
            let mut best_ms = f32::INFINITY;
            let mut best_idx = 0usize;

            for idx in 0..(returned as usize) {
                if results[idx].state != CUBLAS_STATUS_SUCCESS {
                    continue;
                }
                let rc = (self.cublaslt.matmul)(
                    self.cublaslt_handle,
                    desc,
                    &alpha as *const f32 as *const c_void,
                    w as *const c_void,
                    lay_a,
                    x as *const c_void,
                    lay_b,
                    &beta as *const f32 as *const c_void,
                    y as *const c_void,
                    lay_c,
                    y as *mut c_void,
                    lay_c,
                    &results[idx].algo,
                    ws_ptr,
                    ws_limit,
                    stream,
                );
                if rc != CUBLAS_STATUS_SUCCESS {
                    continue;
                }
                self.cuda.stream_sync(stream);
                self.cuda.event_record(ev0, stream);
                for _ in 0..6 {
                    let _ = (self.cublaslt.matmul)(
                        self.cublaslt_handle,
                        desc,
                        &alpha as *const f32 as *const c_void,
                        w as *const c_void,
                        lay_a,
                        x as *const c_void,
                        lay_b,
                        &beta as *const f32 as *const c_void,
                        y as *const c_void,
                        lay_c,
                        y as *mut c_void,
                        lay_c,
                        &results[idx].algo,
                        ws_ptr,
                        ws_limit,
                        stream,
                    );
                }
                self.cuda.event_record(ev1, stream);
                self.cuda.event_sync(ev1);
                let ms = self.cuda.event_elapsed_ms(ev0, ev1);
                if ms < best_ms {
                    best_ms = ms;
                    best_idx = idx;
                }
            }

            self.cuda.destroy_event(ev0);
            self.cuda.destroy_event(ev1);
            self.lt_plans.borrow_mut().insert(
                key,
                CachedLtPlan {
                    desc,
                    lay_a,
                    lay_b,
                    lay_c,
                    algo: results[best_idx].algo,
                    ws_size: results[best_idx].workspace_size,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_rowmajor_lt(
        &self,
        stream: CuStream,
        m: i32,
        n: i32,
        k: i32,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        out_dtype: c_int,
        ws_offset: usize,
        ws_limit: usize,
    ) {
        let key = (m, n, k, out_dtype, ws_limit);
        let mut cache = self.lt_plans.borrow_mut();
        if !cache.contains_key(&key) {
            let mut desc: CublasLtMatmulDesc = null_mut();
            let mut lay_a: CublasLtMatrixLayout = null_mut();
            let mut lay_b: CublasLtMatrixLayout = null_mut();
            let mut lay_c: CublasLtMatrixLayout = null_mut();
            let mut pref: CublasLtMatmulPreference = null_mut();
            unsafe {
                self.cublaslt.check(
                    (self.cublaslt.matmul_desc_create)(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                    "matmul_desc_create",
                );
                let op_t = CUBLAS_OP_T;
                let op_n = CUBLAS_OP_N;
                self.cublaslt.check(
                    (self.cublaslt.matmul_desc_set_attribute)(
                        desc,
                        CUBLASLT_MATMUL_DESC_TRANSA,
                        &op_t as *const c_int as *const c_void,
                        size_of::<c_int>(),
                    ),
                    "desc_transa",
                );
                self.cublaslt.check(
                    (self.cublaslt.matmul_desc_set_attribute)(
                        desc,
                        CUBLASLT_MATMUL_DESC_TRANSB,
                        &op_n as *const c_int as *const c_void,
                        size_of::<c_int>(),
                    ),
                    "desc_transb",
                );
                self.cublaslt.check(
                    (self.cublaslt.matrix_layout_create)(
                        &mut lay_a,
                        CUDA_R_16BF,
                        k as u64,
                        n as u64,
                        k as i64,
                    ),
                    "layout_a",
                );
                self.cublaslt.check(
                    (self.cublaslt.matrix_layout_create)(
                        &mut lay_b,
                        CUDA_R_16BF,
                        k as u64,
                        m as u64,
                        k as i64,
                    ),
                    "layout_b",
                );
                self.cublaslt.check(
                    (self.cublaslt.matrix_layout_create)(
                        &mut lay_c,
                        out_dtype,
                        n as u64,
                        m as u64,
                        n as i64,
                    ),
                    "layout_c",
                );
                self.cublaslt.check(
                    (self.cublaslt.matmul_preference_create)(&mut pref),
                    "pref_create",
                );
                self.cublaslt.check(
                    (self.cublaslt.matmul_preference_set_attribute)(
                        pref,
                        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        &ws_limit as *const usize as *const c_void,
                        size_of::<usize>(),
                    ),
                    "pref_ws",
                );
                let mut result = CublasLtMatmulHeuristicResult::default();
                let mut returned: c_int = 0;
                self.cublaslt.check(
                    (self.cublaslt.matmul_algo_get_heuristic)(
                        self.cublaslt_handle,
                        desc,
                        lay_a,
                        lay_b,
                        lay_c,
                        lay_c,
                        pref,
                        1,
                        &mut result,
                        &mut returned,
                    ),
                    "algo_heuristic",
                );
                let _ = (self.cublaslt.matmul_preference_destroy)(pref);
                assert!(returned > 0, "cuBLASLt returned 0 algos for ({m},{n},{k})");
                cache.insert(
                    key,
                    CachedLtPlan {
                        desc,
                        lay_a,
                        lay_b,
                        lay_c,
                        algo: result.algo,
                        ws_size: result.workspace_size,
                    },
                );
            }
        }
        let plan = cache.get(&key).unwrap();
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let ws_ptr = (self.cublas_workspace + ws_offset as u64) as *mut c_void;
        self.cublaslt.check(
            unsafe {
                (self.cublaslt.matmul)(
                    self.cublaslt_handle,
                    plan.desc,
                    &alpha as *const f32 as *const c_void,
                    w as *const c_void,
                    plan.lay_a,
                    x as *const c_void,
                    plan.lay_b,
                    &beta as *const f32 as *const c_void,
                    y as *const c_void,
                    plan.lay_c,
                    y as *mut c_void,
                    plan.lay_c,
                    &plan.algo,
                    ws_ptr,
                    ws_limit,
                    stream,
                )
            },
            "cublasLtMatmul",
        );
    }

    pub fn set_cublas_stream(&self, stream: CuStream) {
        self.cublas.check(
            unsafe { (self.cublas.set_stream_v2)(self.cublas_handle, stream) },
            "cublasSetStream_v2",
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_rowmajor(
        &self,
        stream: CuStream,
        m: i32,
        n: i32,
        k: i32,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        out_dtype: c_int,
        beta: f32,
    ) {
        self.set_cublas_stream(stream);
        let alpha: f32 = 1.0;
        self.cublas.check(
            unsafe {
                (self.cublas.gemm_ex)(
                    self.cublas_handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n,
                    m,
                    k,
                    &alpha as *const f32 as *const c_void,
                    w as *const c_void,
                    CUDA_R_16BF,
                    k,
                    x as *const c_void,
                    CUDA_R_16BF,
                    k,
                    &beta as *const f32 as *const c_void,
                    y as *mut c_void,
                    out_dtype,
                    n,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                )
            },
            "cublasGemmEx",
        );
    }

    pub fn load_module(&self, cubin: &[u8]) -> CudaModule {
        CudaModule::load_cubin(&self.cuda, cubin)
    }

    pub fn compile_and_load_module(
        &self,
        src: &str,
        flags: &[&str],
        force_rebuild: bool,
    ) -> (CudaModule, CubinCompileResult) {
        let dir = default_cubin_cache_dir();
        let res = compile_nvcc_cached(src, &dir, flags, force_rebuild);
        let module = CudaModule::load_cubin(&self.cuda, &res.cubin);
        (module, res)
    }
}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        for (_, p) in self.lt_plans.borrow_mut().drain() {
            unsafe {
                let _ = (self.cublaslt.matrix_layout_destroy)(p.lay_a);
                let _ = (self.cublaslt.matrix_layout_destroy)(p.lay_b);
                let _ = (self.cublaslt.matrix_layout_destroy)(p.lay_c);
                let _ = (self.cublaslt.matmul_desc_destroy)(p.desc);
            }
        }
        if !self.cublaslt_handle.is_null() {
            unsafe {
                let _ = (self.cublaslt.destroy)(self.cublaslt_handle);
            }
            self.cublaslt_handle = null_mut();
        }
        if !self.cublas_handle.is_null() {
            unsafe {
                let _ = (self.cublas.destroy_v2)(self.cublas_handle);
            }
            self.cublas_handle = null_mut();
        }
        if self.cublas_workspace != 0 {
            unsafe {
                let _ = (self.cuda.mem_free_v2)(self.cublas_workspace);
            }
            self.cublas_workspace = 0;
        }
        unsafe {
            let _ = (self.cuda.ctx_set_current)(null_mut());
            let _ = (self.cuda.device_primary_ctx_release_v2)(self.device);
        }
    }
}

pub struct CudaModule {
    pub handle: CuModule,
    module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
}

impl CudaModule {
    pub fn load_cubin(cuda: &CudaApi, cubin: &[u8]) -> Self {
        let mut handle: CuModule = null_mut();
        let mut err_buf = vec![0u8; 4096];
        let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut opt_vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_buf.len() as *mut c_void,
        ];
        let rc = unsafe {
            (cuda.module_load_data_ex)(
                &mut handle,
                cubin.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let log = String::from_utf8_lossy(&err_buf);
            let trimmed = log.trim_end_matches('\0');
            if !trimmed.is_empty() {
                panic!("cuModuleLoadDataEx failed ({rc}): {trimmed}");
            }
            cuda.check(rc, "cuModuleLoadDataEx");
        }
        Self {
            handle,
            module_unload: cuda.module_unload,
            module_get_function: cuda.module_get_function,
        }
    }

    pub fn get_function(&self, cuda: &CudaApi, name: &str) -> CuFunction {
        let cname = CString::new(name).unwrap();
        let mut func: CuFunction = null_mut();
        cuda.check(
            unsafe { (self.module_get_function)(&mut func, self.handle, cname.as_ptr()) },
            name,
        );
        func
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.module_unload)(self.handle);
            }
            self.handle = null_mut();
        }
    }
}

pub fn fnv1a_128(data: &[u8]) -> u128 {
    const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    let mut hash = OFFSET;
    for &b in data {
        hash ^= b as u128;
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

pub fn cubin_cache_key(src: &str, flags: &[&str]) -> u128 {
    let mut buf = Vec::with_capacity(src.len() + 128);
    buf.extend_from_slice(src.as_bytes());
    for f in flags {
        buf.push(0);
        buf.extend_from_slice(f.as_bytes());
    }
    fnv1a_128(&buf)
}

pub fn default_cubin_cache_dir() -> PathBuf {
    if let Some(home) = env::var_os("HOME") {
        return PathBuf::from(home).join(".cache").join("gemma4_rust_cubin");
    }
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("gemma4_rust_cubin");
    }
    PathBuf::from(".cache").join("gemma4_rust_cubin")
}

#[derive(Clone, Debug)]
pub struct CubinCompileResult {
    pub cubin: Vec<u8>,
    pub cache_hit: bool,
    pub cache_path: PathBuf,
    pub elapsed_ms: f64,
}

pub fn compile_nvcc_cached(
    src: &str,
    cache_dir: &Path,
    flags: &[&str],
    force_rebuild: bool,
) -> CubinCompileResult {
    let t0 = Instant::now();
    fs::create_dir_all(cache_dir).unwrap_or_else(|e| {
        panic!("failed to create cubin cache dir {}: {e}", cache_dir.display())
    });
    let hash = cubin_cache_key(src, flags);
    let stem = format!("gemma4_{hash:032x}");
    let cubin_path = cache_dir.join(format!("{stem}.cubin"));

    if force_rebuild {
        let _ = fs::remove_file(&cubin_path);
    }
    if cubin_path.exists() {
        let cubin = fs::read(&cubin_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", cubin_path.display()));
        return CubinCompileResult {
            cubin,
            cache_hit: true,
            cache_path: cubin_path,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let pid = std::process::id();
    let tmp_cu = cache_dir.join(format!("{stem}.{pid}.cu"));
    let tmp_cubin = cache_dir.join(format!("{stem}.{pid}.cubin.tmp"));
    fs::write(&tmp_cu, src)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", tmp_cu.display()));

    let output = Command::new("nvcc")
        .args(flags)
        .arg("-o")
        .arg(&tmp_cubin)
        .arg(&tmp_cu)
        .output()
        .expect("failed to execute nvcc");
    let _ = fs::remove_file(&tmp_cu);

    if !output.status.success() {
        let _ = fs::remove_file(&tmp_cubin);
        panic!(
            "nvcc failed ({}):\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fs::rename(&tmp_cubin, &cubin_path).unwrap_or_else(|e| {
        panic!(
            "failed to move {} -> {}: {e}",
            tmp_cubin.display(),
            cubin_path.display()
        )
    });
    let cubin = fs::read(&cubin_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", cubin_path.display()));
    CubinCompileResult {
        cubin,
        cache_hit: false,
        cache_path: cubin_path,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

pub fn compile_nvcc_default(src: &str, force_rebuild: bool) -> CubinCompileResult {
    let dir = default_cubin_cache_dir();
    compile_nvcc_cached(src, &dir, DEFAULT_NVCC_FLAGS, force_rebuild)
}

pub struct PinnedHostBuf<T: Copy> {
    ptr: *mut c_void,
    len: usize,
    mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    _marker: PhantomData<T>,
}

impl<T: Copy> PinnedHostBuf<T> {
    pub fn new(cuda: &CudaApi, len: usize, flags: c_uint) -> Self {
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("pinned host allocation overflow")
            .max(1);
        let mut ptr: *mut c_void = null_mut();
        cuda.check(
            unsafe { (cuda.mem_host_alloc)(&mut ptr, bytes, flags) },
            "cuMemHostAlloc",
        );
        Self {
            ptr,
            len,
            mem_free_host: cuda.mem_free_host,
            _marker: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }

    pub fn as_void_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr as *const T, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr as *mut T, self.len) }
        }
    }
}

impl<T: Copy> Drop for PinnedHostBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.mem_free_host)(self.ptr);
            }
            self.ptr = null_mut();
        }
    }
}

struct ArenaCursor {
    offset: usize,
}

impl ArenaCursor {
    fn new() -> Self {
        Self { offset: 0 }
    }

    fn alloc(&mut self, bytes: usize) -> usize {
        let start = align_up(self.offset, ALIGN_BYTES);
        self.offset = align_up(
            start.checked_add(bytes).expect("GPU arena offset overflow"),
            ALIGN_BYTES,
        );
        start
    }

    fn total_bytes(&self) -> usize {
        align_up(self.offset, ALIGN_BYTES)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LayerKvLayout {
    pub layer_idx: usize,
    pub is_global: bool,
    pub is_ring_buffer: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub cache_cap: i32,
    pub sliding_window: i32,
    pub k_offset: usize,
    pub v_offset: usize,
    pub k_bytes: usize,
    pub v_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct KvCacheLayout {
    pub max_seq: usize,
    pub sliding_window: usize,
    pub total_bytes: usize,
    pub layers: [LayerKvLayout; NUM_LAYERS],
}

impl KvCacheLayout {
    pub fn compute(max_seq: usize) -> Self {
        assert!(max_seq > 0, "KvCache max_seq must be > 0");
        assert!(
            max_seq <= i32::MAX as usize,
            "KvCache max_seq exceeds i32::MAX"
        );
        let mut cursor = ArenaCursor::new();
        let mut layers = [LayerKvLayout::default(); NUM_LAYERS];

        for (l, slot) in layers.iter_mut().enumerate() {
            let global = is_global_layer(l);
            let (hkv, cap, dim, is_ring, window) = if global {
                (GLOBAL_KV_HEADS, max_seq, GLOBAL_HEAD_DIM, 0i32, 0i32)
            } else {
                (
                    SLIDING_KV_HEADS,
                    SLIDING_WINDOW,
                    SLIDING_HEAD_DIM,
                    1i32,
                    SLIDING_WINDOW as i32,
                )
            };
            let k_bytes = hkv
                .checked_mul(cap)
                .and_then(|v| v.checked_mul(dim))
                .and_then(|v| v.checked_mul(2))
                .expect("KvCache layer byte size overflow");
            let v_bytes = k_bytes;
            let k_offset = cursor.alloc(k_bytes);
            let v_offset = cursor.alloc(v_bytes);
            *slot = LayerKvLayout {
                layer_idx: l,
                is_global: global,
                is_ring_buffer: is_ring,
                num_kv_heads: hkv as i32,
                head_dim: dim as i32,
                cache_cap: cap as i32,
                sliding_window: window,
                k_offset,
                v_offset,
                k_bytes,
                v_bytes,
            };
        }

        Self {
            max_seq,
            sliding_window: SLIDING_WINDOW,
            total_bytes: cursor.total_bytes(),
            layers,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LayerKvCache {
    pub layer_idx: usize,
    pub is_global: bool,
    pub is_ring_buffer: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub cache_cap: i32,
    pub sliding_window: i32,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub k_bytes: usize,
    pub v_bytes: usize,
}

pub struct KvCache {
    pub arena_ptr: CuDevicePtr,
    pub arena_bytes: usize,
    pub max_seq: usize,
    pub sliding_window: usize,
    pub layers: [LayerKvCache; NUM_LAYERS],
    mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
}

impl KvCache {
    pub fn required_bytes(max_seq: usize) -> usize {
        KvCacheLayout::compute(max_seq).total_bytes
    }

    pub fn new(cuda: &CudaApi, max_seq: usize) -> Self {
        let layout = KvCacheLayout::compute(max_seq);
        let arena_ptr = cuda.alloc(layout.total_bytes);
        assert_eq!(
            arena_ptr % ALIGN_BYTES as u64,
            0,
            "KvCache arena base 0x{arena_ptr:x} not {ALIGN_BYTES}B aligned"
        );
        let mut layers = [LayerKvCache::default(); NUM_LAYERS];
        for l in 0..NUM_LAYERS {
            let ll = layout.layers[l];
            layers[l] = LayerKvCache {
                layer_idx: ll.layer_idx,
                is_global: ll.is_global,
                is_ring_buffer: ll.is_ring_buffer,
                num_kv_heads: ll.num_kv_heads,
                head_dim: ll.head_dim,
                cache_cap: ll.cache_cap,
                sliding_window: ll.sliding_window,
                k_cache: arena_ptr + ll.k_offset as u64,
                v_cache: arena_ptr + ll.v_offset as u64,
                k_bytes: ll.k_bytes,
                v_bytes: ll.v_bytes,
            };
        }
        Self {
            arena_ptr,
            arena_bytes: layout.total_bytes,
            max_seq,
            sliding_window: SLIDING_WINDOW,
            layers,
            mem_free_v2: cuda.mem_free_v2,
        }
    }

    pub fn clear_async(&self, cuda: &CudaApi, stream: CuStream) {
        cuda.memset_d8_async(self.arena_ptr, 0, self.arena_bytes, stream);
    }
}

impl Drop for KvCache {
    fn drop(&mut self) {
        if self.arena_ptr != 0 {
            unsafe {
                let _ = (self.mem_free_v2)(self.arena_ptr);
            }
            self.arena_ptr = 0;
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BatchLayerKvCache {
    pub layer_idx: usize,
    pub is_global: bool,
    pub is_ring_buffer: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub cache_cap: i32,
    pub sliding_window: i32,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub k_seq_stride_bytes: usize,
    pub v_seq_stride_bytes: usize,
}

pub struct BatchKvCache {
    pub arena_ptr: CuDevicePtr,
    pub arena_bytes: usize,
    pub max_batch: usize,
    pub max_seq: usize,
    pub layers: [BatchLayerKvCache; NUM_LAYERS],
    mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
}

impl BatchKvCache {
    pub fn new(cuda: &CudaApi, max_batch: usize, max_seq: usize) -> Self {
        assert!(max_batch > 0 && max_seq > 0);
        let mut cursor = ArenaCursor::new();
        let mut k_offs = [0usize; NUM_LAYERS];
        let mut v_offs = [0usize; NUM_LAYERS];
        let mut strides = [0usize; NUM_LAYERS];
        let mut metas = [(false, 0i32, 0i32, 0i32, 0i32, 0i32); NUM_LAYERS];

        for l in 0..NUM_LAYERS {
            let global = is_global_layer(l);
            let (hkv, cap, dim, is_ring, win) = if global {
                (GLOBAL_KV_HEADS, max_seq, GLOBAL_HEAD_DIM, 0i32, 0i32)
            } else {
                (
                    SLIDING_KV_HEADS,
                    SLIDING_WINDOW,
                    SLIDING_HEAD_DIM,
                    1i32,
                    SLIDING_WINDOW as i32,
                )
            };
            let seq_bytes = hkv
                .checked_mul(cap)
                .and_then(|v| v.checked_mul(dim))
                .and_then(|v| v.checked_mul(2))
                .expect("BatchKvCache layer size overflow");
            let total_k = seq_bytes.checked_mul(max_batch).expect("BatchKvCache overflow");
            k_offs[l] = cursor.alloc(total_k);
            v_offs[l] = cursor.alloc(total_k);
            strides[l] = seq_bytes;
            metas[l] = (global, is_ring, hkv as i32, dim as i32, cap as i32, win);
        }

        let total_bytes = cursor.total_bytes();
        let arena_ptr = cuda.alloc(total_bytes);
        assert_eq!(arena_ptr % ALIGN_BYTES as u64, 0);
        let mut layers = [BatchLayerKvCache::default(); NUM_LAYERS];
        for l in 0..NUM_LAYERS {
            let (global, is_ring, hkv, dim, cap, win) = metas[l];
            layers[l] = BatchLayerKvCache {
                layer_idx: l,
                is_global: global,
                is_ring_buffer: is_ring,
                num_kv_heads: hkv,
                head_dim: dim,
                cache_cap: cap,
                sliding_window: win,
                k_cache: arena_ptr + k_offs[l] as u64,
                v_cache: arena_ptr + v_offs[l] as u64,
                k_seq_stride_bytes: strides[l],
                v_seq_stride_bytes: strides[l],
            };
        }

        Self {
            arena_ptr,
            arena_bytes: total_bytes,
            max_batch,
            max_seq,
            layers,
            mem_free_v2: cuda.mem_free_v2,
        }
    }

    pub fn slot_layer_kv_caches(&self, slot: usize) -> [LayerKvCache; NUM_LAYERS] {
        assert!(slot < self.max_batch);
        let mut out = [LayerKvCache::default(); NUM_LAYERS];
        for l in 0..NUM_LAYERS {
            let bl = self.layers[l];
            out[l] = LayerKvCache {
                layer_idx: bl.layer_idx,
                is_global: bl.is_global,
                is_ring_buffer: bl.is_ring_buffer,
                num_kv_heads: bl.num_kv_heads,
                head_dim: bl.head_dim,
                cache_cap: bl.cache_cap,
                sliding_window: bl.sliding_window,
                k_cache: bl.k_cache + (slot * bl.k_seq_stride_bytes) as u64,
                v_cache: bl.v_cache + (slot * bl.v_seq_stride_bytes) as u64,
                k_bytes: bl.k_seq_stride_bytes,
                v_bytes: bl.v_seq_stride_bytes,
            };
        }
        out
    }
}

impl Drop for BatchKvCache {
    fn drop(&mut self) {
        if self.arena_ptr != 0 {
            unsafe {
                let _ = (self.mem_free_v2)(self.arena_ptr);
            }
            self.arena_ptr = 0;
        }
    }
}

pub struct BatchDecodeWorkspace {
    pub arena_ptr: CuDevicePtr,
    pub arena_bytes: usize,
    pub max_batch: usize,
    pub max_output_tokens: usize,
    pub d_residual: CuDevicePtr,
    pub d_x_norm: CuDevicePtr,
    pub d_qkv_raw: CuDevicePtr,
    pub d_q_rot: CuDevicePtr,
    pub d_attn_out: CuDevicePtr,
    pub d_o_proj_out: CuDevicePtr,
    pub d_x_mlp: CuDevicePtr,
    pub d_x_moe: CuDevicePtr,
    pub d_x_router: CuDevicePtr,
    pub d_mlp_gate_up: CuDevicePtr,
    pub d_mlp_mid: CuDevicePtr,
    pub d_mlp_out: CuDevicePtr,
    pub d_attn_partial_o: CuDevicePtr,
    pub d_attn_partial_ml: CuDevicePtr,
    pub d_moe_rtr_logits: CuDevicePtr,
    pub d_moe_done: CuDevicePtr,
    pub d_moe_topk_idx: CuDevicePtr,
    pub d_moe_topk_weights: CuDevicePtr,
    pub d_moe_sorted_tok_slot: CuDevicePtr,
    pub d_moe_sorted_weight: CuDevicePtr,
    pub d_moe_tile_expert: CuDevicePtr,
    pub d_moe_tile_m_start: CuDevicePtr,
    pub d_moe_tile_m_count: CuDevicePtr,
    pub d_moe_total_tiles: CuDevicePtr,
    pub d_moe_h_sorted: CuDevicePtr,
    pub d_moe_y_tok_slot: CuDevicePtr,
    pub d_moe_out: CuDevicePtr,
    pub d_logits: CuDevicePtr,
    pub d_lm_blk_val: CuDevicePtr,
    pub d_lm_blk_idx: CuDevicePtr,
    pub d_lm_retire_cnt: CuDevicePtr,
    pub d_token_ids: CuDevicePtr,
    pub d_out_tokens: CuDevicePtr,
    pub d_stop_flags: CuDevicePtr,
    pub d_pos: CuDevicePtr,
    pub d_kv_len: CuDevicePtr,
    pub d_step: CuDevicePtr,
    mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
}

impl BatchDecodeWorkspace {
    pub fn new(cuda: &CudaApi, max_batch: usize, max_output_tokens: usize) -> Self {
        assert!(max_batch > 0 && max_output_tokens > 0);
        let mut c = ArenaCursor::new();
        let off_residual = c.alloc(max_batch * HIDDEN_SIZE * 2);
        let off_x_norm = c.alloc(max_batch * HIDDEN_SIZE * 2);
        let off_qkv_raw = c.alloc(max_batch * (GLOBAL_Q_DIM + GLOBAL_KV_DIM) * 2);
        let off_q_rot = c.alloc(max_batch * GLOBAL_Q_DIM * 2);
        let off_attn_out = c.alloc(max_batch * GLOBAL_Q_DIM * 2);
        let off_o_proj_out = c.alloc(max_batch * HIDDEN_SIZE * 2);
        let off_x_mlp = c.alloc(max_batch * HIDDEN_SIZE * 2);
        let off_x_moe = c.alloc(max_batch * HIDDEN_SIZE * 2);
        let off_x_router = c.alloc(max_batch * HIDDEN_SIZE * 2);
        let off_mlp_gate_up = c.alloc(max_batch * (2 * DENSE_INTERMEDIATE_SIZE) * 2);
        let off_mlp_mid = c.alloc(max_batch * DENSE_INTERMEDIATE_SIZE * 2);
        let off_mlp_out = c.alloc(max_batch * HIDDEN_SIZE * 2);

        let split_slots = (max_batch * 2).max(64);
        let off_attn_partial_o = c.alloc(split_slots * NUM_Q_HEADS * GLOBAL_HEAD_DIM * 4);
        let off_attn_partial_ml = c.alloc(split_slots * NUM_Q_HEADS * 8);

        let total_pairs = max_batch * TOP_K_EXPERTS;
        let max_tiles = total_pairs + NUM_EXPERTS;
        let off_moe_rtr_logits = c.alloc(max_batch * NUM_EXPERTS * 4);
        let off_moe_done = c.alloc(4);
        let off_moe_topk_idx = c.alloc(total_pairs * 4);
        let off_moe_topk_weights = c.alloc(total_pairs * 4);
        let off_moe_sorted_tok_slot = c.alloc(total_pairs * 4);
        let off_moe_sorted_weight = c.alloc(total_pairs * 4);
        let off_moe_tile_expert = c.alloc(max_tiles * 4);
        let off_moe_tile_m_start = c.alloc(max_tiles * 4);
        let off_moe_tile_m_count = c.alloc(max_tiles * 4);
        let off_moe_total_tiles = c.alloc(4);
        let off_moe_h_sorted = c.alloc(total_pairs * MOE_INTERMEDIATE_SIZE * 2);
        let off_moe_y_tok_slot = c.alloc(total_pairs * HIDDEN_SIZE * 2);
        let off_moe_out = c.alloc(max_batch * HIDDEN_SIZE * 2);

        let off_logits = c.alloc(max_batch * VOCAB_SIZE * 4);
        let lm_blk_slots = max_batch.max(128);
        let off_lm_blk_val = c.alloc(lm_blk_slots * 4);
        let off_lm_blk_idx = c.alloc(lm_blk_slots * 4);
        let off_lm_retire_cnt = c.alloc(4);

        let off_token_ids = c.alloc(max_batch * 4);
        let off_out_tokens = c.alloc(max_batch * max_output_tokens * 4);
        let off_stop_flags = c.alloc(max_batch * 4);
        let off_pos = c.alloc(4);
        let off_kv_len = c.alloc(4);
        let off_step = c.alloc(4);

        let total_bytes = c.total_bytes();
        let base = cuda.alloc(total_bytes);
        assert_eq!(base % ALIGN_BYTES as u64, 0);
        cuda.memset_d8(base, 0, total_bytes);

        Self {
            arena_ptr: base,
            arena_bytes: total_bytes,
            max_batch,
            max_output_tokens,
            d_residual: base + off_residual as u64,
            d_x_norm: base + off_x_norm as u64,
            d_qkv_raw: base + off_qkv_raw as u64,
            d_q_rot: base + off_q_rot as u64,
            d_attn_out: base + off_attn_out as u64,
            d_o_proj_out: base + off_o_proj_out as u64,
            d_x_mlp: base + off_x_mlp as u64,
            d_x_moe: base + off_x_moe as u64,
            d_x_router: base + off_x_router as u64,
            d_mlp_gate_up: base + off_mlp_gate_up as u64,
            d_mlp_mid: base + off_mlp_mid as u64,
            d_mlp_out: base + off_mlp_out as u64,
            d_attn_partial_o: base + off_attn_partial_o as u64,
            d_attn_partial_ml: base + off_attn_partial_ml as u64,
            d_moe_rtr_logits: base + off_moe_rtr_logits as u64,
            d_moe_done: base + off_moe_done as u64,
            d_moe_topk_idx: base + off_moe_topk_idx as u64,
            d_moe_topk_weights: base + off_moe_topk_weights as u64,
            d_moe_sorted_tok_slot: base + off_moe_sorted_tok_slot as u64,
            d_moe_sorted_weight: base + off_moe_sorted_weight as u64,
            d_moe_tile_expert: base + off_moe_tile_expert as u64,
            d_moe_tile_m_start: base + off_moe_tile_m_start as u64,
            d_moe_tile_m_count: base + off_moe_tile_m_count as u64,
            d_moe_total_tiles: base + off_moe_total_tiles as u64,
            d_moe_h_sorted: base + off_moe_h_sorted as u64,
            d_moe_y_tok_slot: base + off_moe_y_tok_slot as u64,
            d_moe_out: base + off_moe_out as u64,
            d_logits: base + off_logits as u64,
            d_lm_blk_val: base + off_lm_blk_val as u64,
            d_lm_blk_idx: base + off_lm_blk_idx as u64,
            d_lm_retire_cnt: base + off_lm_retire_cnt as u64,
            d_token_ids: base + off_token_ids as u64,
            d_out_tokens: base + off_out_tokens as u64,
            d_stop_flags: base + off_stop_flags as u64,
            d_pos: base + off_pos as u64,
            d_kv_len: base + off_kv_len as u64,
            d_step: base + off_step as u64,
            mem_free_v2: cuda.mem_free_v2,
        }
    }

    pub fn reset_control_state_async(
        &self,
        cuda: &CudaApi,
        stream: CuStream,
        batch_size: usize,
        pos: i32,
        kv_len: i32,
    ) {
        cuda.memset_d32_async(self.d_pos, pos as u32, 1, stream);
        cuda.memset_d32_async(self.d_kv_len, kv_len as u32, 1, stream);
        cuda.memset_d32_async(self.d_step, 0, 1, stream);
        cuda.memset_d32_async(self.d_stop_flags, 0, batch_size, stream);
        cuda.memset_d32_async(self.d_moe_done, 0, 1, stream);
        cuda.memset_d32_async(self.d_lm_retire_cnt, 0, 1, stream);
    }
}

impl Drop for BatchDecodeWorkspace {
    fn drop(&mut self) {
        if self.arena_ptr != 0 {
            unsafe {
                let _ = (self.mem_free_v2)(self.arena_ptr);
            }
            self.arena_ptr = 0;
        }
    }
}

pub fn build_rope_inv_freq(head_dim: usize, rope_theta: f64, rotary_pairs: usize) -> Vec<f32> {
    let half_dim = head_dim / 2;
    let mut out = vec![0.0f32; half_dim];
    for (j, slot) in out.iter_mut().enumerate().take(rotary_pairs.min(half_dim)) {
        let exponent = (2 * j) as f64 / head_dim as f64;
        *slot = (1.0f64 / rope_theta.powf(exponent)) as f32;
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct DecodeWorkspaceConfig {
    pub max_output_tokens: usize,
    pub splitkv_max_splits: usize,
    pub gemv_splitk_max: usize,
}

impl Default for DecodeWorkspaceConfig {
    fn default() -> Self {
        Self {
            max_output_tokens: 4096,
            splitkv_max_splits: SPLIT_KV_MAX_SPLITS,
            gemv_splitk_max: 8,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DecodeWorkspaceLayout {
    pub total_bytes: usize,
    pub max_output_tokens: usize,
    pub splitkv_max_splits: usize,
    pub splitkv_workspace_bytes: usize,
    pub gemv_splitk_max: usize,
    pub off_residual: usize,
    pub off_x_norm: usize,
    pub off_q_raw: usize,
    pub off_k_raw: usize,
    pub off_v_raw: usize,
    pub off_q_rot: usize,
    pub off_attn_out: usize,
    pub off_o_proj_out: usize,
    pub off_x_mlp: usize,
    pub off_x_moe: usize,
    pub off_x_router: usize,
    pub off_mlp_mid: usize,
    pub off_mlp_out: usize,
    pub off_splitkv_workspace: usize,
    pub off_gemv_splitk_partials: usize,
    pub off_gemv_splitk_counters: usize,
    pub off_router_logits: usize,
    pub off_router_done: usize,
    pub off_moe_topk_idx: usize,
    pub off_moe_topk_weights: usize,
    pub off_moe_mid: usize,
    pub off_moe_out: usize,
    pub off_logits: usize,
    pub off_lm_blk_max_val: usize,
    pub off_lm_blk_max_idx: usize,
    pub off_lm_retire_cnt: usize,
    pub off_lm_max_val: usize,
    pub off_sample_scratch: usize,
    pub off_inv_freq_sliding: usize,
    pub off_inv_freq_global: usize,
    pub off_layer_scalars_bf16: usize,
    pub off_token_id: usize,
    pub off_pos: usize,
    pub off_kv_len: usize,
    pub off_step: usize,
    pub off_out_tokens: usize,
    pub off_stop_flag: usize,
    pub off_rng_step: usize,
}

impl DecodeWorkspaceLayout {
    pub fn compute(config: DecodeWorkspaceConfig) -> Self {
        assert!(
            config.max_output_tokens > 0,
            "max_output_tokens must be > 0"
        );
        assert!(
            config.splitkv_max_splits > 0 && config.splitkv_max_splits <= SPLIT_KV_MAX_SPLITS,
            "splitkv_max_splits must be in 1..={SPLIT_KV_MAX_SPLITS}"
        );
        assert!(config.gemv_splitk_max > 0, "gemv_splitk_max must be > 0");

        let splitkv_partial_o = NUM_Q_HEADS * config.splitkv_max_splits * GLOBAL_HEAD_DIM * 4;
        let splitkv_partial_ml = NUM_Q_HEADS * config.splitkv_max_splits * 8;
        let splitkv_workspace_bytes = splitkv_partial_o + splitkv_partial_ml;

        let mut c = ArenaCursor::new();
        let off_residual = c.alloc(HIDDEN_SIZE * 2);
        let off_x_norm = c.alloc(HIDDEN_SIZE * 2);
        let off_q_raw = c.alloc((GLOBAL_Q_DIM + GLOBAL_KV_DIM) * 2);
        let off_k_raw = off_q_raw + SLIDING_Q_DIM * 2;
        let off_v_raw = off_q_raw + (SLIDING_Q_DIM + SLIDING_KV_DIM) * 2;
        let off_q_rot = c.alloc(GLOBAL_Q_DIM * 2);
        let off_attn_out = c.alloc(GLOBAL_Q_DIM * 2);
        let off_o_proj_out = c.alloc(HIDDEN_SIZE * 2);
        let off_x_mlp = c.alloc(HIDDEN_SIZE * 2);
        let off_x_moe = c.alloc(HIDDEN_SIZE * 2);
        let off_x_router = c.alloc(HIDDEN_SIZE * 2);
        let off_mlp_mid = c.alloc(DENSE_INTERMEDIATE_SIZE * 2);
        let off_mlp_out = c.alloc(HIDDEN_SIZE * 2);

        let off_splitkv_workspace = c.alloc(splitkv_workspace_bytes);
        let off_gemv_splitk_partials = c.alloc(config.gemv_splitk_max * HIDDEN_SIZE * 4);
        let off_gemv_splitk_counters = c.alloc(256 * 4);

        let off_router_logits = c.alloc(NUM_EXPERTS * 4);
        let off_router_done = c.alloc(4);
        let off_moe_topk_idx = c.alloc(TOP_K_EXPERTS * 4);
        let off_moe_topk_weights = c.alloc(TOP_K_EXPERTS * 4);
        let off_moe_mid = c.alloc(TOP_K_EXPERTS * MOE_INTERMEDIATE_SIZE * 2);
        let off_moe_out = c.alloc(HIDDEN_SIZE * 2);

        let off_logits = c.alloc(VOCAB_SIZE * 4);
        let off_lm_blk_max_val = c.alloc(LM_HEAD_BLOCKS * 4);
        let off_lm_blk_max_idx = c.alloc(LM_HEAD_BLOCKS * 4);
        let off_lm_retire_cnt = c.alloc(4);
        let off_lm_max_val = c.alloc(4);
        let off_sample_scratch = c.alloc(SAMPLE_SCRATCH_BYTES);

        let off_inv_freq_sliding = c.alloc((SLIDING_HEAD_DIM / 2) * 4);
        let off_inv_freq_global = c.alloc((GLOBAL_HEAD_DIM / 2) * 4);
        let off_layer_scalars_bf16 = c.alloc(NUM_LAYERS * 2);

        let off_token_id = c.alloc(4);
        let off_pos = c.alloc(4);
        let off_kv_len = c.alloc(4);
        let off_step = c.alloc(4);
        let off_out_tokens = c.alloc(config.max_output_tokens * 4);
        let off_stop_flag = c.alloc(4);
        let off_rng_step = c.alloc(8);

        Self {
            total_bytes: c.total_bytes(),
            max_output_tokens: config.max_output_tokens,
            splitkv_max_splits: config.splitkv_max_splits,
            splitkv_workspace_bytes,
            gemv_splitk_max: config.gemv_splitk_max,
            off_residual,
            off_x_norm,
            off_q_raw,
            off_k_raw,
            off_v_raw,
            off_q_rot,
            off_attn_out,
            off_o_proj_out,
            off_x_mlp,
            off_x_moe,
            off_x_router,
            off_mlp_mid,
            off_mlp_out,
            off_splitkv_workspace,
            off_gemv_splitk_partials,
            off_gemv_splitk_counters,
            off_router_logits,
            off_router_done,
            off_moe_topk_idx,
            off_moe_topk_weights,
            off_moe_mid,
            off_moe_out,
            off_logits,
            off_lm_blk_max_val,
            off_lm_blk_max_idx,
            off_lm_retire_cnt,
            off_lm_max_val,
            off_sample_scratch,
            off_inv_freq_sliding,
            off_inv_freq_global,
            off_layer_scalars_bf16,
            off_token_id,
            off_pos,
            off_kv_len,
            off_step,
            off_out_tokens,
            off_stop_flag,
            off_rng_step,
        }
    }
}

pub struct DecodeWorkspace {
    pub arena_ptr: CuDevicePtr,
    pub arena_bytes: usize,
    pub max_output_tokens: usize,
    pub splitkv_max_splits: usize,
    pub splitkv_workspace_bytes: usize,
    pub gemv_splitk_max: usize,
    pub d_residual: CuDevicePtr,
    pub d_x_norm: CuDevicePtr,
    pub d_q_raw: CuDevicePtr,
    pub d_k_raw: CuDevicePtr,
    pub d_v_raw: CuDevicePtr,
    pub d_q_rot: CuDevicePtr,
    pub d_attn_out: CuDevicePtr,
    pub d_o_proj_out: CuDevicePtr,
    pub d_x_mlp: CuDevicePtr,
    pub d_x_moe: CuDevicePtr,
    pub d_x_router: CuDevicePtr,
    pub d_mlp_mid: CuDevicePtr,
    pub d_mlp_out: CuDevicePtr,
    pub d_splitkv_workspace: CuDevicePtr,
    pub d_gemv_splitk_partials: CuDevicePtr,
    pub d_gemv_splitk_counters: CuDevicePtr,
    pub d_router_logits: CuDevicePtr,
    pub d_router_done: CuDevicePtr,
    pub d_moe_topk_idx: CuDevicePtr,
    pub d_moe_topk_weights: CuDevicePtr,
    pub d_moe_mid: CuDevicePtr,
    pub d_moe_out: CuDevicePtr,
    pub d_logits: CuDevicePtr,
    pub d_lm_blk_max_val: CuDevicePtr,
    pub d_lm_blk_max_idx: CuDevicePtr,
    pub d_lm_retire_cnt: CuDevicePtr,
    pub d_lm_max_val: CuDevicePtr,
    pub d_sample_scratch: CuDevicePtr,
    pub d_inv_freq_sliding: CuDevicePtr,
    pub d_inv_freq_global: CuDevicePtr,
    pub d_layer_scalars_bf16: CuDevicePtr,
    pub d_token_id: CuDevicePtr,
    pub d_pos: CuDevicePtr,
    pub d_kv_len: CuDevicePtr,
    pub d_step: CuDevicePtr,
    pub d_out_tokens: CuDevicePtr,
    pub d_stop_flag: CuDevicePtr,
    pub d_rng_step: CuDevicePtr,
    mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
}

impl DecodeWorkspace {
    pub fn new(cuda: &CudaApi, config: DecodeWorkspaceConfig) -> Self {
        let l = DecodeWorkspaceLayout::compute(config);
        let base = cuda.alloc(l.total_bytes);
        assert_eq!(
            base % ALIGN_BYTES as u64,
            0,
            "DecodeWorkspace arena base 0x{base:x} not {ALIGN_BYTES}B aligned"
        );
        cuda.memset_d8(base, 0, l.total_bytes);

        let inv_sliding = build_rope_inv_freq(
            SLIDING_HEAD_DIM,
            SLIDING_ROPE_THETA as f64,
            SLIDING_ROTARY_PAIRS,
        );
        let inv_global = build_rope_inv_freq(
            GLOBAL_HEAD_DIM,
            GLOBAL_ROPE_THETA as f64,
            GLOBAL_ROTARY_PAIRS,
        );
        let d_inv_freq_sliding = base + l.off_inv_freq_sliding as u64;
        let d_inv_freq_global = base + l.off_inv_freq_global as u64;
        cuda.memcpy_htod(d_inv_freq_sliding, &inv_sliding);
        cuda.memcpy_htod(d_inv_freq_global, &inv_global);

        Self {
            arena_ptr: base,
            arena_bytes: l.total_bytes,
            max_output_tokens: l.max_output_tokens,
            splitkv_max_splits: l.splitkv_max_splits,
            splitkv_workspace_bytes: l.splitkv_workspace_bytes,
            gemv_splitk_max: l.gemv_splitk_max,
            d_residual: base + l.off_residual as u64,
            d_x_norm: base + l.off_x_norm as u64,
            d_q_raw: base + l.off_q_raw as u64,
            d_k_raw: base + l.off_k_raw as u64,
            d_v_raw: base + l.off_v_raw as u64,
            d_q_rot: base + l.off_q_rot as u64,
            d_attn_out: base + l.off_attn_out as u64,
            d_o_proj_out: base + l.off_o_proj_out as u64,
            d_x_mlp: base + l.off_x_mlp as u64,
            d_x_moe: base + l.off_x_moe as u64,
            d_x_router: base + l.off_x_router as u64,
            d_mlp_mid: base + l.off_mlp_mid as u64,
            d_mlp_out: base + l.off_mlp_out as u64,
            d_splitkv_workspace: base + l.off_splitkv_workspace as u64,
            d_gemv_splitk_partials: base + l.off_gemv_splitk_partials as u64,
            d_gemv_splitk_counters: base + l.off_gemv_splitk_counters as u64,
            d_router_logits: base + l.off_router_logits as u64,
            d_router_done: base + l.off_router_done as u64,
            d_moe_topk_idx: base + l.off_moe_topk_idx as u64,
            d_moe_topk_weights: base + l.off_moe_topk_weights as u64,
            d_moe_mid: base + l.off_moe_mid as u64,
            d_moe_out: base + l.off_moe_out as u64,
            d_logits: base + l.off_logits as u64,
            d_lm_blk_max_val: base + l.off_lm_blk_max_val as u64,
            d_lm_blk_max_idx: base + l.off_lm_blk_max_idx as u64,
            d_lm_retire_cnt: base + l.off_lm_retire_cnt as u64,
            d_lm_max_val: base + l.off_lm_max_val as u64,
            d_sample_scratch: base + l.off_sample_scratch as u64,
            d_inv_freq_sliding,
            d_inv_freq_global,
            d_layer_scalars_bf16: base + l.off_layer_scalars_bf16 as u64,
            d_token_id: base + l.off_token_id as u64,
            d_pos: base + l.off_pos as u64,
            d_kv_len: base + l.off_kv_len as u64,
            d_step: base + l.off_step as u64,
            d_out_tokens: base + l.off_out_tokens as u64,
            d_stop_flag: base + l.off_stop_flag as u64,
            d_rng_step: base + l.off_rng_step as u64,
            mem_free_v2: cuda.mem_free_v2,
        }
    }

    pub fn upload_layer_scalars(&self, cuda: &CudaApi, scalars_bf16: &[u16; NUM_LAYERS]) {
        cuda.memcpy_htod(self.d_layer_scalars_bf16, scalars_bf16);
    }

    pub fn layer_scalar_ptr(&self, layer_idx: usize) -> CuDevicePtr {
        assert!(layer_idx < NUM_LAYERS, "layer_idx out of range: {layer_idx}");
        self.d_layer_scalars_bf16 + (layer_idx * 2) as u64
    }

    pub fn reset_control_state_async(
        &self,
        cuda: &CudaApi,
        stream: CuStream,
        token_id: i32,
        pos: i32,
        kv_len: i32,
        rng_step: u64,
    ) {
        cuda.memset_d32_async(self.d_token_id, token_id as u32, 1, stream);
        cuda.memset_d32_async(self.d_pos, pos as u32, 1, stream);
        cuda.memset_d32_async(self.d_kv_len, kv_len as u32, 1, stream);
        cuda.memset_d32_async(self.d_step, 0, 1, stream);
        cuda.memset_d32_async(self.d_stop_flag, 0, 1, stream);
        cuda.memset_d32_async(self.d_rng_step, (rng_step & 0xffff_ffff) as u32, 1, stream);
        cuda.memset_d32_async(self.d_rng_step + 4, (rng_step >> 32) as u32, 1, stream);
        cuda.memset_d32_async(self.d_router_done, 0, 1, stream);
        cuda.memset_d32_async(self.d_lm_retire_cnt, 0, 1, stream);
        cuda.memset_d32_async(self.d_gemv_splitk_counters, 0, 256, stream);
        cuda.memset_d8_async(self.d_sample_scratch, 0, SAMPLE_SCRATCH_BYTES, stream);
    }
}

impl Drop for DecodeWorkspace {
    fn drop(&mut self) {
        if self.arena_ptr != 0 {
            unsafe {
                let _ = (self.mem_free_v2)(self.arena_ptr);
            }
            self.arena_ptr = 0;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrefillWorkspaceLayout {
    pub total_bytes: usize,
    pub max_tokens: usize,
    pub off_residual: usize,
    pub off_x_norm: usize,
    pub off_q_raw: usize,
    pub off_q_rot: usize,
    pub off_k_prefill_hnd: usize,
    pub off_v_prefill_hnd: usize,
    pub off_attn_out: usize,
    pub off_o_proj_out: usize,
    pub off_x_mlp: usize,
    pub off_x_moe: usize,
    pub off_x_router: usize,
    pub off_mlp_gate_up: usize,
    pub off_mlp_mid: usize,
    pub off_mlp_out: usize,
    pub off_router_logits: usize,
    pub off_moe_topk_idx: usize,
    pub off_moe_topk_weights: usize,
    pub off_moe_mid: usize,
    pub off_moe_y_tok_slot: usize,
    pub off_moe_sorted_tok_slot: usize,
    pub off_moe_tile_expert: usize,
    pub off_moe_tile_m_start: usize,
    pub off_moe_tile_m_count: usize,
    pub off_moe_total_tiles: usize,
    pub off_moe_counts: usize,
    pub off_moe_cursor: usize,
}

impl PrefillWorkspaceLayout {
    pub fn compute(max_tokens: usize) -> Self {
        assert!(max_tokens > 0, "PrefillWorkspace max_tokens must be > 0");
        let total_pairs = max_tokens
            .checked_mul(TOP_K_EXPERTS)
            .expect("prefill pair count overflow");
        let max_tiles = (total_pairs + 31) / 32 + NUM_EXPERTS;

        let mut c = ArenaCursor::new();
        let off_residual = c.alloc(max_tokens * HIDDEN_SIZE * 2);
        let off_x_norm = c.alloc(max_tokens * HIDDEN_SIZE * 2);
        let q_raw_bytes = max_tokens * (GLOBAL_Q_DIM + GLOBAL_KV_DIM) * 2;
        let off_q_raw = c.alloc(q_raw_bytes);
        let off_mlp_gate_up = off_q_raw;
        let off_mlp_mid = off_q_raw + align_up(max_tokens * (2 * DENSE_INTERMEDIATE_SIZE) * 2, ALIGN_BYTES);
        assert!(
            (off_mlp_mid - off_q_raw) + max_tokens * DENSE_INTERMEDIATE_SIZE * 2 <= q_raw_bytes
        );
        let off_q_rot = c.alloc(max_tokens * GLOBAL_Q_DIM * 2);
        let off_k_prefill_hnd =
            c.alloc(SLIDING_KV_HEADS * (max_tokens + SLIDING_WINDOW) * SLIDING_HEAD_DIM * 2);
        let off_v_prefill_hnd =
            c.alloc(SLIDING_KV_HEADS * (max_tokens + SLIDING_WINDOW) * SLIDING_HEAD_DIM * 2);
        let off_attn_out = c.alloc(max_tokens * GLOBAL_Q_DIM * 2);
        let off_o_proj_out = c.alloc(max_tokens * HIDDEN_SIZE * 2);
        let off_x_mlp = c.alloc(max_tokens * HIDDEN_SIZE * 2);
        let off_x_moe = c.alloc(max_tokens * HIDDEN_SIZE * 2);
        let off_x_router = c.alloc(max_tokens * HIDDEN_SIZE * 2);
        let off_mlp_out = c.alloc(max_tokens * HIDDEN_SIZE * 2);
        let off_router_logits = c.alloc(max_tokens * NUM_EXPERTS * 4);
        let off_moe_topk_idx = c.alloc(total_pairs * 4);
        let off_moe_topk_weights = c.alloc(total_pairs * 4);
        let off_moe_mid = c.alloc(total_pairs * MOE_INTERMEDIATE_SIZE * 2);
        let off_moe_y_tok_slot = c.alloc(total_pairs * HIDDEN_SIZE * 2);
        let off_moe_sorted_tok_slot = c.alloc(total_pairs * 4);
        let off_moe_tile_expert = c.alloc(max_tiles * 4);
        let off_moe_tile_m_start = c.alloc(max_tiles * 4);
        let off_moe_tile_m_count = c.alloc(max_tiles * 4);
        let off_moe_total_tiles = c.alloc(4);
        let off_moe_counts = c.alloc(NUM_EXPERTS * 4);
        let off_moe_cursor = c.alloc(NUM_EXPERTS * 4);

        Self {
            total_bytes: c.total_bytes(),
            max_tokens,
            off_residual,
            off_x_norm,
            off_q_raw,
            off_q_rot,
            off_k_prefill_hnd,
            off_v_prefill_hnd,
            off_attn_out,
            off_o_proj_out,
            off_x_mlp,
            off_x_moe,
            off_x_router,
            off_mlp_gate_up,
            off_mlp_mid,
            off_mlp_out,
            off_router_logits,
            off_moe_topk_idx,
            off_moe_topk_weights,
            off_moe_mid,
            off_moe_y_tok_slot,
            off_moe_sorted_tok_slot,
            off_moe_tile_expert,
            off_moe_tile_m_start,
            off_moe_tile_m_count,
            off_moe_total_tiles,
            off_moe_counts,
            off_moe_cursor,
        }
    }
}

pub struct PrefillWorkspace {
    pub arena_ptr: CuDevicePtr,
    pub arena_bytes: usize,
    pub max_tokens: usize,
    pub d_residual: CuDevicePtr,
    pub d_x_norm: CuDevicePtr,
    pub d_q_raw: CuDevicePtr,
    pub d_q_rot: CuDevicePtr,
    pub d_k_prefill_hnd: CuDevicePtr,
    pub d_v_prefill_hnd: CuDevicePtr,
    pub d_attn_out: CuDevicePtr,
    pub d_o_proj_out: CuDevicePtr,
    pub d_x_mlp: CuDevicePtr,
    pub d_x_moe: CuDevicePtr,
    pub d_x_router: CuDevicePtr,
    pub d_mlp_gate_up: CuDevicePtr,
    pub d_mlp_mid: CuDevicePtr,
    pub d_mlp_out: CuDevicePtr,
    pub d_router_logits: CuDevicePtr,
    pub d_moe_topk_idx: CuDevicePtr,
    pub d_moe_topk_weights: CuDevicePtr,
    pub d_moe_mid: CuDevicePtr,
    pub d_moe_y_tok_slot: CuDevicePtr,
    pub d_moe_sorted_tok_slot: CuDevicePtr,
    pub d_moe_tile_expert: CuDevicePtr,
    pub d_moe_tile_m_start: CuDevicePtr,
    pub d_moe_tile_m_count: CuDevicePtr,
    pub d_moe_total_tiles: CuDevicePtr,
    pub d_moe_counts: CuDevicePtr,
    pub d_moe_cursor: CuDevicePtr,
    mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
}

impl PrefillWorkspace {
    pub fn new(cuda: &CudaApi, max_tokens: usize) -> Self {
        let l = PrefillWorkspaceLayout::compute(max_tokens);
        let base = cuda.alloc(l.total_bytes);
        assert_eq!(
            base % ALIGN_BYTES as u64,
            0,
            "PrefillWorkspace arena base 0x{base:x} not {ALIGN_BYTES}B aligned"
        );
        let zeros = [0i32; NUM_EXPERTS];
        cuda.memcpy_htod(base + l.off_moe_counts as u64, &zeros);
        Self {
            arena_ptr: base,
            arena_bytes: l.total_bytes,
            max_tokens,
            d_residual: base + l.off_residual as u64,
            d_x_norm: base + l.off_x_norm as u64,
            d_q_raw: base + l.off_q_raw as u64,
            d_q_rot: base + l.off_q_rot as u64,
            d_k_prefill_hnd: base + l.off_k_prefill_hnd as u64,
            d_v_prefill_hnd: base + l.off_v_prefill_hnd as u64,
            d_attn_out: base + l.off_attn_out as u64,
            d_o_proj_out: base + l.off_o_proj_out as u64,
            d_x_mlp: base + l.off_x_mlp as u64,
            d_x_moe: base + l.off_x_moe as u64,
            d_x_router: base + l.off_x_router as u64,
            d_mlp_gate_up: base + l.off_mlp_gate_up as u64,
            d_mlp_mid: base + l.off_mlp_mid as u64,
            d_mlp_out: base + l.off_mlp_out as u64,
            d_router_logits: base + l.off_router_logits as u64,
            d_moe_topk_idx: base + l.off_moe_topk_idx as u64,
            d_moe_topk_weights: base + l.off_moe_topk_weights as u64,
            d_moe_mid: base + l.off_moe_mid as u64,
            d_moe_y_tok_slot: base + l.off_moe_y_tok_slot as u64,
            d_moe_sorted_tok_slot: base + l.off_moe_sorted_tok_slot as u64,
            d_moe_tile_expert: base + l.off_moe_tile_expert as u64,
            d_moe_tile_m_start: base + l.off_moe_tile_m_start as u64,
            d_moe_tile_m_count: base + l.off_moe_tile_m_count as u64,
            d_moe_total_tiles: base + l.off_moe_total_tiles as u64,
            d_moe_counts: base + l.off_moe_counts as u64,
            d_moe_cursor: base + l.off_moe_cursor as u64,
            mem_free_v2: cuda.mem_free_v2,
        }
    }
}

impl Drop for PrefillWorkspace {
    fn drop(&mut self) {
        if self.arena_ptr != 0 {
            unsafe {
                let _ = (self.mem_free_v2)(self.arena_ptr);
            }
            self.arena_ptr = 0;
        }
    }
}

pub struct ForkJoinCtx<'a> {
    pub cuda: &'a CudaApi,
    pub stream_main: CuStream,
    pub stream_aux: CuStream,
    pub ev_fork: CuEvent,
    pub ev_join: CuEvent,
}

impl<'a> ForkJoinCtx<'a> {
    pub fn fork(&self) {
        self.cuda.event_record(self.ev_fork, self.stream_main);
        self.cuda.stream_wait_event(self.stream_aux, self.ev_fork);
    }

    pub fn join(&self) {
        self.cuda.event_record(self.ev_join, self.stream_aux);
        self.cuda.stream_wait_event(self.stream_main, self.ev_join);
    }

    pub fn fork_join<F: FnOnce(CuStream, CuStream)>(&self, f: F) {
        self.fork();
        f(self.stream_main, self.stream_aux);
        self.join();
    }
}

pub struct MultiStreamDecodeGraph {
    pub stream_main: CuStream,
    pub stream_aux: CuStream,
    pub ev_fork: CuEvent,
    pub ev_join: CuEvent,
    pub graph: CuGraph,
    pub graph_exec: CuGraphExec,
    pub total_nodes: usize,
    pub kernel_nodes: usize,
    graph_exec_destroy: unsafe extern "C" fn(CuGraphExec) -> CuResult,
    graph_destroy: unsafe extern "C" fn(CuGraph) -> CuResult,
    event_destroy_v2: unsafe extern "C" fn(CuEvent) -> CuResult,
    stream_destroy_v2: unsafe extern "C" fn(CuStream) -> CuResult,
}

impl MultiStreamDecodeGraph {
    pub fn new(cuda: &CudaApi) -> Self {
        let (least_prio, greatest_prio) = cuda.get_stream_priority_range();
        let stream_main = cuda.create_stream_with_priority(CU_STREAM_NON_BLOCKING, greatest_prio);
        let stream_aux = cuda.create_stream_with_priority(CU_STREAM_NON_BLOCKING, least_prio);
        let ev_fork = cuda.create_event(CU_EVENT_DISABLE_TIMING);
        let ev_join = cuda.create_event(CU_EVENT_DISABLE_TIMING);
        Self {
            stream_main,
            stream_aux,
            ev_fork,
            ev_join,
            graph: null_mut(),
            graph_exec: null_mut(),
            total_nodes: 0,
            kernel_nodes: 0,
            graph_exec_destroy: cuda.graph_exec_destroy,
            graph_destroy: cuda.graph_destroy,
            event_destroy_v2: cuda.event_destroy_v2,
            stream_destroy_v2: cuda.stream_destroy_v2,
        }
    }

    pub fn is_captured(&self) -> bool {
        !self.graph_exec.is_null()
    }

    fn make_ctx<'a>(&self, cuda: &'a CudaApi) -> ForkJoinCtx<'a> {
        ForkJoinCtx {
            cuda,
            stream_main: self.stream_main,
            stream_aux: self.stream_aux,
            ev_fork: self.ev_fork,
            ev_join: self.ev_join,
        }
    }

    fn count_nodes(cuda: &CudaApi, graph: CuGraph) -> (usize, usize) {
        let mut total: usize = 0;
        cuda.check(
            unsafe { (cuda.graph_get_nodes)(graph, null_mut(), &mut total) },
            "cuGraphGetNodes(count)",
        );
        let mut nodes = vec![null_mut(); total];
        if total > 0 {
            cuda.check(
                unsafe { (cuda.graph_get_nodes)(graph, nodes.as_mut_ptr(), &mut total) },
                "cuGraphGetNodes(list)",
            );
        }
        let mut kernels = 0usize;
        for node in nodes {
            let mut ntype: c_int = -1;
            cuda.check(
                unsafe { (cuda.graph_node_get_type)(node, &mut ntype) },
                "cuGraphNodeGetType",
            );
            if ntype == CU_GRAPH_NODE_TYPE_KERNEL {
                kernels += 1;
            }
        }
        (total, kernels)
    }

    pub fn run_eager<F: FnOnce(&ForkJoinCtx<'_>)>(&self, cuda: &CudaApi, body: F) {
        let ctx = self.make_ctx(cuda);
        body(&ctx);
    }

    fn capture_raw<F: FnOnce(&ForkJoinCtx<'_>)>(&self, cuda: &CudaApi, body: F) -> CuGraph {
        cuda.stream_sync(self.stream_main);
        cuda.stream_sync(self.stream_aux);
        cuda.check(
            unsafe {
                (cuda.stream_begin_capture_v2)(
                    self.stream_main,
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            },
            "cuStreamBeginCapture_v2",
        );
        let ctx = self.make_ctx(cuda);
        body(&ctx);
        let mut graph: CuGraph = null_mut();
        cuda.check(
            unsafe { (cuda.stream_end_capture)(self.stream_main, &mut graph) },
            "cuStreamEndCapture",
        );
        graph
    }

    pub fn destroy_captured(&mut self) {
        if !self.graph_exec.is_null() {
            unsafe {
                let _ = (self.graph_exec_destroy)(self.graph_exec);
            }
            self.graph_exec = null_mut();
        }
        if !self.graph.is_null() {
            unsafe {
                let _ = (self.graph_destroy)(self.graph);
            }
            self.graph = null_mut();
        }
        self.total_nodes = 0;
        self.kernel_nodes = 0;
    }

    pub fn capture<F: FnOnce(&ForkJoinCtx<'_>)>(&mut self, cuda: &CudaApi, body: F) {
        self.destroy_captured();
        let graph = self.capture_raw(cuda, body);
        let (total_nodes, kernel_nodes) = Self::count_nodes(cuda, graph);
        let mut graph_exec: CuGraphExec = null_mut();
        cuda.check(
            unsafe { (cuda.graph_instantiate_with_flags)(&mut graph_exec, graph, 0) },
            "cuGraphInstantiateWithFlags",
        );
        cuda.check(
            unsafe { (cuda.graph_upload)(graph_exec, self.stream_main) },
            "cuGraphUpload",
        );
        cuda.stream_sync(self.stream_main);
        self.graph = graph;
        self.graph_exec = graph_exec;
        self.total_nodes = total_nodes;
        self.kernel_nodes = kernel_nodes;
    }

    pub fn try_update<F: FnOnce(&ForkJoinCtx<'_>)>(&mut self, cuda: &CudaApi, body: F) -> bool {
        if self.graph_exec.is_null() {
            self.capture(cuda, body);
            return false;
        }
        let new_graph = self.capture_raw(cuda, body);
        let (total_nodes, kernel_nodes) = Self::count_nodes(cuda, new_graph);
        let mut info = CuGraphExecUpdateResultInfo {
            result: -1,
            error_node: null_mut(),
            error_from_node: null_mut(),
        };
        let rc = unsafe { (cuda.graph_exec_update_v2)(self.graph_exec, new_graph, &mut info) };
        if rc == CUDA_SUCCESS && info.result == CU_GRAPH_EXEC_UPDATE_SUCCESS {
            if !self.graph.is_null() {
                unsafe {
                    let _ = (self.graph_destroy)(self.graph);
                }
            }
            self.graph = new_graph;
            self.total_nodes = total_nodes;
            self.kernel_nodes = kernel_nodes;
            return true;
        }
        self.destroy_captured();
        let mut graph_exec: CuGraphExec = null_mut();
        cuda.check(
            unsafe { (cuda.graph_instantiate_with_flags)(&mut graph_exec, new_graph, 0) },
            "cuGraphInstantiateWithFlags",
        );
        cuda.check(
            unsafe { (cuda.graph_upload)(graph_exec, self.stream_main) },
            "cuGraphUpload",
        );
        cuda.stream_sync(self.stream_main);
        self.graph = new_graph;
        self.graph_exec = graph_exec;
        self.total_nodes = total_nodes;
        self.kernel_nodes = kernel_nodes;
        false
    }

    pub fn launch(&self, cuda: &CudaApi) {
        self.launch_on(cuda, self.stream_main);
    }

    pub fn launch_on(&self, cuda: &CudaApi, stream: CuStream) {
        assert!(!self.graph_exec.is_null(), "decode graph not captured");
        cuda.check(
            unsafe { (cuda.graph_launch)(self.graph_exec, stream) },
            "cuGraphLaunch",
        );
    }

    pub fn launch_n(&self, cuda: &CudaApi, steps: usize) {
        assert!(!self.graph_exec.is_null(), "decode graph not captured");
        for _ in 0..steps {
            cuda.check(
                unsafe { (cuda.graph_launch)(self.graph_exec, self.stream_main) },
                "cuGraphLaunch",
            );
        }
    }

    pub fn sync(&self, cuda: &CudaApi) {
        cuda.stream_sync(self.stream_main);
    }
}

impl Drop for MultiStreamDecodeGraph {
    fn drop(&mut self) {
        self.destroy_captured();
        if !self.ev_fork.is_null() {
            unsafe {
                let _ = (self.event_destroy_v2)(self.ev_fork);
            }
            self.ev_fork = null_mut();
        }
        if !self.ev_join.is_null() {
            unsafe {
                let _ = (self.event_destroy_v2)(self.ev_join);
            }
            self.ev_join = null_mut();
        }
        if !self.stream_aux.is_null() {
            unsafe {
                let _ = (self.stream_destroy_v2)(self.stream_aux);
            }
            self.stream_aux = null_mut();
        }
        if !self.stream_main.is_null() {
            unsafe {
                let _ = (self.stream_destroy_v2)(self.stream_main);
            }
            self.stream_main = null_mut();
        }
    }
}

pub const EXPECTED_GPU_ARENA_BYTES: usize = 50_466_283_520;
pub const EXPECTED_HOST_SCALAR_BYTES: usize = 60;
pub const EXPECTED_TEXT_BYTES: usize = 50_466_283_580;
pub const EXPECTED_GPU_TENSORS: usize = 627;
pub const EXPECTED_HOST_SCALARS: usize = 30;
pub const EXPECTED_TEXT_TENSORS: usize = 657;
pub const RING_SLOTS: usize = 8;
pub const RING_SLOT_BYTES: usize = 64 * 1024 * 1024;



const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const MADV_SEQUENTIAL: c_int = 2;
const MADV_DONTNEED: c_int = 4;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
}

pub type LoaderCudaApi = CudaApi;

#[derive(Clone, Copy, Debug)]
pub struct LoaderConfig {
    pub num_threads: usize,
    pub stripe_bytes: usize,
    pub host_alloc_flags: c_uint,
}

impl Default for LoaderConfig {
    fn default() -> Self {
        let cpus = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(16);
        Self {
            num_threads: cpus.min(16).max(1),
            stripe_bytes: 2 * 1024 * 1024,
            host_alloc_flags: CU_MEMHOSTALLOC_WRITECOMBINED,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoadStats {
    pub parse_ms: f64,
    pub mmap_ms: f64,
    pub gpu_alloc_ms: f64,
    pub host_alloc_ms: f64,
    pub transfer_ms: f64,
    pub ring_free_ms: f64,
    pub munmap_ms: f64,
    pub total_ms: f64,
    pub gpu_bytes: usize,
    pub total_text_bytes: usize,
    pub gpu_tensors: usize,
    pub host_scalars: usize,
    pub skipped_vision_tensors: usize,
    pub dma_chunks: usize,
    pub copy_tasks: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LayerWeights {
    pub layer_idx: usize,
    pub is_global: bool,
    pub qkv_proj: CuDevicePtr,
    pub qk_proj: CuDevicePtr,
    pub q_proj: CuDevicePtr,
    pub k_proj: CuDevicePtr,
    pub v_proj: CuDevicePtr,
    pub o_proj: CuDevicePtr,
    pub mlp_gate_up_proj: CuDevicePtr,
    pub mlp_gate_proj: CuDevicePtr,
    pub mlp_up_proj: CuDevicePtr,
    pub mlp_down_proj: CuDevicePtr,
    pub experts_gate_up_proj: CuDevicePtr,
    pub experts_down_proj: CuDevicePtr,
    pub router_proj: CuDevicePtr,
    pub input_layernorm: CuDevicePtr,
    pub post_attention_layernorm: CuDevicePtr,
    pub pre_feedforward_layernorm: CuDevicePtr,
    pub post_feedforward_layernorm_1: CuDevicePtr,
    pub pre_feedforward_layernorm_2: CuDevicePtr,
    pub post_feedforward_layernorm_2: CuDevicePtr,
    pub post_feedforward_layernorm: CuDevicePtr,
    pub q_norm: CuDevicePtr,
    pub k_norm: CuDevicePtr,
    pub router_scale: CuDevicePtr,
    pub router_per_expert_scale: CuDevicePtr,
    pub layer_scalar: f32,
}

pub struct ModelWeights {
    pub arena_ptr: CuDevicePtr,
    pub arena_bytes: usize,
    pub embed_tokens: CuDevicePtr,
    pub final_norm: CuDevicePtr,
    pub layers: [LayerWeights; NUM_LAYERS],
    pub layer_scalars: [f32; NUM_LAYERS],
    pub layer_scalars_bf16: [u16; NUM_LAYERS],
    pub stats: LoadStats,
    free_fn: Option<unsafe extern "C" fn(CuDevicePtr) -> CuResult>,
}

impl Drop for ModelWeights {
    fn drop(&mut self) {
        if self.arena_ptr != 0 {
            if let Some(free_fn) = self.free_fn.take() {
                unsafe {
                    let _ = free_fn(self.arena_ptr);
                }
            }
            self.arena_ptr = 0;
        }
    }
}


#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[derive(Clone, Debug)]
pub struct GpuTensorDesc {
    pub name: String,
    pub ptr: CuDevicePtr,
    pub arena_offset: usize,
    pub nbytes: usize,
}

pub struct SharedModelSource {
    mmaps: Vec<MmapRegion>,
    shard_bases: Vec<usize>,
    plan: ArenaPlan,
    layer_scalars: [f32; NUM_LAYERS],
    layer_scalars_bf16: [u16; NUM_LAYERS],
    skipped_vision_tensors: usize,
    parse_ms: f64,
    mmap_ms: f64,
    tasks: Vec<CopyTask>,
    chunk_lens: Vec<usize>,
    chunk_task_ends: Vec<usize>,
    chunk_task_counts: Vec<usize>,
    zap_batches: Vec<Vec<ZapSpan>>,
    world_size: usize,
    zap_remaining_gpus: Vec<AtomicUsize>,
    zap_ready_queue: Vec<AtomicUsize>,
    zap_write_pos: AtomicUsize,
    zap_read_pos: AtomicUsize,
}

impl SharedModelSource {
    pub fn open(model_dir: &Path, world_size: usize, stripe_bytes: usize) -> Arc<Self> {
        assert!(world_size > 0);
        let parse_t0 = Instant::now();
        let shard_paths = discover_shards(model_dir);
        assert!(
            !shard_paths.is_empty(),
            "no .safetensors shards found in {}",
            model_dir.display()
        );

        let mut shard_files = Vec::with_capacity(shard_paths.len());
        let mut shard_lens = Vec::with_capacity(shard_paths.len());
        let mut parsed_tensors = Vec::with_capacity(EXPECTED_TEXT_TENSORS);
        let mut skipped_vision_tensors = 0usize;

        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let mut file = File::open(path)
                .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
            let file_len = file
                .metadata()
                .unwrap_or_else(|e| panic!("failed to stat {}: {e}", path.display()))
                .len() as usize;
            let (header_bytes, data_start) = read_safetensors_header(&mut file, file_len);
            let mut parser = JsonHeaderParser::new(&header_bytes);
            parser.parse_header(
                shard_idx,
                data_start,
                file_len,
                &mut parsed_tensors,
                &mut skipped_vision_tensors,
            );
            shard_files.push(file);
            shard_lens.push(file_len);
        }

        let plan = build_arena_plan(&parsed_tensors);
        assert_eq!(plan.gpu_entries.len(), EXPECTED_GPU_TENSORS);
        assert_eq!(plan.arena_bytes, EXPECTED_GPU_ARENA_BYTES);
        assert_eq!(plan.host_scalars.len(), EXPECTED_HOST_SCALARS);
        let parse_ms = parse_t0.elapsed().as_secs_f64() * 1000.0;

        let mut layer_scalars = [0.0f32; NUM_LAYERS];
        let mut layer_scalars_bf16 = [0u16; NUM_LAYERS];
        for hs in &plan.host_scalars {
            let file = &mut shard_files[hs.shard_idx];
            file.seek(SeekFrom::Start(hs.file_offset as u64)).unwrap();
            let mut raw = [0u8; 2];
            file.read_exact(&mut raw).unwrap();
            let bits = u16::from_le_bytes(raw);
            layer_scalars_bf16[hs.layer_idx] = bits;
            layer_scalars[hs.layer_idx] = bf16_to_f32(bits);
        }

        let mmap_t0 = Instant::now();
        let mmaps: Vec<MmapRegion> = shard_files
            .into_iter()
            .zip(shard_lens.iter())
            .map(|(f, &len)| MmapRegion::new(f, len))
            .collect();
        let mmap_ms = mmap_t0.elapsed().as_secs_f64() * 1000.0;
        let shard_bases = mmaps.iter().map(|m| m.base_addr()).collect();

        let (tasks, chunk_lens, chunk_task_ends, chunk_remaining, zap_batches) =
            build_copy_schedule(plan.arena_bytes, &plan.gpu_entries, stripe_bytes);
        let chunk_task_counts: Vec<usize> = chunk_remaining
            .into_iter()
            .map(|c| c.into_inner())
            .collect();
        let num_zaps = zap_batches.len();

        Arc::new(Self {
            mmaps,
            shard_bases,
            plan,
            layer_scalars,
            layer_scalars_bf16,
            skipped_vision_tensors,
            parse_ms,
            mmap_ms,
            tasks,
            chunk_lens,
            chunk_task_ends,
            chunk_task_counts,
            zap_batches,
            world_size,
            zap_remaining_gpus: (0..num_zaps)
                .map(|_| AtomicUsize::new(world_size))
                .collect(),
            zap_ready_queue: (0..num_zaps)
                .map(|_| AtomicUsize::new(usize::MAX))
                .collect(),
            zap_write_pos: AtomicUsize::new(0),
            zap_read_pos: AtomicUsize::new(0),
        })
    }

    pub fn mark_zap_batch_done_by_gpu(&self, batch_idx: usize) -> bool {
        if self.zap_remaining_gpus[batch_idx].fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
            let slot = self.zap_write_pos.fetch_add(1, AtomicOrdering::Relaxed);
            self.zap_ready_queue[slot].store(batch_idx, AtomicOrdering::Release);
            true
        } else {
            false
        }
    }
}

impl ModelWeights {
    #[allow(dead_code)]
    pub fn load(model_dir: &Path, cuda: &LoaderCudaApi) -> Self {
        Self::load_with_config(model_dir, cuda, LoaderConfig::default())
    }

    pub fn load_with_config(
        model_dir: &Path,
        cuda: &LoaderCudaApi,
        config: LoaderConfig,
    ) -> Self {
        let total_t0 = Instant::now();
        let shared = SharedModelSource::open(model_dir, 1, config.stripe_bytes);
        let mut weights = Self::load_from_shared(
            &shared,
            cuda,
            config.num_threads,
            config.host_alloc_flags,
        );
        let munmap_t0 = Instant::now();
        drop(shared);
        weights.stats.munmap_ms = munmap_t0.elapsed().as_secs_f64() * 1000.0;
        weights.stats.total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
        weights
    }

    pub fn load_from_shared(
        shared: &SharedModelSource,
        cuda: &LoaderCudaApi,
        num_threads: usize,
        host_alloc_flags: c_uint,
    ) -> Self {
        let total_t0 = Instant::now();
        let plan = &shared.plan;

        let gpu_alloc_t0 = Instant::now();
        let mut arena_ptr: CuDevicePtr = 0;
        cuda.check(
            unsafe { (cuda.mem_alloc_v2)(&mut arena_ptr, plan.arena_bytes) },
            "cuMemAlloc_v2",
        );
        assert_eq!(
            arena_ptr % ALIGN_BYTES as u64,
            0,
            "GPU arena base pointer 0x{arena_ptr:x} is not {ALIGN_BYTES}-byte aligned"
        );
        let gpu_alloc_ms = gpu_alloc_t0.elapsed().as_secs_f64() * 1000.0;

        let mut weights = ModelWeights {
            arena_ptr,
            arena_bytes: plan.arena_bytes,
            embed_tokens: arena_ptr + plan.embed_tokens_off as u64,
            final_norm: arena_ptr + plan.final_norm_off as u64,
            layers: [LayerWeights::default(); NUM_LAYERS],
            layer_scalars: shared.layer_scalars,
            layer_scalars_bf16: shared.layer_scalars_bf16,
            stats: LoadStats::default(),
            free_fn: Some(cuda.mem_free_v2),
        };

        for l in 0..NUM_LAYERS {
            let lo = &plan.layer_offsets[l];
            let global = is_global_layer(l);
            let q = arena_ptr + lo[0] as u64;
            let k = arena_ptr + lo[1] as u64;
            let v = if global { 0 } else { arena_ptr + lo[2] as u64 };
            let gate = arena_ptr + lo[4] as u64;
            let up = arena_ptr + lo[5] as u64;
            weights.layers[l] = LayerWeights {
                layer_idx: l,
                is_global: global,
                qkv_proj: if global { 0 } else { q },
                qk_proj: if global { q } else { 0 },
                q_proj: q,
                k_proj: k,
                v_proj: v,
                o_proj: arena_ptr + lo[3] as u64,
                mlp_gate_up_proj: gate,
                mlp_gate_proj: gate,
                mlp_up_proj: up,
                mlp_down_proj: arena_ptr + lo[6] as u64,
                experts_gate_up_proj: arena_ptr + lo[7] as u64,
                experts_down_proj: arena_ptr + lo[8] as u64,
                router_proj: arena_ptr + lo[9] as u64,
                input_layernorm: arena_ptr + lo[10] as u64,
                post_attention_layernorm: arena_ptr + lo[11] as u64,
                pre_feedforward_layernorm: arena_ptr + lo[12] as u64,
                post_feedforward_layernorm_1: arena_ptr + lo[13] as u64,
                pre_feedforward_layernorm_2: arena_ptr + lo[14] as u64,
                post_feedforward_layernorm_2: arena_ptr + lo[15] as u64,
                post_feedforward_layernorm: arena_ptr + lo[16] as u64,
                q_norm: arena_ptr + lo[17] as u64,
                k_norm: arena_ptr + lo[18] as u64,
                router_scale: arena_ptr + lo[19] as u64,
                router_per_expert_scale: arena_ptr + lo[20] as u64,
                layer_scalar: shared.layer_scalars[l],
            };
        }

        let host_alloc_t0 = Instant::now();
        let ring = PinnedRing::new(cuda, host_alloc_flags);
        let host_alloc_ms = host_alloc_t0.elapsed().as_secs_f64() * 1000.0;

        let transfer_t0 = Instant::now();
        let (dma_chunks, copy_tasks) =
            stream_copy_shared_to_gpu(cuda, shared, &ring, arena_ptr, num_threads);
        let transfer_ms = transfer_t0.elapsed().as_secs_f64() * 1000.0;

        let ring_free_t0 = Instant::now();
        drop(ring);
        let ring_free_ms = ring_free_t0.elapsed().as_secs_f64() * 1000.0;

        let total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
        weights.stats = LoadStats {
            parse_ms: shared.parse_ms,
            mmap_ms: shared.mmap_ms,
            gpu_alloc_ms,
            host_alloc_ms,
            transfer_ms,
            ring_free_ms,
            munmap_ms: 0.0,
            total_ms,
            gpu_bytes: plan.arena_bytes,
            total_text_bytes: plan.arena_bytes + EXPECTED_HOST_SCALAR_BYTES,
            gpu_tensors: EXPECTED_GPU_TENSORS,
            host_scalars: EXPECTED_HOST_SCALARS,
            skipped_vision_tensors: shared.skipped_vision_tensors,
            dma_chunks,
            copy_tasks,
        };
        weights
    }

    pub fn gpu_tensor_descriptors(&self) -> Vec<GpuTensorDesc> {
        let mut out = Vec::with_capacity(EXPECTED_GPU_TENSORS);
        let base = self.arena_ptr;
        let mut push = |name: String, ptr: CuDevicePtr, nbytes: usize| {
            out.push(GpuTensorDesc {
                name,
                ptr,
                arena_offset: (ptr - base) as usize,
                nbytes,
            });
        };
        push(
            "model.language_model.embed_tokens.weight".to_string(),
            self.embed_tokens,
            VOCAB_SIZE * HIDDEN_SIZE * 2,
        );
        push(
            "model.language_model.norm.weight".to_string(),
            self.final_norm,
            HIDDEN_SIZE * 2,
        );
        for l in 0..NUM_LAYERS {
            let lw = &self.layers[l];
            let pfx = format!("model.language_model.layers.{l}");
            if lw.is_global {
                push(format!("{pfx}.self_attn.q_proj.weight"), lw.q_proj, 8192 * HIDDEN_SIZE * 2);
                push(format!("{pfx}.self_attn.k_proj.weight"), lw.k_proj, 1024 * HIDDEN_SIZE * 2);
                push(format!("{pfx}.self_attn.o_proj.weight"), lw.o_proj, HIDDEN_SIZE * 8192 * 2);
            } else {
                push(format!("{pfx}.self_attn.q_proj.weight"), lw.q_proj, 4096 * HIDDEN_SIZE * 2);
                push(format!("{pfx}.self_attn.k_proj.weight"), lw.k_proj, 2048 * HIDDEN_SIZE * 2);
                push(format!("{pfx}.self_attn.v_proj.weight"), lw.v_proj, 2048 * HIDDEN_SIZE * 2);
                push(format!("{pfx}.self_attn.o_proj.weight"), lw.o_proj, HIDDEN_SIZE * 4096 * 2);
            }
            push(format!("{pfx}.mlp.gate_proj.weight"), lw.mlp_gate_proj, 2112 * HIDDEN_SIZE * 2);
            push(format!("{pfx}.mlp.up_proj.weight"), lw.mlp_up_proj, 2112 * HIDDEN_SIZE * 2);
            push(format!("{pfx}.mlp.down_proj.weight"), lw.mlp_down_proj, HIDDEN_SIZE * 2112 * 2);
            push(format!("{pfx}.experts.gate_up_proj"), lw.experts_gate_up_proj, 128 * 1408 * HIDDEN_SIZE * 2);
            push(format!("{pfx}.experts.down_proj"), lw.experts_down_proj, 128 * HIDDEN_SIZE * 704 * 2);
            push(format!("{pfx}.router.proj.weight"), lw.router_proj, 128 * HIDDEN_SIZE * 2);
            push(format!("{pfx}.input_layernorm.weight"), lw.input_layernorm, HIDDEN_SIZE * 2);
            push(format!("{pfx}.post_attention_layernorm.weight"), lw.post_attention_layernorm, HIDDEN_SIZE * 2);
            push(format!("{pfx}.pre_feedforward_layernorm.weight"), lw.pre_feedforward_layernorm, HIDDEN_SIZE * 2);
            push(format!("{pfx}.post_feedforward_layernorm_1.weight"), lw.post_feedforward_layernorm_1, HIDDEN_SIZE * 2);
            push(format!("{pfx}.pre_feedforward_layernorm_2.weight"), lw.pre_feedforward_layernorm_2, HIDDEN_SIZE * 2);
            push(format!("{pfx}.post_feedforward_layernorm_2.weight"), lw.post_feedforward_layernorm_2, HIDDEN_SIZE * 2);
            push(format!("{pfx}.post_feedforward_layernorm.weight"), lw.post_feedforward_layernorm, HIDDEN_SIZE * 2);
            let qk_norm_bytes = if lw.is_global { 512 * 2 } else { 256 * 2 };
            push(format!("{pfx}.self_attn.q_norm.weight"), lw.q_norm, qk_norm_bytes);
            push(format!("{pfx}.self_attn.k_norm.weight"), lw.k_norm, qk_norm_bytes);
            push(format!("{pfx}.router.scale"), lw.router_scale, HIDDEN_SIZE * 2);
            push(format!("{pfx}.router.per_expert_scale"), lw.router_per_expert_scale, 128 * 2);
        }
        out
    }
}

struct MmapRegion {
    _file: File,
    ptr: *mut c_void,
    len: usize,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    fn new(file: File, len: usize) -> Self {
        let ptr = unsafe { mmap(null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        let map_failed = (-1isize) as *mut c_void;
        assert_ne!(ptr, map_failed, "mmap failed for length {len}");
        let rc = unsafe { madvise(ptr, len, MADV_SEQUENTIAL) };
        assert_eq!(rc, 0, "madvise(MADV_SEQUENTIAL) failed with {rc}");
        Self { _file: file, ptr, len }
    }

    fn base_addr(&self) -> usize {
        self.ptr as usize
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
            self.ptr = null_mut();
        }
    }
}

struct PinnedRing<'a> {
    cuda: &'a LoaderCudaApi,
    base: *mut c_void,
    stream: CuStream,
    events: [CuEvent; RING_SLOTS],
}

impl<'a> PinnedRing<'a> {
    fn new(cuda: &'a LoaderCudaApi, host_alloc_flags: c_uint) -> Self {
        let mut base: *mut c_void = null_mut();
        cuda.check(
            unsafe {
                (cuda.mem_host_alloc)(
                    &mut base,
                    RING_SLOTS * RING_SLOT_BYTES,
                    host_alloc_flags,
                )
            },
            "cuMemHostAlloc",
        );
        let mut stream: CuStream = null_mut();
        cuda.check(
            unsafe { (cuda.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        );
        let mut events = [null_mut(); RING_SLOTS];
        for ev in &mut events {
            cuda.check(
                unsafe { (cuda.event_create)(ev, CU_EVENT_DISABLE_TIMING) },
                "cuEventCreate",
            );
        }
        Self {
            cuda,
            base,
            stream,
            events,
        }
    }

    fn slot_ptr(&self, slot: usize) -> *mut u8 {
        unsafe { (self.base as *mut u8).add(slot * RING_SLOT_BYTES) }
    }
}

impl<'a> Drop for PinnedRing<'a> {
    fn drop(&mut self) {
        for ev in &mut self.events {
            if !ev.is_null() {
                unsafe {
                    let _ = (self.cuda.event_destroy_v2)(*ev);
                }
                *ev = null_mut();
            }
        }
        if !self.stream.is_null() {
            unsafe {
                let _ = (self.cuda.stream_destroy_v2)(self.stream);
            }
            self.stream = null_mut();
        }
        if !self.base.is_null() {
            unsafe {
                let _ = (self.cuda.mem_free_host)(self.base);
            }
            self.base = null_mut();
        }
    }
}

#[derive(Clone, Copy)]
struct CopyTask {
    chunk_idx: usize,
    slot_idx: usize,
    shard_idx: usize,
    file_offset: usize,
    slot_offset: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct GpuCopyEntry {
    arena_offset: usize,
    nbytes: usize,
    shard_idx: usize,
    file_offset: usize,
}

#[derive(Clone, Copy)]
struct HostScalarEntry {
    layer_idx: usize,
    shard_idx: usize,
    file_offset: usize,
}

const LAYER_GPU_SLOTS: usize = 21;

struct ArenaPlan {
    arena_bytes: usize,
    embed_tokens_off: usize,
    final_norm_off: usize,
    layer_offsets: [[usize; LAYER_GPU_SLOTS]; NUM_LAYERS],
    gpu_entries: Vec<GpuCopyEntry>,
    host_scalars: Vec<HostScalarEntry>,
}

struct ParsedTensor {
    name: String,
    shape: Vec<usize>,
    shard_idx: usize,
    file_offset: usize,
    nbytes: usize,
}

fn discover_shards(model_dir: &Path) -> Vec<PathBuf> {
    let mut shards = Vec::new();
    let rd = fs::read_dir(model_dir)
        .unwrap_or_else(|e| panic!("failed to read dir {}: {e}", model_dir.display()));
    for entry in rd {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            shards.push(path);
        }
    }
    shards.sort();
    shards
}

fn read_safetensors_header(file: &mut File, file_len: usize) -> (Vec<u8>, usize) {
    assert!(file_len >= 8, "safetensors file too small: {file_len}");
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).unwrap();
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .expect("safetensors header length overflow");
    assert!(
        data_start <= file_len,
        "safetensors header exceeds file length"
    );
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header).unwrap();
    (header, data_start)
}

struct JsonHeaderParser<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> JsonHeaderParser<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.buf.len() {
            match self.buf[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> u8 {
        self.skip_ws();
        assert!(self.pos < self.buf.len(), "unexpected EOF in safetensors JSON");
        self.buf[self.pos]
    }

    fn expect(&mut self, ch: u8) {
        let got = self.peek();
        assert_eq!(
            got, ch,
            "expected '{}' at byte {}, got '{}'",
            ch as char, self.pos, got as char
        );
        self.pos += 1;
    }

    fn parse_string(&mut self) -> String {
        self.expect(b'"');
        let start = self.pos;
        let mut has_escape = false;
        while self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            if b == b'"' {
                let s = if !has_escape {
                    std::str::from_utf8(&self.buf[start..self.pos])
                        .unwrap()
                        .to_string()
                } else {
                    unescape_json_string(&self.buf[start..self.pos])
                };
                self.pos += 1;
                return s;
            }
            if b == b'\\' {
                has_escape = true;
                self.pos += 2;
            } else {
                self.pos += 1;
            }
        }
        panic!("unterminated JSON string");
    }

    fn parse_usize(&mut self) -> usize {
        self.skip_ws();
        let start = self.pos;
        let mut val: usize = 0;
        while self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            if b.is_ascii_digit() {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add((b - b'0') as usize))
                    .expect("integer overflow in safetensors JSON");
                self.pos += 1;
            } else {
                break;
            }
        }
        assert!(self.pos > start, "expected integer at byte {}", self.pos);
        val
    }

    fn parse_usize_array(&mut self) -> Vec<usize> {
        self.expect(b'[');
        let mut out = Vec::new();
        if self.peek() == b']' {
            self.pos += 1;
            return out;
        }
        loop {
            out.push(self.parse_usize());
            match self.peek() {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return out;
                }
                c => panic!("unexpected '{}' in integer array", c as char),
            }
        }
    }

    fn skip_value(&mut self) {
        match self.peek() {
            b'"' => {
                let _ = self.parse_string();
            }
            b'{' => {
                self.pos += 1;
                if self.peek() == b'}' {
                    self.pos += 1;
                    return;
                }
                loop {
                    let _ = self.parse_string();
                    self.expect(b':');
                    self.skip_value();
                    match self.peek() {
                        b',' => self.pos += 1,
                        b'}' => {
                            self.pos += 1;
                            return;
                        }
                        c => panic!("unexpected '{}' in JSON object", c as char),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                if self.peek() == b']' {
                    self.pos += 1;
                    return;
                }
                loop {
                    self.skip_value();
                    match self.peek() {
                        b',' => self.pos += 1,
                        b']' => {
                            self.pos += 1;
                            return;
                        }
                        c => panic!("unexpected '{}' in JSON array", c as char),
                    }
                }
            }
            _ => {
                while self.pos < self.buf.len() {
                    match self.buf[self.pos] {
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n' => break,
                        _ => self.pos += 1,
                    }
                }
            }
        }
    }

    fn parse_tensor_meta(&mut self) -> (String, Vec<usize>, usize, usize) {
        self.expect(b'{');
        let mut dtype = String::new();
        let mut shape = Vec::new();
        let mut offsets = Vec::new();
        if self.peek() == b'}' {
            self.pos += 1;
            panic!("empty tensor entry in safetensors header");
        }
        loop {
            let key = self.parse_string();
            self.expect(b':');
            match key.as_str() {
                "dtype" => dtype = self.parse_string(),
                "shape" => shape = self.parse_usize_array(),
                "data_offsets" => offsets = self.parse_usize_array(),
                _ => self.skip_value(),
            }
            match self.peek() {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                c => panic!("unexpected '{}' in tensor entry", c as char),
            }
        }
        assert_eq!(offsets.len(), 2, "invalid data_offsets length");
        assert!(offsets[1] >= offsets[0], "invalid data_offsets range");
        (dtype, shape, offsets[0], offsets[1])
    }

    fn parse_header(
        &mut self,
        shard_idx: usize,
        data_start: usize,
        file_len: usize,
        out: &mut Vec<ParsedTensor>,
        skipped_vision: &mut usize,
    ) {
        self.expect(b'{');
        if self.peek() == b'}' {
            self.pos += 1;
            return;
        }
        loop {
            let name = self.parse_string();
            self.expect(b':');
            if name == "__metadata__" {
                self.skip_value();
            } else if name.starts_with("model.vision_tower.")
                || name.starts_with("model.embed_vision.")
            {
                self.skip_value();
                *skipped_vision += 1;
            } else {
                let (dtype, shape, start, end) = self.parse_tensor_meta();
                assert_eq!(dtype, "BF16", "unexpected dtype {dtype} for {name}");
                let nbytes = end - start;
                let file_offset = data_start
                    .checked_add(start)
                    .expect("file_offset overflow");
                assert!(
                    file_offset + nbytes <= file_len,
                    "tensor {name} exceeds shard size"
                );
                let numel: usize = shape.iter().copied().product();
                assert_eq!(
                    numel * 2,
                    nbytes,
                    "tensor {name} byte size {nbytes} does not match BF16 shape {shape:?}"
                );
                out.push(ParsedTensor {
                    name,
                    shape,
                    shard_idx,
                    file_offset,
                    nbytes,
                });
            }
            match self.peek() {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                c => panic!("unexpected '{}' in safetensors root object", c as char),
            }
        }
    }
}

fn unescape_json_string(raw: &[u8]) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\\' && i + 1 < raw.len() {
            i += 1;
            match raw[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if i + 4 < raw.len() => {
                    let hex = std::str::from_utf8(&raw[i + 1..i + 5]).unwrap();
                    let code = u32::from_str_radix(hex, 16).unwrap();
                    out.push(char::from_u32(code).unwrap());
                    i += 4;
                }
                other => out.push(other as char),
            }
        } else {
            out.push(raw[i] as char);
        }
        i += 1;
    }
    out
}

#[derive(Clone, Copy)]
struct SourceLoc {
    shard_idx: usize,
    file_offset: usize,
    nbytes: usize,
}

fn layer_slot_and_shape(suffix: &str, global: bool) -> Option<(usize, &'static [usize])> {
    match suffix {
        "self_attn.q_proj.weight" => Some((0, if global { &[8192, HIDDEN_SIZE] } else { &[4096, HIDDEN_SIZE] })),
        "self_attn.k_proj.weight" => Some((1, if global { &[1024, HIDDEN_SIZE] } else { &[2048, HIDDEN_SIZE] })),
        "self_attn.v_proj.weight" => {
            assert!(!global, "global layer must not have v_proj");
            Some((2, &[2048, HIDDEN_SIZE]))
        }
        "self_attn.o_proj.weight" => Some((3, if global { &[HIDDEN_SIZE, 8192] } else { &[HIDDEN_SIZE, 4096] })),
        "mlp.gate_proj.weight" => Some((4, &[2112, HIDDEN_SIZE])),
        "mlp.up_proj.weight" => Some((5, &[2112, HIDDEN_SIZE])),
        "mlp.down_proj.weight" => Some((6, &[HIDDEN_SIZE, 2112])),
        "experts.gate_up_proj" => Some((7, &[128, 1408, HIDDEN_SIZE])),
        "experts.down_proj" => Some((8, &[128, HIDDEN_SIZE, 704])),
        "router.proj.weight" => Some((9, &[128, HIDDEN_SIZE])),
        "input_layernorm.weight" => Some((10, &[HIDDEN_SIZE])),
        "post_attention_layernorm.weight" => Some((11, &[HIDDEN_SIZE])),
        "pre_feedforward_layernorm.weight" => Some((12, &[HIDDEN_SIZE])),
        "post_feedforward_layernorm_1.weight" => Some((13, &[HIDDEN_SIZE])),
        "pre_feedforward_layernorm_2.weight" => Some((14, &[HIDDEN_SIZE])),
        "post_feedforward_layernorm_2.weight" => Some((15, &[HIDDEN_SIZE])),
        "post_feedforward_layernorm.weight" => Some((16, &[HIDDEN_SIZE])),
        "self_attn.q_norm.weight" => Some((17, if global { &[512] } else { &[256] })),
        "self_attn.k_norm.weight" => Some((18, if global { &[512] } else { &[256] })),
        "router.scale" => Some((19, &[HIDDEN_SIZE])),
        "router.per_expert_scale" => Some((20, &[128])),
        _ => None,
    }
}

fn assign_once(slot: &mut Option<SourceLoc>, loc: SourceLoc, name: &str) {
    assert!(slot.is_none(), "duplicate tensor {name}");
    *slot = Some(loc);
}

fn build_arena_plan(tensors: &[ParsedTensor]) -> ArenaPlan {
    let mut embed_tokens: Option<SourceLoc> = None;
    let mut final_norm: Option<SourceLoc> = None;
    let mut layer_gpu: [[Option<SourceLoc>; LAYER_GPU_SLOTS]; NUM_LAYERS] =
        [[None; LAYER_GPU_SLOTS]; NUM_LAYERS];
    let mut layer_scalar: [Option<SourceLoc>; NUM_LAYERS] = [None; NUM_LAYERS];

    for t in tensors {
        let rest = t
            .name
            .strip_prefix("model.language_model.")
            .unwrap_or_else(|| panic!("unexpected non-LM tensor {}", t.name));
        let loc = SourceLoc {
            shard_idx: t.shard_idx,
            file_offset: t.file_offset,
            nbytes: t.nbytes,
        };
        if rest == "embed_tokens.weight" {
            assert_eq!(t.shape.as_slice(), &[VOCAB_SIZE, HIDDEN_SIZE]);
            assign_once(&mut embed_tokens, loc, &t.name);
            continue;
        }
        if rest == "norm.weight" {
            assert_eq!(t.shape.as_slice(), &[HIDDEN_SIZE]);
            assign_once(&mut final_norm, loc, &t.name);
            continue;
        }
        let layer_rest = rest
            .strip_prefix("layers.")
            .unwrap_or_else(|| panic!("unexpected LM tensor {}", t.name));
        let dot = layer_rest
            .find('.')
            .unwrap_or_else(|| panic!("malformed layer tensor {}", t.name));
        let layer_idx: usize = layer_rest[..dot].parse().unwrap();
        assert!(layer_idx < NUM_LAYERS, "layer index out of range: {layer_idx}");
        let suffix = &layer_rest[dot + 1..];
        if suffix == "layer_scalar" {
            assert_eq!(t.shape.as_slice(), &[1]);
            assign_once(&mut layer_scalar[layer_idx], loc, &t.name);
        } else if let Some((slot, expected_shape)) =
            layer_slot_and_shape(suffix, is_global_layer(layer_idx))
        {
            assert_eq!(t.shape.as_slice(), expected_shape, "shape mismatch for {}", t.name);
            assign_once(&mut layer_gpu[layer_idx][slot], loc, &t.name);
        } else {
            panic!("unknown language model tensor {}", t.name);
        }
    }

    let mut gpu_entries = Vec::with_capacity(EXPECTED_GPU_TENSORS);
    let mut host_scalars = Vec::with_capacity(EXPECTED_HOST_SCALARS);
    let mut cursor = 0usize;

    let mut place = |opt: Option<SourceLoc>, label: &str| -> usize {
        let loc = opt.unwrap_or_else(|| panic!("missing tensor {label}"));
        assert_eq!(cursor % ALIGN_BYTES, 0, "unaligned offset for {label}");
        assert_eq!(loc.nbytes % ALIGN_BYTES, 0, "unaligned size for {label}");
        let off = cursor;
        gpu_entries.push(GpuCopyEntry {
            arena_offset: off,
            nbytes: loc.nbytes,
            shard_idx: loc.shard_idx,
            file_offset: loc.file_offset,
        });
        cursor += loc.nbytes;
        off
    };

    let embed_tokens_off = place(embed_tokens, "embed_tokens.weight");
    let final_norm_off = place(final_norm, "norm.weight");

    let mut layer_offsets = [[0usize; LAYER_GPU_SLOTS]; NUM_LAYERS];
    for l in 0..NUM_LAYERS {
        let global = is_global_layer(l);
        for slot in 0..LAYER_GPU_SLOTS {
            if global && slot == 2 {
                continue;
            }
            layer_offsets[l][slot] = place(layer_gpu[l][slot], "layer_tensor");
        }
        let scalar = layer_scalar[l]
            .unwrap_or_else(|| panic!("missing layers.{l}.layer_scalar"));
        assert_eq!(scalar.nbytes, 2);
        host_scalars.push(HostScalarEntry {
            layer_idx: l,
            shard_idx: scalar.shard_idx,
            file_offset: scalar.file_offset,
        });
    }

    ArenaPlan {
        arena_bytes: cursor,
        embed_tokens_off,
        final_norm_off,
        layer_offsets,
        gpu_entries,
        host_scalars,
    }
}

const ZAP_BATCH_CHUNKS: usize = 8;

#[derive(Clone, Copy)]
struct ZapSpan {
    shard_idx: usize,
    file_offset: usize,
    len: usize,
}

fn build_zap_batches(raw_chunk_spans: &[Vec<(usize, usize, usize)>]) -> Vec<Vec<ZapSpan>> {
    let num_batches = raw_chunk_spans.len().div_ceil(ZAP_BATCH_CHUNKS);
    let mut batches = Vec::with_capacity(num_batches);
    for b in 0..num_batches {
        let start_c = b * ZAP_BATCH_CHUNKS;
        let end_c = (start_c + ZAP_BATCH_CHUNKS).min(raw_chunk_spans.len());
        let mut combined: Vec<(usize, usize, usize)> = Vec::new();
        for spans in &raw_chunk_spans[start_c..end_c] {
            combined.extend_from_slice(spans);
        }
        combined.sort_unstable_by_key(|&(shard, start, _)| (shard, start));
        let mut merged: Vec<(usize, usize, usize)> = Vec::new();
        for (shard, start, end) in combined {
            if let Some(last) = merged.last_mut() {
                if last.0 == shard && last.2 == start {
                    last.2 = end;
                    continue;
                }
            }
            merged.push((shard, start, end));
        }
        let mut batch_zaps = Vec::new();
        for (shard, start, end) in merged {
            let page_start = (start + 4095) & !4095;
            let page_end = end & !4095;
            if page_end > page_start && (page_end - page_start) >= 65536 {
                batch_zaps.push(ZapSpan {
                    shard_idx: shard,
                    file_offset: page_start,
                    len: page_end - page_start,
                });
            }
        }
        batches.push(batch_zaps);
    }
    batches
}

fn build_copy_schedule(
    arena_bytes: usize,
    entries: &[GpuCopyEntry],
    stripe_bytes: usize,
) -> (
    Vec<CopyTask>,
    Vec<usize>,
    Vec<usize>,
    Vec<AtomicUsize>,
    Vec<Vec<ZapSpan>>,
) {
    let num_chunks = arena_bytes.div_ceil(RING_SLOT_BYTES);
    let stripe = stripe_bytes.max(64 * 1024);
    let mut tasks = Vec::with_capacity(arena_bytes / stripe + entries.len());
    let mut chunk_lens = Vec::with_capacity(num_chunks);
    let mut chunk_task_ends = Vec::with_capacity(num_chunks);
    let mut chunk_remaining = Vec::with_capacity(num_chunks);
    let mut raw_chunk_spans = Vec::with_capacity(num_chunks);

    let mut entry_idx = 0usize;
    let mut covered_bytes = 0usize;

    for chunk_idx in 0..num_chunks {
        let chunk_start = chunk_idx * RING_SLOT_BYTES;
        let chunk_end = (chunk_start + RING_SLOT_BYTES).min(arena_bytes);
        let slot_idx = chunk_idx % RING_SLOTS;
        let task_start = tasks.len();
        let mut spans = Vec::new();

        while entry_idx < entries.len()
            && entries[entry_idx].arena_offset + entries[entry_idx].nbytes <= chunk_start
        {
            entry_idx += 1;
        }

        let mut scan = entry_idx;
        let mut cursor = chunk_start;
        while scan < entries.len() && entries[scan].arena_offset < chunk_end {
            let e = entries[scan];
            let seg_start = e.arena_offset.max(chunk_start);
            let seg_end = (e.arena_offset + e.nbytes).min(chunk_end);
            assert_eq!(seg_start, cursor, "arena gap detected at {cursor}");
            let seg_file_start = e.file_offset + (seg_start - e.arena_offset);
            let seg_file_end = seg_file_start + (seg_end - seg_start);
            spans.push((e.shard_idx, seg_file_start, seg_file_end));
            let mut seg_pos = seg_start;
            while seg_pos < seg_end {
                let len = (seg_end - seg_pos).min(stripe);
                tasks.push(CopyTask {
                    chunk_idx,
                    slot_idx,
                    shard_idx: e.shard_idx,
                    file_offset: e.file_offset + (seg_pos - e.arena_offset),
                    slot_offset: seg_pos - chunk_start,
                    len,
                });
                seg_pos += len;
                covered_bytes += len;
            }
            cursor = seg_end;
            if e.arena_offset + e.nbytes <= chunk_end {
                scan += 1;
            } else {
                break;
            }
        }
        assert_eq!(cursor, chunk_end, "chunk {chunk_idx} did not fill cleanly");
        entry_idx = scan;

        let count = tasks.len() - task_start;
        assert!(count > 0);
        chunk_lens.push(chunk_end - chunk_start);
        chunk_task_ends.push(tasks.len());
        chunk_remaining.push(AtomicUsize::new(count));
        raw_chunk_spans.push(spans);
    }

    assert_eq!(covered_bytes, arena_bytes);
    let zap_batches = build_zap_batches(&raw_chunk_spans);
    (tasks, chunk_lens, chunk_task_ends, chunk_remaining, zap_batches)
}

fn stream_copy_shared_to_gpu(
    cuda: &LoaderCudaApi,
    shared: &SharedModelSource,
    ring: &PinnedRing<'_>,
    arena_ptr: CuDevicePtr,
    num_threads: usize,
) -> (usize, usize) {
    let num_chunks = shared.chunk_lens.len();
    let num_zaps = shared.zap_batches.len();
    let mut slot_bases = [0usize; RING_SLOTS];
    for (s, base) in slot_bases.iter_mut().enumerate() {
        *base = ring.slot_ptr(s) as usize;
    }

    let chunk_remaining: Vec<AtomicUsize> = shared
        .chunk_task_counts
        .iter()
        .map(|&c| AtomicUsize::new(c))
        .collect();
    let initial_unlock = RING_SLOTS.min(num_chunks);
    let next_task = AtomicUsize::new(0);
    let ready_task_end = AtomicUsize::new(shared.chunk_task_ends[initial_unlock - 1]);
    let local_done = AtomicBool::new(false);

    let workers = num_threads.max(1);
    let zap_workers = if shared.world_size > 1 { 4usize } else { 8usize };
    thread::scope(|scope| {
        for _ in 0..workers {
            let tasks_ref = &shared.tasks;
            let remaining_ref = &chunk_remaining;
            let shard_bases_ref = &shared.shard_bases;
            let next_ref = &next_task;
            let ready_ref = &ready_task_end;
            let done_ref = &local_done;
            scope.spawn(move || loop {
                let cur = next_ref.load(AtomicOrdering::Acquire);
                let end = ready_ref.load(AtomicOrdering::Acquire);
                if cur < end {
                    if next_ref
                        .compare_exchange_weak(
                            cur,
                            cur + 1,
                            AtomicOrdering::AcqRel,
                            AtomicOrdering::Relaxed,
                        )
                        .is_ok()
                    {
                        let t = tasks_ref[cur];
                        let src = (shard_bases_ref[t.shard_idx] + t.file_offset) as *const u8;
                        let dst = (slot_bases[t.slot_idx] + t.slot_offset) as *mut u8;
                        unsafe {
                            ptr::copy_nonoverlapping(src, dst, t.len);
                        }
                        remaining_ref[t.chunk_idx].fetch_sub(1, AtomicOrdering::Release);
                    }
                } else if done_ref.load(AtomicOrdering::Acquire) {
                    break;
                } else {
                    std::hint::spin_loop();
                }
            });
        }

        for _ in 0..zap_workers {
            let done_ref = &local_done;
            scope.spawn(move || loop {
                let idx = shared.zap_read_pos.load(AtomicOrdering::Acquire);
                let written = shared.zap_write_pos.load(AtomicOrdering::Acquire);
                if idx < num_zaps && idx < written {
                    let b = shared.zap_ready_queue[idx].load(AtomicOrdering::Acquire);
                    if b != usize::MAX {
                        if shared
                            .zap_read_pos
                            .compare_exchange_weak(
                                idx,
                                idx + 1,
                                AtomicOrdering::AcqRel,
                                AtomicOrdering::Relaxed,
                            )
                            .is_ok()
                        {
                            for z in &shared.zap_batches[b] {
                                let addr = (shared.shard_bases[z.shard_idx] + z.file_offset)
                                    as *mut c_void;
                                unsafe {
                                    let _ = madvise(addr, z.len, MADV_DONTNEED);
                                }
                            }
                        }
                    } else {
                        std::hint::spin_loop();
                    }
                } else if done_ref.load(AtomicOrdering::Acquire)
                    && shared.zap_read_pos.load(AtomicOrdering::Acquire)
                        >= shared.zap_write_pos.load(AtomicOrdering::Acquire)
                {
                    break;
                } else {
                    std::hint::spin_loop();
                }
            });
        }

        let mut submitted = 0usize;
        let mut unlocked = initial_unlock;
        let mut next_zap = 0usize;

        while submitted < num_chunks {
            while unlocked < num_chunks && unlocked < submitted + RING_SLOTS {
                let slot = unlocked % RING_SLOTS;
                let q = unsafe { (cuda.event_query)(ring.events[slot]) };
                if q == CUDA_SUCCESS {
                    ready_task_end
                        .store(shared.chunk_task_ends[unlocked], AtomicOrdering::Release);
                    unlocked += 1;
                } else if q == CUDA_ERROR_NOT_READY {
                    break;
                } else {
                    cuda.check(q, "cuEventQuery");
                }
            }

            let mut progressed = false;
            while submitted < unlocked
                && chunk_remaining[submitted].load(AtomicOrdering::Acquire) == 0
            {
                let slot = submitted % RING_SLOTS;
                let dst = arena_ptr + (submitted * RING_SLOT_BYTES) as u64;
                let src = ring.slot_ptr(slot) as *const c_void;
                let len = shared.chunk_lens[submitted];
                cuda.check(
                    unsafe { (cuda.memcpy_htod_async_v2)(dst, src, len, ring.stream) },
                    "cuMemcpyHtoDAsync_v2",
                );
                cuda.check(
                    unsafe { (cuda.event_record)(ring.events[slot], ring.stream) },
                    "cuEventRecord",
                );
                submitted += 1;
                let target_zaps = if submitted == num_chunks {
                    num_zaps
                } else {
                    submitted / ZAP_BATCH_CHUNKS
                };
                while next_zap < target_zaps {
                    let _ = shared.mark_zap_batch_done_by_gpu(next_zap);
                    next_zap += 1;
                }
                progressed = true;
            }

            if !progressed {
                if submitted == unlocked && unlocked < num_chunks {
                    let slot = unlocked % RING_SLOTS;
                    cuda.check(
                        unsafe { (cuda.event_synchronize)(ring.events[slot]) },
                        "cuEventSynchronize",
                    );
                    ready_task_end
                        .store(shared.chunk_task_ends[unlocked], AtomicOrdering::Release);
                    unlocked += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
        }

        local_done.store(true, AtomicOrdering::Release);
        cuda.check(
            unsafe { (cuda.stream_synchronize)(ring.stream) },
            "cuStreamSynchronize",
        );
    });

    (num_chunks, shared.tasks.len())
}

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into(), reasoning: None }
    }

    pub fn with_reasoning(
        role: impl Into<String>,
        content: impl Into<String>,
        reasoning: impl Into<String>,
    ) -> Self {
        Self { role: role.into(), content: content.into(), reasoning: Some(reasoning.into()) }
    }
}

#[derive(Clone, Debug)]
pub struct StreamDecoder {
    pending_bytes: Vec<u8>,
    skip_special_tokens: bool,
}

impl StreamDecoder {
    pub fn new(skip_special_tokens: bool) -> Self {
        Self { pending_bytes: Vec::new(), skip_special_tokens }
    }
}

#[derive(Clone, Copy, Default)]
struct PieceSlot {
    hash: u64,
    start_len: u32,
    id_plus_1: u32,
}

struct PieceTable {
    slots: Vec<PieceSlot>,
    overflow: Vec<(u32, u32)>,
    mask: usize,
    len: usize,
}

impl PieceTable {
    fn new(cap_pow2: usize) -> Self {
        let cap = cap_pow2.max(16).next_power_of_two();
        Self { slots: vec![PieceSlot::default(); cap], overflow: Vec::new(), mask: cap - 1, len: 0 }
    }

    #[inline(always)]
    fn pack_span(&mut self, start: u32, len: usize) -> u32 {
        if start < (1 << 24) && len < 255 {
            (start << 8) | (len as u32)
        } else {
            let idx = self.overflow.len() as u32;
            self.overflow.push((start, len as u32));
            (idx << 8) | 0xFF
        }
    }

    #[inline(always)]
    fn span_of(&self, start_len: u32) -> (usize, usize) {
        let tag = start_len & 0xFF;
        if tag != 0xFF {
            ((start_len >> 8) as usize, tag as usize)
        } else {
            let (s, l) = self.overflow[(start_len >> 8) as usize];
            (s as usize, l as usize)
        }
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![PieceSlot::default(); new_cap];
        for slot in &self.slots {
            if slot.id_plus_1 != 0 {
                let mut idx = (slot.hash as usize) & new_mask;
                while new_slots[idx].id_plus_1 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = *slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn insert(&mut self, key: &[u8], start: u32, id: u32, arena: &[u8]) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let h = hash_bytes(key);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.id_plus_1 == 0 {
                let start_len = self.pack_span(start, key.len());
                self.slots[idx] = PieceSlot { hash: h, start_len, id_plus_1: id + 1 };
                self.len += 1;
                return;
            }
            if slot.hash == h {
                let (s, l) = self.span_of(slot.start_len);
                if l == key.len() && &arena[s..s + l] == key {
                    self.slots[idx].id_plus_1 = id + 1;
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, key: &[u8], arena: &[u8]) -> Option<u32> {
        let h = hash_bytes(key);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.id_plus_1 == 0 {
                return None;
            }
            if slot.hash == h {
                let (s, l) = self.span_of(slot.start_len);
                if l == key.len() && &arena[s..s + l] == key {
                    return Some(slot.id_plus_1 - 1);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct MergeSlot {
    key: u64,
    rank_plus_1: u32,
    merged_id: u32,
}

struct MergeTable {
    slots: Vec<MergeSlot>,
    mask: usize,
    len: usize,
}

impl MergeTable {
    fn new(cap_pow2: usize) -> Self {
        let cap = cap_pow2.max(16).next_power_of_two();
        Self { slots: vec![MergeSlot::default(); cap], mask: cap - 1, len: 0 }
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![MergeSlot::default(); new_cap];
        for slot in &self.slots {
            if slot.rank_plus_1 != 0 {
                let mut idx = hash_u64(slot.key) & new_mask;
                while new_slots[idx].rank_plus_1 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = *slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline(always)]
    fn insert(&mut self, key: u64, rank: u32, merged_id: u32) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mut idx = hash_u64(key) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.rank_plus_1 == 0 {
                self.slots[idx] = MergeSlot { key, rank_plus_1: rank + 1, merged_id };
                self.len += 1;
                return;
            }
            if slot.key == key {
                self.slots[idx] = MergeSlot { key, rank_plus_1: rank + 1, merged_id };
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, key: u64) -> Option<(u32, u32)> {
        let mut idx = hash_u64(key) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.rank_plus_1 == 0 {
                return None;
            }
            if slot.key == key {
                return Some((slot.rank_plus_1 - 1, slot.merged_id));
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CharSlot {
    ch: u32,
    id_plus_1: u32,
}

struct CharTable {
    slots: Vec<CharSlot>,
    mask: usize,
    len: usize,
}

impl CharTable {
    fn new(cap_pow2: usize) -> Self {
        let cap = cap_pow2.max(16).next_power_of_two();
        Self { slots: vec![CharSlot::default(); cap], mask: cap - 1, len: 0 }
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![CharSlot::default(); new_cap];
        for slot in &self.slots {
            if slot.id_plus_1 != 0 {
                let mut idx = hash_u32(slot.ch) & new_mask;
                while new_slots[idx].id_plus_1 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = *slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn insert(&mut self, ch: u32, id: u32) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mut idx = hash_u32(ch) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.id_plus_1 == 0 {
                self.slots[idx] = CharSlot { ch, id_plus_1: id + 1 };
                self.len += 1;
                return;
            }
            if slot.ch == ch {
                self.slots[idx].id_plus_1 = id + 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, ch: u32) -> Option<u32> {
        let mut idx = hash_u32(ch) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.id_plus_1 == 0 {
                return None;
            }
            if slot.ch == ch {
                return Some(slot.id_plus_1 - 1);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[inline(always)]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ (bytes.len() as u64);
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        h = (h ^ w).wrapping_mul(0x517cc1b727220a95);
        i += 8;
    }
    if i + 4 <= bytes.len() {
        let w = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as u64;
        h = (h ^ w).wrapping_mul(0x517cc1b727220a95);
        i += 4;
    }
    while i < bytes.len() {
        h = (h ^ (bytes[i] as u64)).wrapping_mul(0x517cc1b727220a95);
        i += 1;
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^ (h >> 33)
}

#[inline(always)]
fn hash_u64(key: u64) -> usize {
    let mut h = key.wrapping_mul(0x9e3779b97f4a7c15);
    h ^= h >> 32;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    (h ^ (h >> 31)) as usize
}

#[inline(always)]
fn hash_u32(key: u32) -> usize {
    let mut h = (key ^ (key >> 16)).wrapping_mul(0x45d9f3b);
    h ^= h >> 16;
    h as usize
}

#[inline(always)]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn parse_hex4(data: &[u8], pos: usize) -> Result<u16, String> {
    if pos + 4 > data.len() {
        return Err("truncated unicode escape".to_string());
    }
    let h0 = hex_val(data[pos]).ok_or_else(|| "invalid hex digit".to_string())? as u16;
    let h1 = hex_val(data[pos + 1]).ok_or_else(|| "invalid hex digit".to_string())? as u16;
    let h2 = hex_val(data[pos + 2]).ok_or_else(|| "invalid hex digit".to_string())? as u16;
    let h3 = hex_val(data[pos + 3]).ok_or_else(|| "invalid hex digit".to_string())? as u16;
    Ok((h0 << 12) | (h1 << 8) | (h2 << 4) | h3)
}

#[inline(always)]
fn decode_single_non_ascii_char(b: &[u8]) -> Option<u32> {
    match b.len() {
        2 if (b[0] & 0xE0) == 0xC0 && (b[1] & 0xC0) == 0x80 => {
            Some((((b[0] & 0x1F) as u32) << 6) | ((b[1] & 0x3F) as u32))
        }
        3 if (b[0] & 0xF0) == 0xE0 && (b[1] & 0xC0) == 0x80 && (b[2] & 0xC0) == 0x80 => Some(
            (((b[0] & 0x0F) as u32) << 12)
                | (((b[1] & 0x3F) as u32) << 6)
                | ((b[2] & 0x3F) as u32),
        ),
        4 if (b[0] & 0xF8) == 0xF0
            && (b[1] & 0xC0) == 0x80
            && (b[2] & 0xC0) == 0x80
            && (b[3] & 0xC0) == 0x80 =>
        {
            Some(
                (((b[0] & 0x07) as u32) << 18)
                    | (((b[1] & 0x3F) as u32) << 12)
                    | (((b[2] & 0x3F) as u32) << 6)
                    | ((b[3] & 0x3F) as u32),
            )
        }
        _ => None,
    }
}

#[inline]
fn push_replace_metaspace(src: &[u8], dst: &mut Vec<u8>) {
    let mut i = 0;
    let mut seg = 0;
    while i + 3 <= src.len() {
        if src[i] == 0xE2 && src[i + 1] == 0x96 && src[i + 2] == 0x81 {
            if seg < i {
                dst.extend_from_slice(&src[seg..i]);
            }
            dst.push(b' ');
            i += 3;
            seg = i;
        } else {
            i += 1;
        }
    }
    if seg < src.len() {
        dst.extend_from_slice(&src[seg..]);
    }
}

struct JsonCursor<'b> {
    data: &'b [u8],
    pos: usize,
}

impl<'b> JsonCursor<'b> {
    fn new(data: &'b [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline(always)]
    fn skip_ws(&mut self) {
        let data = self.data;
        let len = data.len();
        let mut p = self.pos;
        while p < len && matches!(data[p], b' ' | b'\n' | b'\r' | b'\t') {
            p += 1;
        }
        self.pos = p;
    }

    #[inline(always)]
    fn peek(&mut self) -> Result<u8, String> {
        self.skip_ws();
        self.data.get(self.pos).copied().ok_or_else(|| "unexpected EOF".to_string())
    }

    #[inline(always)]
    fn expect(&mut self, expected: u8) -> Result<(), String> {
        let b = self.peek()?;
        if b != expected {
            return Err(format!("expected '{}' at byte {}", expected as char, self.pos));
        }
        self.pos += 1;
        Ok(())
    }

    #[inline(always)]
    fn read_str<'a>(&mut self, scratch: &'a mut Vec<u8>) -> Result<&'a [u8], String>
    where
        'b: 'a,
    {
        self.expect(b'"')?;
        let data = self.data;
        let start = self.pos;
        let len = data.len();
        let mut i = start;
        while i < len {
            let b = data[i];
            if b == b'"' {
                self.pos = i + 1;
                return Ok(&data[start..i]);
            }
            if b == b'\\' {
                return self.read_str_escaped(start, i, scratch);
            }
            i += 1;
        }
        Err("unterminated string".to_string())
    }

    #[cold]
    fn read_str_escaped<'a>(
        &mut self,
        start: usize,
        mut i: usize,
        scratch: &'a mut Vec<u8>,
    ) -> Result<&'a [u8], String> {
        let data = self.data;
        let len = data.len();
        scratch.clear();
        scratch.extend_from_slice(&data[start..i]);
        while i < len {
            let b = data[i];
            if b == b'"' {
                self.pos = i + 1;
                return Ok(scratch.as_slice());
            }
            if b == b'\\' {
                i += 1;
                if i >= len {
                    return Err("unterminated escape".to_string());
                }
                match data[i] {
                    b'"' => { scratch.push(b'"'); i += 1; }
                    b'\\' => { scratch.push(b'\\'); i += 1; }
                    b'/' => { scratch.push(b'/'); i += 1; }
                    b'b' => { scratch.push(0x08); i += 1; }
                    b'f' => { scratch.push(0x0C); i += 1; }
                    b'n' => { scratch.push(b'\n'); i += 1; }
                    b'r' => { scratch.push(b'\r'); i += 1; }
                    b't' => { scratch.push(b'\t'); i += 1; }
                    b'u' => {
                        i += 1;
                        let code = parse_hex4(data, i)?;
                        i += 4;
                        let scalar = if (0xD800..=0xDBFF).contains(&code) {
                            if i + 6 <= len && data[i] == b'\\' && data[i + 1] == b'u' {
                                let low = parse_hex4(data, i + 2)?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    i += 6;
                                    0x10000
                                        + (((code - 0xD800) as u32) << 10)
                                        + ((low - 0xDC00) as u32)
                                } else {
                                    return Err("invalid surrogate pair".to_string());
                                }
                            } else {
                                return Err("missing low surrogate".to_string());
                            }
                        } else {
                            code as u32
                        };
                        let ch = char::from_u32(scalar)
                            .ok_or_else(|| "invalid unicode scalar".to_string())?;
                        let mut buf = [0u8; 4];
                        scratch.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                    _ => return Err("invalid escape sequence".to_string()),
                }
            } else {
                let run_start = i;
                i += 1;
                while i < len && data[i] != b'"' && data[i] != b'\\' {
                    i += 1;
                }
                scratch.extend_from_slice(&data[run_start..i]);
            }
        }
        Err("unterminated string".to_string())
    }

    #[inline(always)]
    fn read_u32(&mut self) -> Result<u32, String> {
        self.skip_ws();
        let data = self.data;
        let len = data.len();
        let start = self.pos;
        let mut val: u32 = 0;
        let mut p = start;
        while p < len {
            let d = data[p].wrapping_sub(b'0');
            if d < 10 {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(d as u32))
                    .ok_or_else(|| "u32 overflow".to_string())?;
                p += 1;
            } else {
                break;
            }
        }
        if p == start {
            return Err(format!("expected u32 at byte {p}"));
        }
        self.pos = p;
        Ok(val)
    }

    fn read_bool(&mut self) -> Result<bool, String> {
        self.skip_ws();
        if self.data[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.data[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(format!("expected bool at byte {}", self.pos))
        }
    }

    fn skip_string(&mut self) -> Result<(), String> {
        self.expect(b'"')?;
        let data = self.data;
        let len = data.len();
        while self.pos < len {
            let b = data[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(());
            }
            if b == b'\\' {
                if self.pos >= len {
                    return Err("unterminated escape".to_string());
                }
                self.pos += 1;
            }
        }
        Err("unterminated string".to_string())
    }

    fn skip_value(&mut self) -> Result<(), String> {
        match self.peek()? {
            b'"' => self.skip_string(),
            b'{' => {
                self.pos += 1;
                if self.peek()? == b'}' {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_string()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek()? {
                        b',' => self.pos += 1,
                        b'}' => { self.pos += 1; return Ok(()); }
                        other => return Err(format!("unexpected '{}' in object", other as char)),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                if self.peek()? == b']' {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek()? {
                        b',' => self.pos += 1,
                        b']' => { self.pos += 1; return Ok(()); }
                        other => return Err(format!("unexpected '{}' in array", other as char)),
                    }
                }
            }
            b't' if self.data[self.pos..].starts_with(b"true") => { self.pos += 4; Ok(()) }
            b'f' if self.data[self.pos..].starts_with(b"false") => { self.pos += 5; Ok(()) }
            b'n' if self.data[self.pos..].starts_with(b"null") => { self.pos += 4; Ok(()) }
            b'-' | b'0'..=b'9' => {
                while self.pos < self.data.len()
                    && matches!(self.data[self.pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    self.pos += 1;
                }
                Ok(())
            }
            other => Err(format!("unexpected '{}' at {}", other as char, self.pos)),
        }
    }
}

#[derive(Clone, Copy)]
struct Sym {
    id: u32,
    prev: i32,
    next: i32,
    alive: bool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct MergeCand {
    sort_key: u64,
    new_id: u32,
}

impl MergeCand {
    #[inline(always)]
    fn new(rank: u32, pos: u32, new_id: u32) -> Self {
        Self { sort_key: ((rank as u64) << 32) | (pos as u64), new_id }
    }

    #[inline(always)]
    fn rank(&self) -> u32 {
        (self.sort_key >> 32) as u32
    }

    #[inline(always)]
    fn pos(&self) -> usize {
        (self.sort_key & 0xFFFF_FFFF) as usize
    }
}

impl Ord for MergeCand {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        other.sort_key.cmp(&self.sort_key)
    }
}

impl PartialOrd for MergeCand {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct Gemma4Tokenizer {
    vocab_size: usize,
    decoded_arena: String,
    decoded_spans: Vec<(u32, u32)>,
    ascii_init_id: [u32; 128],
    char_to_id: CharTable,
    byte_token_ids: [u32; 256],
    byte_base: Option<u32>,
    id_to_byte: Vec<i16>,
    merges: MergeTable,
    added_tokens: Vec<(String, u32)>,
    added_first_byte: [bool; 256],
    all_added_start_with_lt: bool,
    is_special: Vec<bool>,
    bos_id: u32,
    eos_id: u32,
    eot_id: u32,
}

impl Gemma4Tokenizer {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("failed to read tokenizer.json: {e}"))?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let large = data.len() > 1_000_000;
        let mut raw_bytes = Vec::with_capacity(if large { 2_500_000 } else { 1024 });
        let mut decoded_bytes = Vec::with_capacity(if large { 2_500_000 } else { 1024 });
        let mut decoded_spans = vec![(0u32, 0u32); if large { 262_144 } else { 64 }];
        let mut piece_table = PieceTable::new(if large { 524_288 } else { 128 });
        let mut char_to_id = CharTable::new(if large { 65_536 } else { 128 });
        let mut merges = MergeTable::new(if large { 1_048_576 } else { 128 });
        let mut ascii_vocab_id = [u32::MAX; 128];
        let mut byte_token_ids = [u32::MAX; 256];
        let mut added_entries = Vec::new();
        let mut vocab_size = 0usize;
        let mut vocab_loaded = false;
        let mut deferred_merges_pos = None;

        let mut cursor = JsonCursor::new(data);
        let mut key_scratch = Vec::with_capacity(128);
        let mut val_scratch = Vec::with_capacity(128);

        cursor.expect(b'{')?;
        if cursor.peek()? != b'}' {
            loop {
                let top_key = cursor.read_str(&mut key_scratch)?;
                cursor.expect(b':')?;
                if top_key == b"added_tokens" {
                    parse_added_tokens(&mut cursor, &mut val_scratch, &mut added_entries)?;
                } else if top_key == b"model" {
                    cursor.expect(b'{')?;
                    if cursor.peek()? != b'}' {
                        loop {
                            let mkey = cursor.read_str(&mut key_scratch)?;
                            cursor.expect(b':')?;
                            if mkey == b"vocab" {
                                vocab_size = parse_vocab(
                                    &mut cursor,
                                    &mut val_scratch,
                                    &mut raw_bytes,
                                    &mut decoded_bytes,
                                    &mut decoded_spans,
                                    &mut piece_table,
                                    &mut ascii_vocab_id,
                                    &mut char_to_id,
                                    &mut byte_token_ids,
                                )?;
                                vocab_loaded = true;
                            } else if mkey == b"merges" {
                                if vocab_loaded {
                                    parse_merges(&mut cursor, &raw_bytes, &piece_table, &mut merges)?;
                                } else {
                                    deferred_merges_pos = Some(cursor.pos);
                                    cursor.skip_value()?;
                                }
                            } else {
                                cursor.skip_value()?;
                            }
                            match cursor.peek()? {
                                b',' => cursor.pos += 1,
                                b'}' => { cursor.pos += 1; break; }
                                other => return Err(format!("unexpected '{}' in model", other as char)),
                            }
                        }
                    } else {
                        cursor.pos += 1;
                    }
                } else {
                    cursor.skip_value()?;
                }
                match cursor.peek()? {
                    b',' => cursor.pos += 1,
                    b'}' => { cursor.pos += 1; break; }
                    other => return Err(format!("unexpected '{}' at top level", other as char)),
                }
            }
        }

        if !vocab_loaded || vocab_size == 0 {
            return Err("missing model.vocab in tokenizer.json".to_string());
        }
        if let Some(mpos) = deferred_merges_pos {
            cursor.pos = mpos;
            parse_merges(&mut cursor, &raw_bytes, &piece_table, &mut merges)?;
        }

        drop(piece_table);
        drop(raw_bytes);

        decoded_spans.truncate(vocab_size);
        let decoded_arena =
            String::from_utf8(decoded_bytes).map_err(|e| format!("invalid UTF-8 in vocab: {e}"))?;
        let metaspace_id = char_to_id
            .get('\u{2581}' as u32)
            .ok_or_else(|| "metaspace U+2581 missing from vocab".to_string())?;

        let mut ascii_init_id = [0u32; 128];
        for b in 0..128 {
            ascii_init_id[b] = if b == b' ' as usize {
                metaspace_id
            } else if ascii_vocab_id[b] != u32::MAX {
                ascii_vocab_id[b]
            } else {
                byte_token_ids[b]
            };
        }

        let mut byte_base = None;
        let mut id_to_byte = Vec::new();
        if byte_token_ids[0] != u32::MAX {
            let base = byte_token_ids[0];
            if byte_token_ids.iter().enumerate().all(|(b, &id)| id == base + b as u32) {
                byte_base = Some(base);
            } else {
                id_to_byte = vec![-1i16; vocab_size];
                for (b, &id) in byte_token_ids.iter().enumerate() {
                    if (id as usize) < vocab_size {
                        id_to_byte[id as usize] = b as i16;
                    }
                }
            }
        }

        let mut is_special = vec![false; vocab_size];
        let mut added_tokens = Vec::with_capacity(added_entries.len());
        let (mut bos_id, mut eos_id, mut eot_id) = (2u32, 1u32, 106u32);
        for (content, id, special) in added_entries {
            if special && (id as usize) < vocab_size {
                is_special[id as usize] = true;
            }
            match content.as_str() {
                "<bos>" => bos_id = id,
                "<eos>" => eos_id = id,
                "<turn|>" => eot_id = id,
                _ => {}
            }
            added_tokens.push((content, id));
        }
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut added_first_byte = [false; 256];
        let mut all_added_start_with_lt = !added_tokens.is_empty();
        for (pat, _) in &added_tokens {
            if let Some(&first) = pat.as_bytes().first() {
                added_first_byte[first as usize] = true;
                if first != b'<' {
                    all_added_start_with_lt = false;
                }
            }
        }

        Ok(Self {
            vocab_size,
            decoded_arena,
            decoded_spans,
            ascii_init_id,
            char_to_id,
            byte_token_ids,
            byte_base,
            id_to_byte,
            merges,
            added_tokens,
            added_first_byte,
            all_added_start_with_lt,
            is_special,
            bos_id,
            eos_id,
            eot_id,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize { self.vocab_size }

    #[inline]
    pub fn merges_count(&self) -> usize { self.merges.len }

    #[inline]
    pub fn added_tokens_count(&self) -> usize { self.added_tokens.len() }

    #[inline]
    pub fn bos_token_id(&self) -> u32 { self.bos_id }

    #[inline]
    pub fn eos_token_id(&self) -> u32 { self.eos_id }

    #[inline]
    pub fn eot_token_id(&self) -> u32 { self.eot_id }

    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    #[inline]
    pub fn id_to_decoded(&self, id: u32) -> &str {
        match self.decoded_spans.get(id as usize) {
            Some(&(s, e)) => &self.decoded_arena[s as usize..e as usize],
            None => "",
        }
    }

    #[inline(always)]
    fn byte_of_id(&self, id: u32) -> Option<u8> {
        if let Some(base) = self.byte_base {
            return (id >= base && id < base + 256).then(|| (id - base) as u8);
        }
        self.id_to_byte.get(id as usize).and_then(|&v| (v >= 0).then(|| v as u8))
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let bytes = text.as_bytes();
        let mut chunk_start = 0usize;
        let mut i = 0usize;

        while i < bytes.len() {
            if self.all_added_start_with_lt {
                match bytes[i..].iter().position(|&b| b == b'<') {
                    Some(rel) => i += rel,
                    None => break,
                }
            } else if !self.added_first_byte[bytes[i] as usize] {
                i += 1;
                continue;
            }

            let tail = &bytes[i..];
            let matched = self
                .added_tokens
                .iter()
                .find(|(pat, _)| tail.starts_with(pat.as_bytes()))
                .map(|(pat, tid)| (pat.len(), *tid));
            if let Some((plen, tid)) = matched {
                if i > chunk_start {
                    self.encode_plain_chunk(&text[chunk_start..i], &mut out);
                }
                out.push(tid);
                i += plen;
                chunk_start = i;
            } else {
                i += 1;
            }
        }

        if chunk_start < bytes.len() {
            self.encode_plain_chunk(&text[chunk_start..], &mut out);
        }
        out
    }

    fn encode_plain_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let bytes = chunk.as_bytes();
        let mut syms: Vec<Sym> = Vec::with_capacity(bytes.len());
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b < 128 {
                let idx = syms.len() as i32;
                syms.push(Sym { id: self.ascii_init_id[b as usize], prev: idx - 1, next: idx + 1, alive: true });
                i += 1;
            } else {
                let ch = chunk[i..].chars().next().unwrap();
                let clen = ch.len_utf8();
                if let Some(id) = self.char_to_id.get(ch as u32) {
                    let idx = syms.len() as i32;
                    syms.push(Sym { id, prev: idx - 1, next: idx + 1, alive: true });
                } else {
                    for &utf8_b in &bytes[i..i + clen] {
                        let idx = syms.len() as i32;
                        syms.push(Sym { id: self.byte_token_ids[utf8_b as usize], prev: idx - 1, next: idx + 1, alive: true });
                    }
                }
                i += clen;
            }
        }

        let n = syms.len();
        if n == 0 {
            return;
        }
        syms[n - 1].next = -1;
        if n == 1 {
            out.push(syms[0].id);
            return;
        }
        if n == 2 {
            let key = ((syms[0].id as u64) << 32) | (syms[1].id as u64);
            if let Some((_, new_id)) = self.merges.get(key) {
                out.push(new_id);
            } else {
                out.push(syms[0].id);
                out.push(syms[1].id);
            }
            return;
        }

        let mut heap: BinaryHeap<MergeCand> = BinaryHeap::with_capacity(n);
        for j in 0..(n - 1) {
            let key = ((syms[j].id as u64) << 32) | (syms[j + 1].id as u64);
            if let Some((rank, new_id)) = self.merges.get(key) {
                heap.push(MergeCand::new(rank, j as u32, new_id));
            }
        }

        while let Some(top) = heap.pop() {
            let pos = top.pos();
            if !syms[pos].alive {
                continue;
            }
            let rpos_i = syms[pos].next;
            if rpos_i < 0 {
                continue;
            }
            let rpos = rpos_i as usize;
            if !syms[rpos].alive {
                continue;
            }

            let key = ((syms[pos].id as u64) << 32) | (syms[rpos].id as u64);
            match self.merges.get(key) {
                Some((r, _)) if r == top.rank() => {}
                _ => continue,
            }

            syms[pos].id = top.new_id;
            syms[rpos].alive = false;
            let rrpos_i = syms[rpos].next;
            syms[pos].next = rrpos_i;
            if rrpos_i >= 0 {
                syms[rrpos_i as usize].prev = pos as i32;
            }

            let lpos_i = syms[pos].prev;
            if lpos_i >= 0 {
                let lpos = lpos_i as usize;
                let lkey = ((syms[lpos].id as u64) << 32) | (syms[pos].id as u64);
                if let Some((rank, new_id)) = self.merges.get(lkey) {
                    heap.push(MergeCand::new(rank, lpos as u32, new_id));
                }
            }
            if rrpos_i >= 0 {
                let rrpos = rrpos_i as usize;
                let rkey = ((syms[pos].id as u64) << 32) | (syms[rrpos].id as u64);
                if let Some((rank, new_id)) = self.merges.get(rkey) {
                    heap.push(MergeCand::new(rank, pos as u32, new_id));
                }
            }
        }

        let mut cur: i32 = 0;
        while cur >= 0 {
            let s = syms[cur as usize];
            out.push(s.id);
            cur = s.next;
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut out = String::with_capacity(ids.len() * 4);
        let mut byte_buf: Vec<u8> = Vec::new();
        for &id in ids {
            let idx = id as usize;
            if idx >= self.vocab_size || (skip_special_tokens && self.is_special[idx]) {
                continue;
            }
            if let Some(b) = self.byte_of_id(id) {
                byte_buf.push(b);
            } else {
                flush_bytes(&mut byte_buf, &mut out);
                out.push_str(self.id_to_decoded(id));
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        out
    }

    pub fn decode_stream_step(&self, state: &mut StreamDecoder, id: u32) -> String {
        let idx = id as usize;
        if idx >= self.vocab_size || (state.skip_special_tokens && self.is_special[idx]) {
            return String::new();
        }
        if let Some(b) = self.byte_of_id(id) {
            state.pending_bytes.push(b);
            match std::str::from_utf8(&state.pending_bytes) {
                Ok(s) => {
                    let out = s.to_string();
                    state.pending_bytes.clear();
                    out
                }
                Err(e) if e.error_len().is_none() => String::new(),
                Err(_) => {
                    let count = state.pending_bytes.len();
                    state.pending_bytes.clear();
                    "\u{FFFD}".repeat(count)
                }
            }
        } else {
            let mut out = self.decode_stream_flush(state);
            out.push_str(self.id_to_decoded(id));
            out
        }
    }

    pub fn decode_stream_flush(&self, state: &mut StreamDecoder) -> String {
        if state.pending_bytes.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        flush_bytes(&mut state.pending_bytes, &mut out);
        out
    }

    pub fn strip_thinking(text: &str) -> String {
        let mut result = String::with_capacity(text.len());
        for part in text.split("<channel|>") {
            match part.find("<|channel>") {
                Some(pos) => result.push_str(&part[..pos]),
                None => result.push_str(part),
            }
        }
        result.trim().to_string()
    }

    pub fn render_chat(messages: &[ChatMessage], enable_thinking: bool) -> String {
        Self::render_chat_with_options(messages, enable_thinking, true)
    }

    pub fn render_chat_with_options(
        messages: &[ChatMessage],
        enable_thinking: bool,
        add_generation_prompt: bool,
    ) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("<bos>");

        let has_sys = messages
            .first()
            .is_some_and(|m| m.role == "system" || m.role == "developer");
        let mut loop_messages = messages;

        if enable_thinking || has_sys {
            out.push_str("<|turn>system\n");
            if enable_thinking {
                out.push_str("<|think|>\n");
            }
            if has_sys {
                out.push_str(messages[0].content.trim());
                loop_messages = &messages[1..];
            }
            out.push_str("<turn|>\n");
        }

        let mut last_user_idx: isize = -1;
        for (i, m) in loop_messages.iter().enumerate() {
            if m.role == "user" {
                last_user_idx = i as isize;
            }
        }

        let mut prev_role: Option<&str> = None;
        for (idx, msg) in loop_messages.iter().enumerate() {
            if msg.role == "tool" {
                continue;
            }
            let role = if msg.role == "assistant" { "model" } else { msg.role.as_str() };
            if !(role == "model" && prev_role == Some("assistant")) {
                out.push_str("<|turn>");
                out.push_str(role);
                out.push('\n');
            }
            if let Some(ref reasoning) = msg.reasoning {
                if !reasoning.is_empty() && (idx as isize) > last_user_idx {
                    out.push_str("<|channel>thought\n");
                    out.push_str(reasoning);
                    out.push_str("\n<channel|>");
                }
            }
            if role == "model" {
                out.push_str(&Self::strip_thinking(&msg.content));
            } else {
                out.push_str(msg.content.trim());
            }
            let next_role = loop_messages[idx + 1..]
                .iter()
                .find(|m| m.role != "tool")
                .map(|m| m.role.as_str());
            if !(role == "model" && next_role == Some("assistant")) {
                out.push_str("<turn|>\n");
            }
            prev_role = Some(msg.role.as_str());
        }

        if add_generation_prompt {
            out.push_str("<|turn>model\n");
            if !enable_thinking {
                out.push_str("<|channel>thought\n<channel|>");
            }
        }
        out
    }
}

#[inline]
fn flush_bytes(byte_buf: &mut Vec<u8>, out: &mut String) {
    if byte_buf.is_empty() {
        return;
    }
    match std::str::from_utf8(byte_buf) {
        Ok(s) => out.push_str(s),
        Err(_) => {
            for _ in 0..byte_buf.len() {
                out.push('\u{FFFD}');
            }
        }
    }
    byte_buf.clear();
}

fn parse_added_tokens(
    cursor: &mut JsonCursor<'_>,
    scratch: &mut Vec<u8>,
    out: &mut Vec<(String, u32, bool)>,
) -> Result<(), String> {
    cursor.expect(b'[')?;
    if cursor.peek()? == b']' {
        cursor.pos += 1;
        return Ok(());
    }
    let mut key_buf = Vec::with_capacity(32);
    loop {
        cursor.expect(b'{')?;
        let (mut id, mut content, mut special) = (u32::MAX, String::new(), false);
        if cursor.peek()? != b'}' {
            loop {
                let k = cursor.read_str(&mut key_buf)?;
                cursor.expect(b':')?;
                if k == b"id" {
                    id = cursor.read_u32()?;
                } else if k == b"content" {
                    let s = cursor.read_str(scratch)?;
                    content = std::str::from_utf8(s)
                        .map_err(|e| format!("invalid added_token UTF-8: {e}"))?
                        .to_string();
                } else if k == b"special" {
                    special = cursor.read_bool()?;
                } else {
                    cursor.skip_value()?;
                }
                match cursor.peek()? {
                    b',' => cursor.pos += 1,
                    b'}' => { cursor.pos += 1; break; }
                    other => return Err(format!("unexpected '{}' in added_tokens item", other as char)),
                }
            }
        } else {
            cursor.pos += 1;
        }
        if id != u32::MAX {
            out.push((content, id, special));
        }
        match cursor.peek()? {
            b',' => cursor.pos += 1,
            b']' => { cursor.pos += 1; return Ok(()); }
            other => return Err(format!("unexpected '{}' in added_tokens", other as char)),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_vocab(
    cursor: &mut JsonCursor<'_>,
    scratch: &mut Vec<u8>,
    raw_bytes: &mut Vec<u8>,
    decoded_bytes: &mut Vec<u8>,
    decoded_spans: &mut Vec<(u32, u32)>,
    piece_table: &mut PieceTable,
    ascii_vocab_id: &mut [u32; 128],
    char_to_id: &mut CharTable,
    byte_token_ids: &mut [u32; 256],
) -> Result<usize, String> {
    cursor.expect(b'{')?;
    if cursor.peek()? == b'}' {
        cursor.pos += 1;
        return Ok(0);
    }
    let mut vocab_size = 0usize;
    loop {
        let piece = cursor.read_str(scratch)?;
        cursor.expect(b':')?;
        let id = cursor.read_u32()?;
        let uid = id as usize;
        vocab_size = vocab_size.max(uid + 1);
        if uid >= decoded_spans.len() {
            decoded_spans.resize((uid + 1).next_power_of_two(), (0, 0));
        }

        let r_start = raw_bytes.len() as u32;
        raw_bytes.extend_from_slice(piece);
        piece_table.insert(piece, r_start, id, raw_bytes);

        let d_start = decoded_bytes.len() as u32;
        push_replace_metaspace(piece, decoded_bytes);
        decoded_spans[uid] = (d_start, decoded_bytes.len() as u32);

        let plen = piece.len();
        if plen == 1 && piece[0] < 128 {
            ascii_vocab_id[piece[0] as usize] = id;
        } else if (2..=4).contains(&plen) && piece[0] >= 0xC0 {
            if let Some(ch) = decode_single_non_ascii_char(piece) {
                char_to_id.insert(ch, id);
            }
        } else if plen == 6
            && piece[0] == b'<'
            && piece[1] == b'0'
            && piece[2] == b'x'
            && piece[5] == b'>'
        {
            if let (Some(hi), Some(lo)) = (hex_val(piece[3]), hex_val(piece[4])) {
                byte_token_ids[((hi << 4) | lo) as usize] = id;
            }
        }

        match cursor.peek()? {
            b',' => cursor.pos += 1,
            b'}' => { cursor.pos += 1; return Ok(vocab_size); }
            other => return Err(format!("unexpected '{}' in vocab", other as char)),
        }
    }
}

#[inline(always)]
fn parse_merge_pair(
    c: &mut JsonCursor<'_>,
    scratch: &mut Vec<u8>,
    concat: &mut Vec<u8>,
    raw_bytes: &[u8],
    piece_table: &PieceTable,
) -> Result<(u64, u32), String> {
    let first = c.peek()?;
    let (l_id, r_id) = if first == b'[' {
        c.pos += 1;
        let left = c.read_str(scratch)?;
        let l_id = piece_table.get(left, raw_bytes).ok_or_else(|| "merge left missing".to_string())?;
        concat.clear();
        concat.extend_from_slice(left);
        c.expect(b',')?;
        let right = c.read_str(scratch)?;
        let r_id = piece_table.get(right, raw_bytes).ok_or_else(|| "merge right missing".to_string())?;
        concat.extend_from_slice(right);
        c.expect(b']')?;
        (l_id, r_id)
    } else if first == b'"' {
        let pair = c.read_str(scratch)?;
        let sep = pair.iter().position(|&b| b == b' ').ok_or_else(|| "invalid merge pair".to_string())?;
        let left = &pair[..sep];
        let right = &pair[sep + 1..];
        let l_id = piece_table.get(left, raw_bytes).ok_or_else(|| "merge left missing".to_string())?;
        let r_id = piece_table.get(right, raw_bytes).ok_or_else(|| "merge right missing".to_string())?;
        concat.clear();
        concat.extend_from_slice(left);
        concat.extend_from_slice(right);
        (l_id, r_id)
    } else {
        return Err(format!("unexpected '{}' in merges", first as char));
    };
    let merged_id = piece_table.get(concat, raw_bytes).ok_or_else(|| "merge result missing".to_string())?;
    Ok((((l_id as u64) << 32) | (r_id as u64), merged_id))
}

fn find_next_merge_entry(data: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    let len = data.len();
    while i < len {
        if data[i] == b'\n' {
            i += 1;
            while i < len && matches!(data[i], b' ' | b'\t' | b'\r') {
                i += 1;
            }
            if i < len && data[i] == b'[' {
                return Some(i);
            }
        } else {
            i += 1;
        }
    }
    None
}

fn parse_merge_chunk(
    data: &[u8],
    start: usize,
    limit: usize,
    raw_bytes: &[u8],
    piece_table: &PieceTable,
) -> Result<(Vec<(u64, u32)>, Option<usize>, usize), String> {
    let mut c = JsonCursor { data, pos: start };
    let mut pairs = Vec::with_capacity((limit - start) / 40 + 16);
    let mut scratch = Vec::with_capacity(128);
    let mut concat = Vec::with_capacity(128);
    loop {
        pairs.push(parse_merge_pair(&mut c, &mut scratch, &mut concat, raw_bytes, piece_table)?);
        match c.peek()? {
            b',' => {
                c.pos += 1;
                c.skip_ws();
                if c.pos >= limit {
                    return Ok((pairs, None, c.pos));
                }
            }
            b']' => {
                c.pos += 1;
                return Ok((pairs, Some(c.pos), c.pos));
            }
            other => return Err(format!("unexpected '{}' in merge chunk", other as char)),
        }
    }
}

fn parse_merges(
    cursor: &mut JsonCursor<'_>,
    raw_bytes: &[u8],
    piece_table: &PieceTable,
    merges: &mut MergeTable,
) -> Result<(), String> {
    cursor.expect(b'[')?;
    if cursor.peek()? == b']' {
        cursor.pos += 1;
        return Ok(());
    }
    let body_start = cursor.pos;
    let data = cursor.data;
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8);

    if n_threads > 1 && data.len() - body_start >= 512 * 1024 && data[body_start] == b'[' {
        let mut starts = Vec::with_capacity(n_threads);
        starts.push(body_start);
        let remaining = data.len() - body_start;
        for t in 1..n_threads {
            let approx = body_start + (t * remaining) / n_threads;
            if let Some(p) = find_next_merge_entry(data, approx) {
                if p > *starts.last().unwrap() {
                    starts.push(p);
                }
            }
        }
        if starts.len() >= 2 {
            let results: Vec<_> = thread::scope(|s| {
                let handles: Vec<_> = (0..starts.len())
                    .map(|t| {
                        let st = starts[t];
                        let lim = starts.get(t + 1).copied().unwrap_or(data.len());
                        s.spawn(move || parse_merge_chunk(data, st, lim, raw_bytes, piece_table))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| Err("worker panic".to_string())))
                    .collect()
            });

            let mut end_pos = None;
            let mut valid_count = 0usize;
            let mut ok = true;
            for (t, res) in results.iter().enumerate() {
                match res {
                    Ok((_, Some(ep), _)) => {
                        end_pos = Some(*ep);
                        valid_count = t + 1;
                        break;
                    }
                    Ok((_, None, stopped)) => {
                        if t + 1 >= starts.len() || *stopped != starts[t + 1] {
                            ok = false;
                            break;
                        }
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }

            if ok {
                if let Some(ep) = end_pos {
                    let mut rank: u32 = 0;
                    for res in results.into_iter().take(valid_count) {
                        let (pairs, _, _) = res?;
                        for (key, merged_id) in pairs {
                            merges.insert(key, rank, merged_id);
                            rank += 1;
                        }
                    }
                    cursor.pos = ep;
                    return Ok(());
                }
            }
        }
    }

    cursor.pos = body_start;
    let mut scratch = Vec::with_capacity(128);
    let mut concat = Vec::with_capacity(128);
    let mut rank: u32 = 0;
    loop {
        let (key, merged_id) =
            parse_merge_pair(cursor, &mut scratch, &mut concat, raw_bytes, piece_table)?;
        merges.insert(key, rank, merged_id);
        rank += 1;
        match cursor.peek()? {
            b',' => cursor.pos += 1,
            b']' => { cursor.pos += 1; return Ok(()); }
            other => return Err(format!("unexpected '{}' in merges", other as char)),
        }
    }
}

pub const DEFAULT_MODEL_REPO_DIR: &str = "models--google--gemma-4-26B-A4B-it";
pub const GEMMA4_BOS_TOKEN_ID: u32 = 2;
pub const GEMMA4_EOS_TOKEN_IDS: [u32; 3] = [1, 106, 50];
pub const GEMMA4_STOP_TOKEN_IDS: [u32; 2] = [1, 106];
pub const BENCH_DEFAULT_PROMPT: &str = "[Bench-b1-0] Write a detailed technical overview about tensor core matrix multiplication covering architecture, memory hierarchy, scheduling, and optimization strategies.";

#[derive(Debug, Clone, PartialEq)]
pub struct CliConfig {
    pub model: String,
    pub prompt: Option<String>,
    pub prompts: Vec<String>,
    pub prompts_file: Option<String>,
    pub system: Option<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub ignore_eos: bool,
    pub enable_thinking: bool,
    pub stream: bool,
    pub bench: bool,
    pub bench_dp: bool,
    pub dump_dir: Option<String>,
    pub gpu: i32,
    pub gpus: Vec<i32>,
    pub numa_pin: bool,
    pub batch_size: usize,
    pub no_graph: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliError {
    Help(String),
    UnknownFlag(String),
    MissingValue(String),
    InvalidValue {
        flag: String,
        value: String,
        reason: String,
    },
    UnexpectedPositional(String),
    ModelNotFound(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Help(msg) => write!(f, "{}", msg),
            CliError::UnknownFlag(flag) => write!(f, "unknown flag: {}", flag),
            CliError::MissingValue(flag) => write!(f, "missing value for flag: {}", flag),
            CliError::InvalidValue {
                flag,
                value,
                reason,
            } => write!(f, "invalid value '{}' for {}: {}", value, flag, reason),
            CliError::UnexpectedPositional(arg) => {
                write!(f, "unexpected positional argument: {}", arg)
            }
            CliError::ModelNotFound(msg) => write!(f, "model not found: {}", msg),
        }
    }
}

impl std::error::Error for CliError {}

pub fn usage_string() -> String {
    [
        "Usage: gemma4-engine [OPTIONS]",
        "  --model <path>        Model snapshot directory (default: auto-locate google/gemma-4-26B-A4B-it)",
        "  --prompt <text>       User prompt text (repeatable for batched generation)",
        "  --prompts-file <path> Newline-delimited prompts file for batched generation",
        "  --system <text>       Optional system prompt text",
        "  --max-tokens <n>      Maximum tokens to generate (default: 256)",
        "  --temperature <f32>   Sampling temperature; 0.0 for greedy (default: 0.0)",
        "  --top-p <f32>         Nucleus sampling cumulative probability in (0, 1] (default: 0.95)",
        "  --top-k <usize>       Top-k cutoff; 0 disables top-k (default: 64)",
        "  --seed <u64>          RNG seed (default: 42)",
        "  --ignore-eos          Ignore EOS stop tokens during generation",
        "  --enable-thinking     Enable Gemma 4 thinking channel in prompt template",
        "  --stream              Stream decoded tokens to stdout as generated",
        "  --bench               Run throughput and latency benchmark suite",
        "  --bench-dp            Run multi-GPU data-parallel benchmark (emits DP_BENCH_JSON)",
        "  --dump-dir <dir>      Dump prefill activation tensors (.f32/.i32) to directory",
        "  --gpu <id>            Single CUDA device index (default: 0)",
        "  --gpus <id,id,...>    Comma-separated CUDA device IDs (default: 0; e.g. 0,1)",
        "  --no-numa-pin         Disable NUMA CPU affinity pinning on GPU worker threads",
        "  --batch-size <n>      Batch size for generation or benchmark (default: 1)",
        "  --no-graph            Disable CUDA graph capture and replay",
        "  -h, --help            Print this help message",
    ]
    .join("\n")
}

pub fn parse_gpu_list(spec: &str) -> Result<Vec<i32>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("gpu list must not be empty".to_string());
    }
    let mut gpus = Vec::new();
    for item in trimmed.split(',') {
        let token = item.trim();
        let id = token
            .parse::<i32>()
            .map_err(|_| format!("invalid GPU ordinal '{token}'"))?;
        if id < 0 {
            return Err(format!("GPU ordinal must be >= 0, got {id}"));
        }
        if gpus.contains(&id) {
            return Err(format!("duplicate GPU ordinal {id}"));
        }
        gpus.push(id);
    }
    Ok(gpus)
}

pub fn find_model_in_hub_dir(hub_dir: &Path) -> Option<PathBuf> {
    let repo_dir = hub_dir.join(DEFAULT_MODEL_REPO_DIR);
    if !repo_dir.is_dir() {
        return None;
    }
    let snapshots_dir = repo_dir.join("snapshots");
    let ref_main = repo_dir.join("refs").join("main");
    if let Ok(rev) = fs::read_to_string(&ref_main) {
        let rev_trimmed = rev.trim();
        if !rev_trimmed.is_empty() {
            let candidate = snapshots_dir.join(rev_trimmed);
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }
    let entries = fs::read_dir(&snapshots_dir).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    if let Some(with_cfg) = dirs.iter().find(|p| p.join("config.json").is_file()) {
        return Some(with_cfg.clone());
    }
    dirs.into_iter().next()
}

pub fn resolve_default_model_path() -> Result<String, CliError> {
    let mut search_roots: Vec<PathBuf> = Vec::new();
    if let Ok(hub_cache) = env::var("HUGGINGFACE_HUB_CACHE") {
        if !hub_cache.is_empty() {
            search_roots.push(PathBuf::from(hub_cache));
        }
    }
    if let Ok(hf_home) = env::var("HF_HOME") {
        if !hf_home.is_empty() {
            search_roots.push(PathBuf::from(hf_home).join("hub"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.is_empty() {
            search_roots.push(PathBuf::from(home).join(".cache").join("huggingface").join("hub"));
        }
    }
    for root in &search_roots {
        if let Some(found) = find_model_in_hub_dir(root) {
            return Ok(found.to_string_lossy().into_owned());
        }
    }
    let searched = search_roots
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(", ");
    Err(CliError::ModelNotFound(format!(
        "could not locate {} in [{}]; pass --model <path>",
        DEFAULT_MODEL_REPO_DIR, searched
    )))
}

fn split_flag_arg(arg: &str) -> (&str, Option<&str>) {
    if let Some(eq_idx) = arg.find('=') {
        (&arg[..eq_idx], Some(&arg[eq_idx + 1..]))
    } else {
        (arg, None)
    }
}

fn take_value<'a>(
    flag: &str,
    inline: Option<&'a str>,
    args: &'a [String],
    idx: &mut usize,
) -> Result<&'a str, CliError> {
    if let Some(v) = inline {
        return Ok(v);
    }
    if *idx + 1 >= args.len() {
        return Err(CliError::MissingValue(flag.to_string()));
    }
    *idx += 1;
    Ok(args[*idx].as_str())
}

fn reject_inline_value(flag: &str, inline: Option<&str>) -> Result<(), CliError> {
    if let Some(v) = inline {
        return Err(CliError::InvalidValue {
            flag: flag.to_string(),
            value: v.to_string(),
            reason: "boolean flag does not accept a value".to_string(),
        });
    }
    Ok(())
}

impl CliConfig {
    pub fn parse_env() -> Result<Self, CliError> {
        let args: Vec<String> = env::args().skip(1).collect();
        Self::parse_args(args)
    }

    pub fn parse_args<I, S>(iter: I) -> Result<Self, CliError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let args: Vec<String> = iter.into_iter().map(Into::into).collect();
        let mut model: Option<String> = None;
        let mut prompt: Option<String> = None;
        let mut prompts: Vec<String> = Vec::new();
        let mut prompts_file: Option<String> = None;
        let mut system: Option<String> = None;
        let mut max_tokens: usize = 256;
        let mut temperature: f32 = 0.0;
        let mut top_p: f32 = 0.95;
        let mut top_k: usize = 64;
        let mut seed: u64 = 42;
        let mut ignore_eos = false;
        let mut enable_thinking = false;
        let mut stream = false;
        let mut bench = false;
        let mut bench_dp = false;
        let mut dump_dir: Option<String> = None;
        let mut gpu: i32 = 0;
        let mut gpus: Vec<i32> = vec![0];
        let mut numa_pin = true;
        let mut batch_size: usize = 1;
        let mut no_graph = false;

        let mut i = 0usize;
        while i < args.len() {
            let raw = args[i].as_str();
            let (flag, inline) = split_flag_arg(raw);
            match flag {
                "-h" | "--help" => {
                    return Err(CliError::Help(usage_string()));
                }
                "--model" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    if v.is_empty() {
                        return Err(CliError::InvalidValue {
                            flag: flag.to_string(),
                            value: v.to_string(),
                            reason: "path must not be empty".to_string(),
                        });
                    }
                    model = Some(v.to_string());
                }
                "--prompt" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    if prompt.is_none() {
                        prompt = Some(v.to_string());
                    }
                    prompts.push(v.to_string());
                }
                "--prompts-file" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    if v.is_empty() {
                        return Err(CliError::InvalidValue {
                            flag: flag.to_string(),
                            value: v.to_string(),
                            reason: "path must not be empty".to_string(),
                        });
                    }
                    prompts_file = Some(v.to_string());
                }
                "--system" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    system = Some(v.to_string());
                }
                "--max-tokens" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    max_tokens = v.parse::<usize>().map_err(|_| CliError::InvalidValue {
                        flag: flag.to_string(),
                        value: v.to_string(),
                        reason: "expected unsigned integer".to_string(),
                    })?;
                }
                "--temperature" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    let parsed = v.parse::<f32>().map_err(|_| CliError::InvalidValue {
                        flag: flag.to_string(),
                        value: v.to_string(),
                        reason: "expected f32".to_string(),
                    })?;
                    if !parsed.is_finite() || parsed < 0.0 {
                        return Err(CliError::InvalidValue {
                            flag: flag.to_string(),
                            value: v.to_string(),
                            reason: "temperature must be finite and >= 0.0".to_string(),
                        });
                    }
                    temperature = parsed;
                }
                "--top-p" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    let parsed = v.parse::<f32>().map_err(|_| CliError::InvalidValue {
                        flag: flag.to_string(),
                        value: v.to_string(),
                        reason: "expected f32".to_string(),
                    })?;
                    if !parsed.is_finite() || parsed <= 0.0 || parsed > 1.0 {
                        return Err(CliError::InvalidValue {
                            flag: flag.to_string(),
                            value: v.to_string(),
                            reason: "top-p must be in (0.0, 1.0]".to_string(),
                        });
                    }
                    top_p = parsed;
                }
                "--top-k" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    top_k = v.parse::<usize>().map_err(|_| CliError::InvalidValue {
                        flag: flag.to_string(),
                        value: v.to_string(),
                        reason: "expected unsigned integer".to_string(),
                    })?;
                }
                "--seed" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    seed = v.parse::<u64>().map_err(|_| CliError::InvalidValue {
                        flag: flag.to_string(),
                        value: v.to_string(),
                        reason: "expected u64".to_string(),
                    })?;
                }
                "--ignore-eos" => {
                    reject_inline_value(flag, inline)?;
                    ignore_eos = true;
                }
                "--enable-thinking" => {
                    reject_inline_value(flag, inline)?;
                    enable_thinking = true;
                }
                "--stream" => {
                    reject_inline_value(flag, inline)?;
                    stream = true;
                }
                "--bench" => {
                    reject_inline_value(flag, inline)?;
                    bench = true;
                }
                "--bench-dp" => {
                    reject_inline_value(flag, inline)?;
                    bench_dp = true;
                }
                "--dump-dir" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    if v.is_empty() {
                        return Err(CliError::InvalidValue {
                            flag: flag.to_string(),
                            value: v.to_string(),
                            reason: "directory path must not be empty".to_string(),
                        });
                    }
                    dump_dir = Some(v.to_string());
                }
                "--gpu" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    let parsed = v.parse::<i32>().map_err(|_| CliError::InvalidValue {
                        flag: flag.to_string(),
                        value: v.to_string(),
                        reason: "expected non-negative integer".to_string(),
                    })?;
                    if parsed < 0 {
                        return Err(CliError::InvalidValue {
                            flag: flag.to_string(),
                            value: v.to_string(),
                            reason: "gpu id must be >= 0".to_string(),
                        });
                    }
                    gpu = parsed;
                    gpus = vec![parsed];
                }
                "--gpus" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    let parsed = parse_gpu_list(v).map_err(|reason| CliError::InvalidValue {
                        flag: flag.to_string(),
                        value: v.to_string(),
                        reason,
                    })?;
                    gpu = parsed[0];
                    gpus = parsed;
                }
                "--no-numa-pin" => {
                    reject_inline_value(flag, inline)?;
                    numa_pin = false;
                }
                "--batch-size" => {
                    let v = take_value(flag, inline, &args, &mut i)?;
                    let parsed = v.parse::<usize>().map_err(|_| CliError::InvalidValue {
                        flag: flag.to_string(),
                        value: v.to_string(),
                        reason: "expected positive integer".to_string(),
                    })?;
                    if parsed == 0 {
                        return Err(CliError::InvalidValue {
                            flag: flag.to_string(),
                            value: v.to_string(),
                            reason: "batch-size must be >= 1".to_string(),
                        });
                    }
                    batch_size = parsed;
                }
                "--no-graph" => {
                    reject_inline_value(flag, inline)?;
                    no_graph = true;
                }
                other => {
                    if other.starts_with('-') {
                        return Err(CliError::UnknownFlag(other.to_string()));
                    }
                    return Err(CliError::UnexpectedPositional(other.to_string()));
                }
            }
            i += 1;
        }

        let resolved_model = match model {
            Some(m) => m,
            None => resolve_default_model_path()?,
        };

        Ok(CliConfig {
            model: resolved_model,
            prompt,
            prompts,
            prompts_file,
            system,
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            ignore_eos,
            enable_thinking,
            stream,
            bench,
            bench_dp,
            dump_dir,
            gpu,
            gpus,
            numa_pin,
            batch_size,
            no_graph,
        })
    }

    pub fn sampling_config(&self) -> SamplingConfig {
        SamplingConfig {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            seed: self.seed,
        }
    }
}

pub fn is_eos_token(token_id: u32, ignore_eos: bool) -> bool {
    if ignore_eos {
        return false;
    }
    GEMMA4_EOS_TOKEN_IDS.contains(&token_id)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0f32 / ((1u32 << 24) as f32))
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0f64 / ((1u64 << 53) as f64))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let init_state = sm.next_u64();
        let init_seq = sm.next_u64();
        Self::new(init_state, init_seq)
    }

    pub fn new(init_state: u64, init_seq: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (init_seq << 1) | 1,
        };
        let _ = rng.next_u32();
        rng.state = rng.state.wrapping_add(init_state);
        let _ = rng.next_u32();
        rng
    }

    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6364136223846793005u64)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    pub fn next_u64(&mut self) -> u64 {
        let hi = self.next_u32() as u64;
        let lo = self.next_u32() as u64;
        (hi << 32) | lo
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * (1.0f32 / ((1u32 << 24) as f32))
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0f64 / ((1u64 << 53) as f64))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            top_k: 64,
            seed: 42,
        }
    }
}

#[inline]
fn is_better_candidate(a: (f32, usize), b: (f32, usize)) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 < b.1)
}

#[inline]
fn is_worse_candidate(a: (f32, usize), b: (f32, usize)) -> bool {
    is_better_candidate(b, a)
}

fn sift_up_min_heap(heap: &mut [(f32, usize)], mut pos: usize) {
    while pos > 0 {
        let parent = (pos - 1) >> 1;
        if is_worse_candidate(heap[pos], heap[parent]) {
            heap.swap(pos, parent);
            pos = parent;
        } else {
            break;
        }
    }
}

fn sift_down_min_heap(heap: &mut [(f32, usize)], mut pos: usize) {
    let len = heap.len();
    loop {
        let left = (pos << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let worst = if right < len && is_worse_candidate(heap[right], heap[left]) {
            right
        } else {
            left
        };
        if is_worse_candidate(heap[worst], heap[pos]) {
            heap.swap(pos, worst);
            pos = worst;
        } else {
            break;
        }
    }
}

pub fn argmax(logits: &[f32]) -> usize {
    assert!(!logits.is_empty());
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut found = false;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_nan() && (!found || val > best_val) {
            best_val = val;
            best_idx = idx;
            found = true;
        }
    }
    best_idx
}

pub struct Sampler {
    config: SamplingConfig,
    rng: Pcg32,
    candidates: Vec<(f32, usize)>,
    probs: Vec<(usize, f64)>,
}

impl Sampler {
    pub fn new(config: SamplingConfig) -> Self {
        Self {
            rng: Pcg32::from_seed(config.seed),
            config,
            candidates: Vec::new(),
            probs: Vec::new(),
        }
    }

    pub fn config(&self) -> SamplingConfig {
        self.config
    }

    pub fn reset_seed(&mut self, seed: u64) {
        self.config.seed = seed;
        self.rng = Pcg32::from_seed(seed);
    }

    fn fill_candidates(&mut self, logits: &[f32], sort_descending: bool) {
        self.candidates.clear();
        let k = self.config.top_k;
        if k > 0 && k < logits.len() {
            if self.candidates.capacity() < k {
                self.candidates.reserve(k - self.candidates.capacity());
            }
            for (idx, &val) in logits.iter().enumerate() {
                if val.is_nan() {
                    continue;
                }
                let entry = (val, idx);
                if self.candidates.len() < k {
                    let pos = self.candidates.len();
                    self.candidates.push(entry);
                    sift_up_min_heap(&mut self.candidates, pos);
                } else if is_better_candidate(entry, self.candidates[0]) {
                    self.candidates[0] = entry;
                    sift_down_min_heap(&mut self.candidates, 0);
                }
            }
        } else {
            if self.candidates.capacity() < logits.len() {
                self.candidates
                    .reserve(logits.len() - self.candidates.capacity());
            }
            for (idx, &val) in logits.iter().enumerate() {
                if !val.is_nan() {
                    self.candidates.push((val, idx));
                }
            }
        }

        if sort_descending {
            self.candidates.sort_by(|a, b| {
                if is_better_candidate(*a, *b) {
                    Ordering::Less
                } else if is_better_candidate(*b, *a) {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            });
        }
    }

    fn build_distribution(&mut self, logits: &[f32], force_sort: bool) {
        self.probs.clear();
        if logits.is_empty() {
            return;
        }
        if self.config.temperature <= 0.0 || self.config.top_k == 1 {
            let best = argmax(logits);
            self.probs.push((best, 1.0));
            return;
        }

        let need_sort = force_sort || self.config.top_p < 1.0;
        self.fill_candidates(logits, need_sort);
        if self.candidates.is_empty() {
            self.probs.push((0, 1.0));
            return;
        }

        let max_logit = if need_sort {
            self.candidates[0].0
        } else {
            let mut m = self.candidates[0].0;
            for &(v, _) in &self.candidates[1..] {
                if v > m {
                    m = v;
                }
            }
            m
        };

        let inv_temp = 1.0f64 / (self.config.temperature as f64);
        let mut sum = 0.0f64;

        if max_logit.is_finite() {
            for &(val, idx) in &self.candidates {
                let w = if val.is_finite() {
                    (((val as f64) - (max_logit as f64)) * inv_temp).exp()
                } else {
                    0.0
                };
                self.probs.push((idx, w));
                sum += w;
            }
        } else {
            for &(val, idx) in &self.candidates {
                let w = if val == max_logit { 1.0 } else { 0.0 };
                self.probs.push((idx, w));
                sum += w;
            }
        }

        if sum <= 0.0 || !sum.is_finite() {
            let best_idx = self.candidates[0].1;
            self.probs.clear();
            self.probs.push((best_idx, 1.0));
            return;
        }

        let inv_sum = 1.0 / sum;
        for entry in &mut self.probs {
            entry.1 *= inv_sum;
        }

        if self.config.top_p < 1.0 {
            let cutoff = self.config.top_p as f64;
            let mut cum = 0.0f64;
            let mut keep = 0usize;
            for &(_, p) in &self.probs {
                cum += p;
                keep += 1;
                if cum >= cutoff {
                    break;
                }
            }
            self.probs.truncate(keep.max(1));
            let renorm_sum: f64 = self.probs.iter().map(|&(_, p)| p).sum();
            if renorm_sum > 0.0 {
                let inv_renorm = 1.0 / renorm_sum;
                for entry in &mut self.probs {
                    entry.1 *= inv_renorm;
                }
            }
        }
    }

    pub fn compute_sampling_probs(&mut self, logits: &[f32]) -> Vec<(usize, f64)> {
        self.build_distribution(logits, true);
        self.probs.clone()
    }

    pub fn sample(&mut self, logits: &[f32]) -> usize {
        assert!(!logits.is_empty());
        if self.config.temperature <= 0.0 || self.config.top_k == 1 {
            return argmax(logits);
        }
        self.build_distribution(logits, false);
        let u = self.rng.next_f64();
        let mut acc = 0.0f64;
        for &(idx, p) in &self.probs {
            acc += p;
            if acc > u {
                return idx;
            }
        }
        self.probs.last().map(|&(idx, _)| idx).unwrap_or(0)
    }
}

pub fn write_f32_dump(dir: &Path, filename: &str, data: &[f32]) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let path = dir.join(filename);
    let mut file = fs::File::create(path)?;
    let mut buf = Vec::with_capacity(data.len() * 4);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    file.write_all(&buf)
}

pub fn write_i32_dump(dir: &Path, filename: &str, data: &[i32]) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let path = dir.join(filename);
    let mut file = fs::File::create(path)?;
    let mut buf = Vec::with_capacity(data.len() * 4);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    file.write_all(&buf)
}

pub fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_u32_slice_json(vals: &[u32]) -> String {
    let mut out = String::with_capacity(vals.len() * 6 + 2);
    out.push('[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&v.to_string());
    }
    out.push(']');
    out
}

fn format_f64_json(v: f64) -> String {
    if v.is_finite() {
        format!("{:.6}", v)
    } else {
        "null".to_string()
    }
}

fn format_f64_slice_json(vals: &[f64]) -> String {
    let mut out = String::with_capacity(vals.len() * 10 + 2);
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format_f64_json(v));
    }
    out.push(']');
    out
}

#[derive(Debug, Clone)]
pub struct GenerationReport {
    pub prompt_token_ids: Vec<u32>,
    pub generated_token_ids: Vec<u32>,
    pub generated_text: String,
    pub load_time_s: f64,
    pub ttft_ms: f64,
    pub decode_time_s: f64,
    pub e2e_time_s: f64,
    pub decode_tok_per_s: f64,
    pub e2e_tok_per_s: f64,
    pub finish_reason: String,
    pub stop_token_id: Option<u32>,
}

impl GenerationReport {
    pub fn to_json(&self) -> String {
        let stop_str = match self.stop_token_id {
            Some(id) => id.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"prompt_token_ids\":{},\"generated_token_ids\":{},\"generated_text\":{},\"load_time_s\":{},\"ttft_ms\":{},\"decode_time_s\":{},\"e2e_time_s\":{},\"decode_tok_per_s\":{},\"e2e_tok_per_s\":{},\"finish_reason\":{},\"stop_token_id\":{}}}",
            format_u32_slice_json(&self.prompt_token_ids),
            format_u32_slice_json(&self.generated_token_ids),
            escape_json_string(&self.generated_text),
            format_f64_json(self.load_time_s),
            format_f64_json(self.ttft_ms),
            format_f64_json(self.decode_time_s),
            format_f64_json(self.e2e_time_s),
            format_f64_json(self.decode_tok_per_s),
            format_f64_json(self.e2e_tok_per_s),
            escape_json_string(&self.finish_reason),
            stop_str
        )
    }

    pub fn to_json_line(&self) -> String {
        format!("ENGINE_JSON:{}", self.to_json())
    }
}

#[derive(Debug, Clone)]
pub struct BenchBatchReport {
    pub batch_size: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub wall_time_s: f64,
    pub e2e_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub aggregate_tok_per_s: f64,
    pub per_request_e2e_tok_per_s: f64,
}

impl BenchBatchReport {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"batch_size\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"wall_time_s\":{},\"e2e_tok_per_s\":{},\"decode_tok_per_s\":{},\"aggregate_tok_per_s\":{},\"per_request_e2e_tok_per_s\":{}}}",
            self.batch_size,
            self.prompt_tokens,
            self.generated_tokens,
            format_f64_json(self.wall_time_s),
            format_f64_json(self.e2e_tok_per_s),
            format_f64_json(self.decode_tok_per_s),
            format_f64_json(self.aggregate_tok_per_s),
            format_f64_json(self.per_request_e2e_tok_per_s)
        )
    }
}

#[derive(Debug, Clone)]
pub struct BenchReport {
    pub load_time_s: f64,
    pub warmup_time_s: f64,
    pub ttft_ms: f64,
    pub ttft_prompt_tokens: usize,
    pub ttft_trials_ms: Vec<f64>,
    pub batch_1: BenchBatchReport,
    pub batch_4: Option<BenchBatchReport>,
    pub batch_16: Option<BenchBatchReport>,
}

impl BenchReport {
    pub fn to_json(&self) -> String {
        let b4 = match &self.batch_4 {
            Some(b) => b.to_json(),
            None => "null".to_string(),
        };
        let b16 = match &self.batch_16 {
            Some(b) => b.to_json(),
            None => "null".to_string(),
        };
        format!(
            "{{\"load_time_s\":{},\"warmup_time_s\":{},\"ttft_ms\":{},\"ttft_prompt_tokens\":{},\"ttft_trials_ms\":{},\"batch_1\":{},\"batch_4\":{},\"batch_16\":{}}}",
            format_f64_json(self.load_time_s),
            format_f64_json(self.warmup_time_s),
            format_f64_json(self.ttft_ms),
            self.ttft_prompt_tokens,
            format_f64_slice_json(&self.ttft_trials_ms),
            self.batch_1.to_json(),
            b4,
            b16
        )
    }

    pub fn to_json_line(&self) -> String {
        format!("BENCH_JSON:{}", self.to_json())
    }
}

pub fn partition_contiguous(total_requests: usize, world_size: usize) -> Vec<std::ops::Range<usize>> {
    assert!(world_size > 0);
    let (base, rem) = (total_requests / world_size, total_requests % world_size);
    let mut ranges = Vec::with_capacity(world_size);
    let mut start = 0usize;
    for r in 0..world_size {
        let len = base + usize::from(r < rem);
        ranges.push(start..start + len);
        start += len;
    }
    ranges
}

pub fn partition_balanced_by_len(prompt_lens: &[usize], world_size: usize) -> Vec<Vec<usize>> {
    assert!(world_size > 0);
    let mut indexed: Vec<(usize, usize)> = prompt_lens.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut buckets: Vec<Vec<usize>> = (0..world_size).map(|_| Vec::new()).collect();
    let mut loads = vec![0usize; world_size];
    for (orig_idx, len) in indexed {
        let mut best = 0usize;
        for r in 1..world_size {
            if loads[r] < loads[best]
                || (loads[r] == loads[best] && buckets[r].len() < buckets[best].len())
            {
                best = r;
            }
        }
        buckets[best].push(orig_idx);
        loads[best] += len;
    }
    for b in &mut buckets {
        b.sort_unstable();
    }
    buckets
}

#[derive(Clone, Debug)]
pub struct DpWorkerLoadReport {
    pub rank: usize,
    pub gpu: i32,
    pub numa_node: i32,
    pub cpus: String,
    pub pinned_affinity: bool,
    pub load_ms: f64,
    pub gpu_bytes: usize,
    pub load_gbps: f64,
}

#[derive(Clone, Debug)]
pub struct DpWorkerBatchReport {
    pub rank: usize,
    pub gpu: i32,
    pub numa_node: i32,
    pub cpus: String,
    pub batch_size: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub decode_wall_s: f64,
    pub wall_s: f64,
    pub decode_tok_per_s: f64,
    pub e2e_tok_per_s: f64,
}

#[derive(Clone, Debug)]
pub struct DpBatchBenchReport {
    pub batch_size: usize,
    pub total_prompt_tokens: usize,
    pub total_generated_tokens: usize,
    pub aggregate_decode_wall_s: f64,
    pub aggregate_wall_s: f64,
    pub aggregate_decode_tok_per_s: f64,
    pub aggregate_e2e_tok_per_s: f64,
    pub per_request_e2e_tok_per_s: f64,
    pub scaling_factor: f64,
    pub scaling_efficiency: f64,
    pub workers: Vec<DpWorkerBatchReport>,
}

impl DpBatchBenchReport {
    pub fn from_workers(
        batch_size: usize,
        aggregate_wall_s: f64,
        workers: Vec<DpWorkerBatchReport>,
    ) -> Self {
        let total_prompt_tokens: usize = workers.iter().map(|w| w.prompt_tokens).sum();
        let total_generated_tokens: usize = workers.iter().map(|w| w.generated_tokens).sum();
        let aggregate_decode_wall_s = workers
            .iter()
            .map(|w| w.decode_wall_s)
            .fold(0.0f64, f64::max);
        let total_decode_tokens = total_generated_tokens.saturating_sub(batch_size);
        let aggregate_decode_tok_per_s =
            if aggregate_decode_wall_s > 0.0 && total_decode_tokens > 0 {
                total_decode_tokens as f64 / aggregate_decode_wall_s
            } else if aggregate_decode_wall_s > 0.0 {
                total_generated_tokens as f64 / aggregate_decode_wall_s
            } else {
                0.0
            };
        let aggregate_e2e_tok_per_s = if aggregate_wall_s > 0.0 {
            total_generated_tokens as f64 / aggregate_wall_s
        } else {
            0.0
        };
        let per_request_e2e_tok_per_s = if batch_size > 0 && aggregate_wall_s > 0.0 {
            (total_generated_tokens as f64 / batch_size as f64) / aggregate_wall_s
        } else {
            0.0
        };
        let active: Vec<&DpWorkerBatchReport> = workers
            .iter()
            .filter(|w| w.batch_size > 0 && w.decode_tok_per_s > 0.0)
            .collect();
        let mean_decode = if !active.is_empty() {
            active.iter().map(|w| w.decode_tok_per_s).sum::<f64>() / active.len() as f64
        } else {
            0.0
        };
        let scaling_factor = if mean_decode > 0.0 {
            aggregate_decode_tok_per_s / mean_decode
        } else {
            0.0
        };
        let scaling_efficiency = if !active.is_empty() {
            scaling_factor / active.len() as f64
        } else {
            0.0
        };
        Self {
            batch_size,
            total_prompt_tokens,
            total_generated_tokens,
            aggregate_decode_wall_s,
            aggregate_wall_s,
            aggregate_decode_tok_per_s,
            aggregate_e2e_tok_per_s,
            per_request_e2e_tok_per_s,
            scaling_factor,
            scaling_efficiency,
            workers,
        }
    }

    pub fn to_json(&self) -> String {
        let workers: Vec<String> = self
            .workers
            .iter()
            .map(|w| {
                format!(
                    "{{\"rank\":{},\"gpu\":{},\"numa_node\":{},\"cpus\":{},\"batch_size\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"decode_wall_s\":{},\"wall_s\":{},\"decode_tok_per_s\":{},\"e2e_tok_per_s\":{}}}",
                    w.rank,
                    w.gpu,
                    w.numa_node,
                    escape_json_string(&w.cpus),
                    w.batch_size,
                    w.prompt_tokens,
                    w.generated_tokens,
                    format_f64_json(w.decode_wall_s),
                    format_f64_json(w.wall_s),
                    format_f64_json(w.decode_tok_per_s),
                    format_f64_json(w.e2e_tok_per_s),
                )
            })
            .collect();
        format!(
            "{{\"batch_size\":{},\"total_prompt_tokens\":{},\"total_generated_tokens\":{},\"aggregate_decode_wall_s\":{},\"aggregate_wall_s\":{},\"aggregate_decode_tok_per_s\":{},\"aggregate_e2e_tok_per_s\":{},\"per_request_e2e_tok_per_s\":{},\"scaling_factor\":{},\"scaling_efficiency\":{},\"workers\":[{}]}}",
            self.batch_size,
            self.total_prompt_tokens,
            self.total_generated_tokens,
            format_f64_json(self.aggregate_decode_wall_s),
            format_f64_json(self.aggregate_wall_s),
            format_f64_json(self.aggregate_decode_tok_per_s),
            format_f64_json(self.aggregate_e2e_tok_per_s),
            format_f64_json(self.per_request_e2e_tok_per_s),
            format_f64_json(self.scaling_factor),
            format_f64_json(self.scaling_efficiency),
            workers.join(","),
        )
    }
}

#[derive(Clone, Debug)]
pub struct DpBenchReport {
    pub gpus: Vec<i32>,
    pub world_size: usize,
    pub numa_pin: bool,
    pub load_wall_s: f64,
    pub total_loaded_bytes: usize,
    pub combined_load_gbps: f64,
    pub warmup_wall_s: f64,
    pub worker_loads: Vec<DpWorkerLoadReport>,
    pub batches: Vec<DpBatchBenchReport>,
}

impl DpBenchReport {
    pub fn to_json(&self) -> String {
        let gpus: Vec<String> = self.gpus.iter().map(|g| g.to_string()).collect();
        let loads: Vec<String> = self
            .worker_loads
            .iter()
            .map(|l| {
                format!(
                    "{{\"rank\":{},\"gpu\":{},\"numa_node\":{},\"cpus\":{},\"pinned_affinity\":{},\"load_ms\":{},\"gpu_bytes\":{},\"load_gbps\":{}}}",
                    l.rank,
                    l.gpu,
                    l.numa_node,
                    escape_json_string(&l.cpus),
                    l.pinned_affinity,
                    format_f64_json(l.load_ms),
                    l.gpu_bytes,
                    format_f64_json(l.load_gbps),
                )
            })
            .collect();
        let batches: Vec<String> = self.batches.iter().map(|b| b.to_json()).collect();
        format!(
            "{{\"gpus\":[{}],\"world_size\":{},\"numa_pin\":{},\"load_wall_s\":{},\"total_loaded_bytes\":{},\"combined_load_gbps\":{},\"warmup_wall_s\":{},\"worker_loads\":[{}],\"batches\":[{}]}}",
            gpus.join(","),
            self.world_size,
            self.numa_pin,
            format_f64_json(self.load_wall_s),
            self.total_loaded_bytes,
            format_f64_json(self.combined_load_gbps),
            format_f64_json(self.warmup_wall_s),
            loads.join(","),
            batches.join(","),
        )
    }

    pub fn to_json_line(&self) -> String {
        format!("DP_BENCH_JSON:{}", self.to_json())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(name: &str) -> PathBuf {
        let base = env::current_exe()
            .expect("current_exe")
            .parent()
            .expect("exe parent")
            .to_path_buf();
        let dir = base.join(format!("_test_scratch_{}_{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    #[test]
    fn test_cli_parse_all_flags_space_and_equals() {
        let cfg = CliConfig::parse_args([
            "--model",
            "/models/gemma4",
            "--prompt",
            "Hello world",
            "--system=Be concise.",
            "--max-tokens",
            "128",
            "--temperature=0.7",
            "--top-p",
            "0.9",
            "--top-k=40",
            "--seed",
            "1337",
            "--ignore-eos",
            "--enable-thinking",
            "--stream",
            "--bench",
            "--dump-dir=/out/dumps",
            "--gpu",
            "1",
            "--batch-size=4",
            "--no-graph",
        ])
        .expect("parse valid args");

        assert_eq!(cfg.model, "/models/gemma4");
        assert_eq!(cfg.prompt.as_deref(), Some("Hello world"));
        assert_eq!(cfg.system.as_deref(), Some("Be concise."));
        assert_eq!(cfg.max_tokens, 128);
        assert!((cfg.temperature - 0.7).abs() < 1e-6);
        assert!((cfg.top_p - 0.9).abs() < 1e-6);
        assert_eq!(cfg.top_k, 40);
        assert_eq!(cfg.seed, 1337);
        assert!(cfg.ignore_eos);
        assert!(cfg.enable_thinking);
        assert!(cfg.stream);
        assert!(cfg.bench);
        assert_eq!(cfg.dump_dir.as_deref(), Some("/out/dumps"));
        assert_eq!(cfg.gpu, 1);
        assert_eq!(cfg.batch_size, 4);
        assert!(cfg.no_graph);
    }

    #[test]
    fn test_cli_defaults_and_auto_locate() {
        let cfg = CliConfig::parse_args(["--prompt", "hi"]).expect("default model auto-locate");
        assert!(cfg.model.contains(DEFAULT_MODEL_REPO_DIR));
        assert!(Path::new(&cfg.model).join("config.json").is_file());
        assert_eq!(cfg.prompt.as_deref(), Some("hi"));
        assert_eq!(cfg.system, None);
        assert_eq!(cfg.max_tokens, 256);
        assert_eq!(cfg.temperature, 0.0);
        assert!((cfg.top_p - 0.95).abs() < 1e-6);
        assert_eq!(cfg.top_k, 64);
        assert_eq!(cfg.seed, 42);
        assert!(!cfg.ignore_eos);
        assert!(!cfg.enable_thinking);
        assert!(!cfg.stream);
        assert!(!cfg.bench);
        assert_eq!(cfg.dump_dir, None);
        assert_eq!(cfg.gpu, 0);
        assert_eq!(cfg.batch_size, 1);
        assert!(!cfg.no_graph);
    }

    #[test]
    fn test_find_model_in_hub_dir_refs_and_fallback() {
        let root = scratch_dir("hub_locate");
        let repo = root.join(DEFAULT_MODEL_REPO_DIR);
        let snap_a = repo.join("snapshots").join("aaa111");
        let snap_b = repo.join("snapshots").join("bbb222");
        fs::create_dir_all(&snap_a).unwrap();
        fs::create_dir_all(&snap_b).unwrap();
        fs::create_dir_all(repo.join("refs")).unwrap();
        fs::write(snap_b.join("config.json"), "{}").unwrap();
        fs::write(repo.join("refs").join("main"), "aaa111\n").unwrap();

        let located = find_model_in_hub_dir(&root).expect("locate via refs/main");
        assert_eq!(located, snap_a);

        fs::remove_file(repo.join("refs").join("main")).unwrap();
        let fallback = find_model_in_hub_dir(&root).expect("locate via config.json fallback");
        assert_eq!(fallback, snap_b);

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn test_cli_validation_errors() {
        assert!(matches!(
            CliConfig::parse_args(["--help"]),
            Err(CliError::Help(_))
        ));
        assert!(matches!(
            CliConfig::parse_args(["--unknown"]),
            Err(CliError::UnknownFlag(_))
        ));
        assert!(matches!(
            CliConfig::parse_args(["--model"]),
            Err(CliError::MissingValue(_))
        ));
        assert!(matches!(
            CliConfig::parse_args(["--model", "/m", "--temperature", "-0.1"]),
            Err(CliError::InvalidValue { .. })
        ));
        assert!(matches!(
            CliConfig::parse_args(["--model", "/m", "--top-p", "0.0"]),
            Err(CliError::InvalidValue { .. })
        ));
        assert!(matches!(
            CliConfig::parse_args(["--model", "/m", "--top-p", "1.5"]),
            Err(CliError::InvalidValue { .. })
        ));
        assert!(matches!(
            CliConfig::parse_args(["--model", "/m", "--batch-size", "0"]),
            Err(CliError::InvalidValue { .. })
        ));
        assert!(matches!(
            CliConfig::parse_args(["--model", "/m", "--gpu", "-1"]),
            Err(CliError::InvalidValue { .. })
        ));
        assert!(matches!(
            CliConfig::parse_args(["--model", "/m", "--bench=true"]),
            Err(CliError::InvalidValue { .. })
        ));
        assert!(matches!(
            CliConfig::parse_args(["--model", "/m", "extra"]),
            Err(CliError::UnexpectedPositional(_))
        ));
    }

    #[test]
    fn test_rng_determinism_and_uniformity() {
        let mut sm1 = SplitMix64::new(12345);
        let mut sm2 = SplitMix64::new(12345);
        let mut sm3 = SplitMix64::new(12346);
        for _ in 0..100 {
            let a = sm1.next_u64();
            let b = sm2.next_u64();
            assert_eq!(a, b);
        }
        assert_ne!(sm1.next_u64(), sm3.next_u64());

        let mut pcg1 = Pcg32::from_seed(999);
        let mut pcg2 = Pcg32::from_seed(999);
        let mut sum = 0.0f64;
        let n = 100_000usize;
        for _ in 0..n {
            let x = pcg1.next_f64();
            let y = pcg2.next_f64();
            assert_eq!(x, y);
            assert!((0.0..1.0).contains(&x));
            sum += x;
        }
        let mean = sum / (n as f64);
        assert!((mean - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_sampler_greedy_ties_and_nans() {
        let mut sampler = Sampler::new(SamplingConfig {
            temperature: 0.0,
            top_p: 0.95,
            top_k: 64,
            seed: 1,
        });
        let logits = [f32::NAN, -5.0, 3.25, 3.25, f32::NEG_INFINITY, 1.0];
        for _ in 0..20 {
            assert_eq!(sampler.sample(&logits), 2);
        }

        let mut top1_sampler = Sampler::new(SamplingConfig {
            temperature: 1.5,
            top_p: 0.95,
            top_k: 1,
            seed: 7,
        });
        for _ in 0..20 {
            assert_eq!(top1_sampler.sample(&logits), 2);
        }
    }

    #[test]
    fn test_sampler_temperature_scaling() {
        let logits = [2.0f32, 1.0, 0.0];

        let mut s_t1 = Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 1,
        });
        let p_t1 = s_t1.compute_sampling_probs(&logits);

        let mut s_low = Sampler::new(SamplingConfig {
            temperature: 0.25,
            top_p: 1.0,
            top_k: 0,
            seed: 1,
        });
        let p_low = s_low.compute_sampling_probs(&logits);

        let mut s_high = Sampler::new(SamplingConfig {
            temperature: 4.0,
            top_p: 1.0,
            top_k: 0,
            seed: 1,
        });
        let p_high = s_high.compute_sampling_probs(&logits);

        let expected_low_0 = {
            let e0 = 1.0f64;
            let e1 = (-4.0f64).exp();
            let e2 = (-8.0f64).exp();
            e0 / (e0 + e1 + e2)
        };
        assert!((p_low[0].1 - expected_low_0).abs() < 1e-12);
        assert!(p_low[0].1 > p_t1[0].1);
        assert!(p_t1[0].1 > p_high[0].1);
        assert!((p_high.iter().map(|&(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_sampler_top_k_cutoff_exact_and_large_vocab() {
        let mut logits = vec![-10.0f32; 4096];
        logits[100] = 5.0;
        logits[2048] = 4.5;
        logits[3999] = 4.0;
        logits[17] = 3.9;
        logits[512] = 3.8;

        let mut sampler = Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 3,
            seed: 42,
        });

        let dist = sampler.compute_sampling_probs(&logits);
        assert_eq!(dist.len(), 3);
        assert_eq!(dist[0].0, 100);
        assert_eq!(dist[1].0, 2048);
        assert_eq!(dist[2].0, 3999);
        assert!((dist.iter().map(|&(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);

        let mut counts = [0usize; 3];
        for _ in 0..10_000 {
            let tok = sampler.sample(&logits);
            match tok {
                100 => counts[0] += 1,
                2048 => counts[1] += 1,
                3999 => counts[2] += 1,
                other => panic!("sampled outside top-3: {}", other),
            }
        }
        for (i, &(_, p)) in dist.iter().enumerate() {
            let emp = (counts[i] as f64) / 10_000.0;
            assert!((emp - p).abs() < 0.02);
        }
    }

    #[test]
    fn test_sampler_top_p_nucleus_sampling() {
        let probs_target = [0.5f64, 0.3, 0.15, 0.05];
        let logits: Vec<f32> = probs_target.iter().map(|p| p.ln() as f32).collect();

        let mut s_p70 = Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_p: 0.7,
            top_k: 0,
            seed: 77,
        });
        let dist70 = s_p70.compute_sampling_probs(&logits);
        assert_eq!(dist70.len(), 2);
        assert_eq!(dist70[0].0, 0);
        assert_eq!(dist70[1].0, 1);
        assert!((dist70[0].1 - 0.625).abs() < 1e-5);
        assert!((dist70[1].1 - 0.375).abs() < 1e-5);

        let mut c0 = 0usize;
        let mut c1 = 0usize;
        let trials = 20_000usize;
        for _ in 0..trials {
            match s_p70.sample(&logits) {
                0 => c0 += 1,
                1 => c1 += 1,
                other => panic!("sampled token {} outside nucleus", other),
            }
        }
        assert!(((c0 as f64) / (trials as f64) - 0.625).abs() < 0.015);
        assert!(((c1 as f64) / (trials as f64) - 0.375).abs() < 0.015);

        let mut s_p40 = Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_p: 0.4,
            top_k: 0,
            seed: 77,
        });
        let dist40 = s_p40.compute_sampling_probs(&logits);
        assert_eq!(dist40.len(), 1);
        assert_eq!(dist40[0].0, 0);
        assert!((dist40[0].1 - 1.0).abs() < 1e-12);
        for _ in 0..100 {
            assert_eq!(s_p40.sample(&logits), 0);
        }
    }

    #[test]
    fn test_sampler_deterministic_seeding() {
        let logits = [1.2f32, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5];
        let cfg = SamplingConfig {
            temperature: 0.9,
            top_p: 0.9,
            top_k: 6,
            seed: 20261218,
        };
        let mut s1 = Sampler::new(cfg);
        let mut s2 = Sampler::new(cfg);
        let mut s3 = Sampler::new(SamplingConfig { seed: 99, ..cfg });

        let seq1: Vec<usize> = (0..64).map(|_| s1.sample(&logits)).collect();
        let seq2: Vec<usize> = (0..64).map(|_| s2.sample(&logits)).collect();
        let seq3: Vec<usize> = (0..64).map(|_| s3.sample(&logits)).collect();

        assert_eq!(seq1, seq2);
        assert_ne!(seq1, seq3);

        s1.reset_seed(20261218);
        let seq1_again: Vec<usize> = (0..64).map(|_| s1.sample(&logits)).collect();
        assert_eq!(seq1, seq1_again);
    }

    #[test]
    fn test_sampler_combined_topk_topp_and_gemma4_vocab() {
        let mut logits = vec![-20.0f32; 262_144];
        logits[236_766] = 4.0;
        logits[1_018] = 3.5;
        logits[60_077] = 3.0;
        logits[566] = 2.5;
        logits[236_847] = 2.0;

        let mut sampler = Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_p: 0.75,
            top_k: 4,
            seed: 42,
        });
        let dist = sampler.compute_sampling_probs(&logits);
        assert!(dist.len() >= 2 && dist.len() <= 4);
        assert_eq!(dist[0].0, 236_766);
        assert_eq!(dist[1].0, 1_018);
        assert!(dist.iter().all(|&(id, _)| id != 236_847));
        assert!((dist.iter().map(|&(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);

        let allowed: Vec<usize> = dist.iter().map(|&(id, _)| id).collect();
        for _ in 0..256 {
            let tok = sampler.sample(&logits);
            assert!(allowed.contains(&tok));
        }

        let small = [1.0f32, 0.5, 0.0, -0.5];
        let mut full_sampler = Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 123,
        });
        let mut seen = [false; 4];
        for _ in 0..500 {
            seen[full_sampler.sample(&small)] = true;
        }
        assert!(seen.iter().all(|&x| x));
    }

    #[test]
    fn test_eos_and_reports_and_dump_io() {
        assert!(is_eos_token(1, false));
        assert!(is_eos_token(106, false));
        assert!(!is_eos_token(236766, false));
        assert!(!is_eos_token(106, true));

        let gen = GenerationReport {
            prompt_token_ids: vec![2, 105],
            generated_token_ids: vec![236800, 236819, 236770, 106],
            generated_text: "391\n\"ok\"\\".to_string(),
            load_time_s: 3.5,
            ttft_ms: 9.25,
            decode_time_s: 0.015,
            e2e_time_s: 0.02425,
            decode_tok_per_s: 266.666667,
            e2e_tok_per_s: 164.948454,
            finish_reason: "stop".to_string(),
            stop_token_id: Some(106),
        };
        let line = gen.to_json_line();
        assert!(line.starts_with("ENGINE_JSON:{"));
        assert!(line.contains("\"generated_token_ids\":[236800,236819,236770,106]"));
        assert!(line.contains("\"generated_text\":\"391\\n\\\"ok\\\"\\\\\""));

        let bench = BenchReport {
            load_time_s: 4.1,
            warmup_time_s: 0.02,
            ttft_ms: 8.5,
            ttft_prompt_tokens: 43,
            ttft_trials_ms: vec![8.7, 8.5, 8.4],
            batch_1: BenchBatchReport {
                batch_size: 1,
                prompt_tokens: 43,
                generated_tokens: 256,
                wall_time_s: 0.85,
                e2e_tok_per_s: 301.176471,
                decode_tok_per_s: 303.0,
                aggregate_tok_per_s: 301.176471,
                per_request_e2e_tok_per_s: 301.176471,
            },
            batch_4: None,
            batch_16: None,
        };
        let bline = bench.to_json_line();
        assert!(bline.starts_with("BENCH_JSON:{"));
        assert!(bline.contains("\"batch_4\":null"));

        let dir = scratch_dir("dump_io");
        write_f32_dump(&dir, "test.f32", &[1.5f32, -2.25f32]).unwrap();
        write_i32_dump(&dir, "test.i32", &[7i32, 127i32]).unwrap();
        let fbytes = fs::read(dir.join("test.f32")).unwrap();
        let ibytes = fs::read(dir.join("test.i32")).unwrap();
        assert_eq!(fbytes.len(), 8);
        assert_eq!(ibytes.len(), 8);
        assert_eq!(
            f32::from_le_bytes(fbytes[0..4].try_into().unwrap()),
            1.5f32
        );
        assert_eq!(
            f32::from_le_bytes(fbytes[4..8].try_into().unwrap()),
            -2.25f32
        );
        assert_eq!(i32::from_le_bytes(ibytes[0..4].try_into().unwrap()), 7i32);
        assert_eq!(i32::from_le_bytes(ibytes[4..8].try_into().unwrap()), 127i32);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_dp_cli_cpuset_and_partition() {
        assert_eq!(parse_gpu_list("0").unwrap(), vec![0]);
        assert_eq!(parse_gpu_list("0,1").unwrap(), vec![0, 1]);
        assert_eq!(parse_gpu_list(" 1 , 0 ").unwrap(), vec![1, 0]);
        assert!(parse_gpu_list("").is_err());
        assert!(parse_gpu_list("0,0").is_err());
        assert!(parse_gpu_list("-1").is_err());

        let cfg = CliConfig::parse_args([
            "--model",
            "/models/gemma4",
            "--gpus",
            "0,1",
            "--bench-dp",
            "--no-numa-pin",
            "--prompt",
            "first",
            "--prompt",
            "second",
            "--prompts-file=/models/prompts.txt",
        ])
        .expect("parse dp flags");
        assert_eq!(cfg.gpus, vec![0, 1]);
        assert_eq!(cfg.gpu, 0);
        assert!(cfg.bench_dp);
        assert!(!cfg.numa_pin);
        assert_eq!(cfg.prompts, vec!["first".to_string(), "second".to_string()]);
        assert_eq!(cfg.prompts_file.as_deref(), Some("/models/prompts.txt"));

        let c0 = parse_cpulist("0-39");
        let c1 = parse_cpulist("40-79");
        assert_eq!(c0.len(), 40);
        assert_eq!(format_cpulist(&c0), "0-39");
        assert_eq!(format_cpulist(&c1), "40-79");
        let mut set = CpuSet::empty();
        for &c in &c1 {
            set.set(c);
        }
        assert_eq!(set.count(), 40);
        assert!(!set.contains(39));
        assert!(set.contains(40));

        let lens = [1024, 128, 1024, 128, 512, 512];
        let buckets = partition_balanced_by_len(&lens, 2);
        let l0: usize = buckets[0].iter().map(|&i| lens[i]).sum();
        let l1: usize = buckets[1].iter().map(|&i| lens[i]).sum();
        assert_eq!(l0, 1664);
        assert_eq!(l1, 1664);

        let w0 = DpWorkerBatchReport {
            rank: 0,
            gpu: 0,
            numa_node: 0,
            cpus: "0-39".to_string(),
            batch_size: 16,
            prompt_tokens: 720,
            generated_tokens: 4096,
            decode_wall_s: 2.0,
            wall_s: 2.05,
            decode_tok_per_s: 4080.0 / 2.0,
            e2e_tok_per_s: 4096.0 / 2.05,
        };
        let w1 = DpWorkerBatchReport {
            rank: 1,
            gpu: 1,
            numa_node: 1,
            cpus: "40-79".to_string(),
            ..w0.clone()
        };
        let rep = DpBatchBenchReport::from_workers(32, 2.05, vec![w0, w1]);
        assert!((rep.scaling_factor - 2.0).abs() < 1e-6);
        assert!((rep.scaling_efficiency - 1.0).abs() < 1e-6);
        assert!(rep.to_json().contains("\"batch_size\":32"));
    }
}

const GLOBAL_DECODE_MAX_SPLITS: i32 = 64;
const PREFILL_SEED_XOR: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Clone, Copy)]
struct EngineKernels {
    tk_embed_rmsnorm_pdl: CuFunction,
    tk_qkv_sliding_1w4_pdl: CuFunction,
    tk_qk_global_1w4_1152_pdl: CuFunction,
    tk_qkvn_attn_d256_cl8_16w_pdl: CuFunction,
    tk_qkvn_rope_append_d512_keqv_pdl: CuFunction,
    tk_decode_attn_d512_tc_s1_pdl: CuFunction,
    tk_decode_attn_d512_s2_pdl: CuFunction,
    tk_oproj_sliding_528_pdl: CuFunction,
    tk_oproj_global_pdl: CuFunction,
    tk_boundary_a_pdl: CuFunction,
    tk_dense_gate_up_geglu_pdl: CuFunction,
    tk_dense_down_pdl: CuFunction,
    tk_moe_router_32blk_pdl: CuFunction,
    tk_moe_gate_up_gelu_pdl: CuFunction,
    tk_moe_down_ring_pdl: CuFunction,
    tk_boundary_b_pdl: CuFunction,
    tk_lm_head_rmsnorm_1pass_pdl: CuFunction,
    tk_lm_head_rmsnorm_logits_pdl: CuFunction,
    sample_topk_topp_self_feed: CuFunction,
    bf16_to_f32: CuFunction,
    attn_prefill_sliding: CuFunction,
    attn_prefill_global: CuFunction,
    attn_prefill_global_small: CuFunction,
    moe_prefill_router_top8: CuFunction,
    prefill_embed_lookup_scale: CuFunction,
    prefill_rmsnorm_h2816: CuFunction,
    prefill_post_attn_residual_pre_ffn: CuFunction,
    prefill_geglu_tanh_bf16: CuFunction,
    prefill_logit_softcap_f32: CuFunction,
    moe_sort_small: CuFunction,
    moe_hist_parallel: CuFunction,
    moe_prefix_tiles: CuFunction,
    moe_scatter_parallel: CuFunction,
    moe_tc32_gate_up_geglu: CuFunction,
    moe_tc32_down: CuFunction,
    moe_wgmma_gate_up_geglu_bm64: CuFunction,
    moe_wgmma_down_bm64: CuFunction,
    moe_wgmma_gu_m128n128: CuFunction,
    moe_wgmma_dn_m128n256: CuFunction,
    prefill_boundary_b_fused: CuFunction,
    sliding_kv_stage_prefix: CuFunction,
    attn_qkvn_rope_append_prefill_sliding_fast: CuFunction,
    attn_qkvn_rope_append_prefill_global_fast: CuFunction,
    batch_embed_decode_self_feed: CuFunction,
    batch_boundary_a: CuFunction,
    batch_boundary_b: CuFunction,
    batch_qkvn_rope_append_sliding: CuFunction,
    batch_qkvn_rope_append_global: CuFunction,
    batch_attn_decode_sliding_split: CuFunction,
    batch_attn_decode_sliding_reduce: CuFunction,
    batch_attn_decode_global_split: CuFunction,
    batch_attn_decode_global_reduce: CuFunction,
    batch_geglu_tanh_bf16: CuFunction,
    batch_softcap_argmax_self_feed: CuFunction,
    batch_moe_router_sort_bm4: CuFunction,
    batch_moe_router_sort_bm16: CuFunction,
    batch_moe_gate_up_gelu_simt_bm4: CuFunction,
    batch_moe_down_simt_bm4: CuFunction,
    batch_moe_gate_up_gelu_tc_bm16: CuFunction,
    batch_moe_down_tc_bm16: CuFunction,
    batch_moe_reduce_finalize: CuFunction,
}

impl EngineKernels {
    fn load(cuda: &CudaApi, module: &CudaModule) -> Self {
        let kernels = Self {
            tk_embed_rmsnorm_pdl: module.get_function(cuda, "gemma4_tk_embed_rmsnorm_pdl"),
            tk_qkv_sliding_1w4_pdl: module.get_function(cuda, "gemma4_tk_qkv_sliding_1w4_pdl"),
            tk_qk_global_1w4_1152_pdl: module
                .get_function(cuda, "gemma4_tk_qk_global_1w4_1152_pdl"),
            tk_qkvn_attn_d256_cl8_16w_pdl: module
                .get_function(cuda, "gemma4_tk_qkvn_attn_d256_cl8_16w_pdl"),
            tk_qkvn_rope_append_d512_keqv_pdl: module
                .get_function(cuda, "gemma4_tk_qkvn_rope_append_d512_keqv_pdl"),
            tk_decode_attn_d512_tc_s1_pdl: module
                .get_function(cuda, "gemma4_tk_decode_attn_d512_tc_s1_pdl"),
            tk_decode_attn_d512_s2_pdl: module
                .get_function(cuda, "gemma4_tk_decode_attn_d512_s2_pdl"),
            tk_oproj_sliding_528_pdl: module
                .get_function(cuda, "gemma4_tk_oproj_sliding_528_pdl"),
            tk_oproj_global_pdl: module.get_function(cuda, "gemma4_tk_oproj_global_pdl"),
            tk_boundary_a_pdl: module.get_function(cuda, "gemma4_tk_boundary_a_pdl"),
            tk_dense_gate_up_geglu_pdl: module
                .get_function(cuda, "gemma4_tk_dense_gate_up_geglu_pdl"),
            tk_dense_down_pdl: module.get_function(cuda, "gemma4_tk_dense_down_pdl"),
            tk_moe_router_32blk_pdl: module
                .get_function(cuda, "gemma4_tk_moe_router_32blk_pdl"),
            tk_moe_gate_up_gelu_pdl: module
                .get_function(cuda, "gemma4_tk_moe_gate_up_gelu_pdl"),
            tk_moe_down_ring_pdl: module.get_function(cuda, "gemma4_tk_moe_down_ring_pdl"),
            tk_boundary_b_pdl: module.get_function(cuda, "gemma4_tk_boundary_b_pdl"),
            tk_lm_head_rmsnorm_1pass_pdl: module
                .get_function(cuda, "gemma4_tk_lm_head_rmsnorm_1pass_pdl"),
            tk_lm_head_rmsnorm_logits_pdl: module
                .get_function(cuda, "gemma4_tk_lm_head_rmsnorm_logits_pdl"),
            sample_topk_topp_self_feed: module
                .get_function(cuda, "gemma4_sample_topk_topp_self_feed"),
            bf16_to_f32: module.get_function(cuda, "gemma4_bf16_to_f32"),
            attn_prefill_sliding: module.get_function(cuda, "gemma4_attn_prefill_sliding"),
            attn_prefill_global: module.get_function(cuda, "gemma4_attn_prefill_global"),
            attn_prefill_global_small: module
                .get_function(cuda, "gemma4_attn_prefill_global_small"),
            moe_prefill_router_top8: module.get_function(cuda, "gemma4_moe_prefill_router_top8"),
            prefill_embed_lookup_scale: module
                .get_function(cuda, "gemma4_prefill_embed_lookup_scale"),
            prefill_rmsnorm_h2816: module.get_function(cuda, "gemma4_prefill_rmsnorm_h2816"),
            prefill_post_attn_residual_pre_ffn: module
                .get_function(cuda, "gemma4_prefill_post_attn_residual_pre_ffn"),
            prefill_geglu_tanh_bf16: module.get_function(cuda, "gemma4_prefill_geglu_tanh_bf16"),
            prefill_logit_softcap_f32: module
                .get_function(cuda, "gemma4_prefill_logit_softcap_f32"),
            moe_sort_small: module.get_function(cuda, "gemma4_moe_sort_small"),
            moe_hist_parallel: module.get_function(cuda, "gemma4_moe_hist_parallel"),
            moe_prefix_tiles: module.get_function(cuda, "gemma4_moe_prefix_tiles"),
            moe_scatter_parallel: module.get_function(cuda, "gemma4_moe_scatter_parallel"),
            moe_tc32_gate_up_geglu: module.get_function(cuda, "gemma4_moe_tc32_gate_up_geglu"),
            moe_tc32_down: module.get_function(cuda, "gemma4_moe_tc32_down"),
            moe_wgmma_gate_up_geglu_bm64: module
                .get_function(cuda, "gemma4_moe_wgmma_gate_up_geglu_bm64"),
            moe_wgmma_down_bm64: module.get_function(cuda, "gemma4_moe_wgmma_down_bm64"),
            moe_wgmma_gu_m128n128: module.get_function(cuda, "gemma4_moe_wgmma_gu_m128n128"),
            moe_wgmma_dn_m128n256: module.get_function(cuda, "gemma4_moe_wgmma_dn_m128n256"),
            prefill_boundary_b_fused: module
                .get_function(cuda, "gemma4_prefill_boundary_b_fused"),
            sliding_kv_stage_prefix: module.get_function(cuda, "gemma4_sliding_kv_stage_prefix"),
            attn_qkvn_rope_append_prefill_sliding_fast: module
                .get_function(cuda, "gemma4_attn_qkvn_rope_append_prefill_sliding_fast"),
            attn_qkvn_rope_append_prefill_global_fast: module
                .get_function(cuda, "gemma4_attn_qkvn_rope_append_prefill_global_fast"),
            batch_embed_decode_self_feed: module
                .get_function(cuda, "gemma4_batch_embed_decode_self_feed"),
            batch_boundary_a: module.get_function(cuda, "gemma4_batch_boundary_a"),
            batch_boundary_b: module.get_function(cuda, "gemma4_batch_boundary_b"),
            batch_qkvn_rope_append_sliding: module
                .get_function(cuda, "gemma4_batch_qkvn_rope_append_sliding"),
            batch_qkvn_rope_append_global: module
                .get_function(cuda, "gemma4_batch_qkvn_rope_append_global"),
            batch_attn_decode_sliding_split: module
                .get_function(cuda, "gemma4_batch_attn_decode_sliding_split"),
            batch_attn_decode_sliding_reduce: module
                .get_function(cuda, "gemma4_batch_attn_decode_sliding_reduce"),
            batch_attn_decode_global_split: module
                .get_function(cuda, "gemma4_batch_attn_decode_global_split"),
            batch_attn_decode_global_reduce: module
                .get_function(cuda, "gemma4_batch_attn_decode_global_reduce"),
            batch_geglu_tanh_bf16: module.get_function(cuda, "gemma4_batch_geglu_tanh_bf16"),
            batch_softcap_argmax_self_feed: module
                .get_function(cuda, "gemma4_batch_softcap_argmax_self_feed"),
            batch_moe_router_sort_bm4: module
                .get_function(cuda, "gemma4_batch_moe_router_sort_bm4"),
            batch_moe_router_sort_bm16: module
                .get_function(cuda, "gemma4_batch_moe_router_sort_bm16"),
            batch_moe_gate_up_gelu_simt_bm4: module
                .get_function(cuda, "gemma4_batch_moe_gate_up_gelu_simt_bm4"),
            batch_moe_down_simt_bm4: module.get_function(cuda, "gemma4_batch_moe_down_simt_bm4"),
            batch_moe_gate_up_gelu_tc_bm16: module
                .get_function(cuda, "gemma4_batch_moe_gate_up_gelu_tc_bm16"),
            batch_moe_down_tc_bm16: module.get_function(cuda, "gemma4_batch_moe_down_tc_bm16"),
            batch_moe_reduce_finalize: module
                .get_function(cuda, "gemma4_batch_moe_reduce_finalize"),
        };
        cuda.set_func_max_dynamic_smem(kernels.tk_decode_attn_d512_tc_s1_pdl, 100_352);
        cuda.set_func_max_dynamic_smem(kernels.attn_prefill_sliding, 98_304);
        cuda.set_func_max_dynamic_smem(kernels.attn_prefill_global, 229_376);
        cuda.set_func_max_dynamic_smem(kernels.attn_prefill_global_small, 114_688);
        cuda.set_func_max_dynamic_smem(kernels.moe_tc32_gate_up_geglu, 98_304);
        cuda.set_func_max_dynamic_smem(kernels.moe_tc32_down, 81_920);
        cuda.set_func_max_dynamic_smem(kernels.moe_wgmma_gate_up_geglu_bm64, 74_240);
        cuda.set_func_max_dynamic_smem(kernels.moe_wgmma_down_bm64, 74_240);
        cuda.set_func_max_dynamic_smem(kernels.moe_wgmma_gu_m128n128, 197_120);
        cuda.set_func_max_dynamic_smem(kernels.moe_wgmma_dn_m128n256, 197_120);
        cuda.set_func_max_dynamic_smem(kernels.batch_attn_decode_global_split, 100_352);
        cuda.set_func_max_dynamic_smem(kernels.batch_moe_gate_up_gelu_tc_bm16, 55_296);
        cuda.set_func_max_dynamic_smem(kernels.batch_moe_down_tc_bm16, 55_296);
        cuda.set_func_preferred_smem_carveout(kernels.batch_moe_gate_up_gelu_tc_bm16, 100);
        cuda.set_func_preferred_smem_carveout(kernels.batch_moe_down_tc_bm16, 100);
        kernels
    }
}

#[inline]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

struct GenerateOutcome {
    generated_token_ids: Vec<u32>,
    ttft_ms: f64,
    decode_time_s: f64,
    e2e_time_s: f64,
    finish_reason: String,
    stop_token_id: Option<u32>,
}

struct BatchGenerateOutcome {
    generated_token_ids: Vec<Vec<u32>>,
    prefill_time_s: f64,
    decode_time_s: f64,
    e2e_time_s: f64,
    total_prompt_tokens: usize,
    total_generated_tokens: usize,
}

type PrefillGraphKey = (usize, u32, u32, usize, u64);
type BatchGraphKey = (usize, usize, usize, bool);

#[inline]
fn batch_sliding_splits(b: usize) -> i32 {
    if b <= 2 {
        8
    } else if b <= 4 {
        4
    } else if b <= 16 {
        2
    } else {
        1
    }
}

#[inline]
fn batch_global_splits(b: usize) -> i32 {
    if b <= 2 {
        32
    } else if b <= 4 {
        16
    } else if b <= 8 {
        8
    } else if b <= 16 {
        4
    } else {
        2
    }
}

#[inline]
fn batch_moe_max_tiles(b: usize, bm: usize) -> u32 {
    let t = b * TOP_K_EXPERTS;
    if t <= NUM_EXPERTS {
        t as u32
    } else {
        (NUM_EXPERTS + (t - NUM_EXPERTS) / bm) as u32
    }
}

struct Engine {
    decode_graph: MultiStreamDecodeGraph,
    prefill_graph: CuGraph,
    prefill_graph_exec: CuGraphExec,
    prefill_graph_key: Option<PrefillGraphKey>,
    batch_graph: CuGraph,
    batch_graph_exec: CuGraphExec,
    batch_graph_key: Option<BatchGraphKey>,
    d_prompt_tokens: CuDevicePtr,
    prompt_tokens_cap: usize,
    batch_ws: Option<BatchDecodeWorkspace>,
    batch_kv: Option<BatchKvCache>,
    prefill_ws: PrefillWorkspace,
    decode_ws: DecodeWorkspace,
    kv_cache: KvCache,
    weights: ModelWeights,
    _module: CudaModule,
    kernels: EngineKernels,
    h_batch_out_tokens: Option<PinnedHostBuf<i32>>,
    h_batch_stop_flags: Option<PinnedHostBuf<i32>>,
    h_out_tokens: PinnedHostBuf<i32>,
    h_stop_flag: PinnedHostBuf<i32>,
    graph_key: Option<(u32, u32, usize, u64, bool)>,
    load_time_s: f64,
    runtime: CudaRuntime,
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.destroy_batch_graph();
        self.destroy_prefill_graph();
        if self.d_prompt_tokens != 0 {
            self.runtime.cuda.free(self.d_prompt_tokens);
            self.d_prompt_tokens = 0;
        }
    }
}

impl Engine {
    fn new(
        model_dir: &Path,
        gpu: i32,
        numa_pin: bool,
        max_seq: usize,
        max_prefill_tokens: usize,
        max_output_tokens: usize,
    ) -> Self {
        let t0 = Instant::now();
        let libs = SharedCudaLibs::load_and_init();
        let runtime = CudaRuntime::new_with_libs(
            libs,
            gpu,
            1,
            numa_pin,
            DEFAULT_CUBLAS_WORKSPACE_BYTES,
        );
        let cubin_res = compile_nvcc_default(CUDA_KERNELS, false);
        let weights = ModelWeights::load(model_dir, &runtime.cuda);
        let load_time_s = t0.elapsed().as_secs_f64();
        Self::new_with_weights(
            runtime,
            &cubin_res.cubin,
            weights,
            max_seq,
            max_prefill_tokens,
            max_output_tokens,
            load_time_s,
        )
    }

    fn new_with_weights(
        runtime: CudaRuntime,
        cubin: &[u8],
        weights: ModelWeights,
        max_seq: usize,
        max_prefill_tokens: usize,
        max_output_tokens: usize,
        load_time_s: f64,
    ) -> Self {
        let module = runtime.load_module(cubin);
        let kernels = EngineKernels::load(&runtime.cuda, &module);
        let kv_cache = KvCache::new(&runtime.cuda, max_seq.max(1024));
        let decode_ws = DecodeWorkspace::new(
            &runtime.cuda,
            DecodeWorkspaceConfig {
                max_output_tokens: max_output_tokens.max(512),
                splitkv_max_splits: SPLIT_KV_MAX_SPLITS,
                gemv_splitk_max: 8,
            },
        );
        decode_ws.upload_layer_scalars(&runtime.cuda, &weights.layer_scalars_bf16);
        let prefill_cap = max_prefill_tokens.min(PREFILL_CHUNK_SIZE).max(64);
        let prefill_ws = PrefillWorkspace::new(&runtime.cuda, prefill_cap);
        let prompt_tokens_cap = max_seq.max(4096);
        let d_prompt_tokens = runtime.cuda.alloc(prompt_tokens_cap * 4);
        let decode_graph = MultiStreamDecodeGraph::new(&runtime.cuda);
        let h_out_tokens = PinnedHostBuf::<i32>::new(
            &runtime.cuda,
            max_output_tokens.max(512),
            CU_MEMHOSTALLOC_DEFAULT,
        );
        let h_stop_flag = PinnedHostBuf::<i32>::new(&runtime.cuda, 1, CU_MEMHOSTALLOC_DEFAULT);
        Self {
            decode_graph,
            prefill_graph: null_mut(),
            prefill_graph_exec: null_mut(),
            prefill_graph_key: None,
            batch_graph: null_mut(),
            batch_graph_exec: null_mut(),
            batch_graph_key: None,
            d_prompt_tokens,
            prompt_tokens_cap,
            batch_ws: None,
            batch_kv: None,
            prefill_ws,
            decode_ws,
            kv_cache,
            weights,
            _module: module,
            kernels,
            h_batch_out_tokens: None,
            h_batch_stop_flags: None,
            h_out_tokens,
            h_stop_flag,
            graph_key: None,
            load_time_s,
            runtime,
        }
    }

    fn destroy_batch_graph(&mut self) {
        if !self.batch_graph_exec.is_null() {
            unsafe {
                let _ = (self.runtime.cuda.graph_exec_destroy)(self.batch_graph_exec);
            }
            self.batch_graph_exec = null_mut();
        }
        if !self.batch_graph.is_null() {
            unsafe {
                let _ = (self.runtime.cuda.graph_destroy)(self.batch_graph);
            }
            self.batch_graph = null_mut();
        }
        self.batch_graph_key = None;
    }

    fn ensure_batch_resources(
        &mut self,
        batch_size: usize,
        max_seq: usize,
        max_output_tokens: usize,
    ) {
        let need_kv = match &self.batch_kv {
            Some(kv) => kv.max_batch < batch_size || kv.max_seq < max_seq,
            None => true,
        };
        if need_kv {
            self.destroy_batch_graph();
            self.batch_kv = None;
            self.batch_kv = Some(BatchKvCache::new(
                &self.runtime.cuda,
                batch_size,
                max_seq.max(512),
            ));
        }
        let out_cap = max_output_tokens.max(512);
        let need_ws = match &self.batch_ws {
            Some(ws) => ws.max_batch < batch_size || ws.max_output_tokens < out_cap,
            None => true,
        };
        if need_ws {
            self.destroy_batch_graph();
            self.batch_ws = None;
            self.batch_ws = Some(BatchDecodeWorkspace::new(
                &self.runtime.cuda,
                batch_size,
                out_cap,
            ));
            self.h_batch_out_tokens = Some(PinnedHostBuf::<i32>::new(
                &self.runtime.cuda,
                batch_size * out_cap,
                CU_MEMHOSTALLOC_DEFAULT,
            ));
            self.h_batch_stop_flags = Some(PinnedHostBuf::<i32>::new(
                &self.runtime.cuda,
                batch_size,
                CU_MEMHOSTALLOC_DEFAULT,
            ));
        }
    }

    fn destroy_prefill_graph(&mut self) {
        if !self.prefill_graph_exec.is_null() {
            unsafe {
                let _ = (self.runtime.cuda.graph_exec_destroy)(self.prefill_graph_exec);
            }
            self.prefill_graph_exec = null_mut();
        }
        if !self.prefill_graph.is_null() {
            unsafe {
                let _ = (self.runtime.cuda.graph_destroy)(self.prefill_graph);
            }
            self.prefill_graph = null_mut();
        }
        self.prefill_graph_key = None;
    }

    fn ensure_prefill_capacity(&mut self, num_tokens: usize) {
        let needed = num_tokens.min(PREFILL_CHUNK_SIZE);
        if needed > self.prefill_ws.max_tokens {
            self.destroy_prefill_graph();
            self.prefill_ws = PrefillWorkspace::new(&self.runtime.cuda, needed);
        }
        if num_tokens > self.prompt_tokens_cap {
            self.destroy_prefill_graph();
            self.runtime.cuda.free(self.d_prompt_tokens);
            self.d_prompt_tokens = self.runtime.cuda.alloc(num_tokens * 4);
            self.prompt_tokens_cap = num_tokens;
        }
    }

    fn dump_bf16(
        &self,
        stream: CuStream,
        d_src: CuDevicePtr,
        d_tmp_f32: CuDevicePtr,
        num_elems: usize,
        dir: &Path,
        filename: &str,
    ) {
        let mut src = d_src;
        let mut dst = d_tmp_f32;
        let mut n = num_elems as i64;
        let grid_x = ((num_elems + 255) / 256).min(65535) as u32;
        let mut params = [arg_ptr(&mut src), arg_ptr(&mut dst), arg_ptr(&mut n)];
        self.runtime.cuda.launch(
            self.kernels.bf16_to_f32,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        );
        self.runtime.cuda.stream_sync(stream);
        let mut host = vec![0.0f32; num_elems];
        self.runtime.cuda.memcpy_dtoh(&mut host, d_tmp_f32);
        write_f32_dump(dir, filename, &host).expect("write f32 dump");
    }

    fn dump_f32(
        &self,
        stream: CuStream,
        d_src: CuDevicePtr,
        num_elems: usize,
        dir: &Path,
        filename: &str,
    ) {
        self.runtime.cuda.stream_sync(stream);
        let mut host = vec![0.0f32; num_elems];
        self.runtime.cuda.memcpy_dtoh(&mut host, d_src);
        write_f32_dump(dir, filename, &host).expect("write f32 dump");
    }

    fn dump_i32(
        &self,
        stream: CuStream,
        d_src: CuDevicePtr,
        num_elems: usize,
        dir: &Path,
        filename: &str,
    ) {
        self.runtime.cuda.stream_sync(stream);
        let mut host = vec![0i32; num_elems];
        self.runtime.cuda.memcpy_dtoh(&mut host, d_src);
        write_i32_dump(dir, filename, &host).expect("write i32 dump");
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_prefill_chunk(
        &self,
        kv_layers: &[LayerKvCache; NUM_LAYERS],
        d_chunk_tokens: CuDevicePtr,
        chunk_len: usize,
        start_pos: usize,
        is_last_chunk: bool,
        sampling: &SamplingConfig,
        dump_dir: Option<&Path>,
        d_dump_f32: CuDevicePtr,
        d_dump_moe: CuDevicePtr,
    ) {
        let s_main = self.decode_graph.stream_main;
        let s_aux = self.decode_graph.stream_aux;
        let ev_fork = self.decode_graph.ev_fork;
        let ev_join = self.decode_graph.ev_join;
        let cuda = &self.runtime.cuda;
        let pws = &self.prefill_ws;
        let dws = &self.decode_ws;
        let k = &self.kernels;

        let mut m_i32 = chunk_len as i32;
        let mut h_i32 = HIDDEN_SIZE as i32;
        let mut eps = RMS_NORM_EPS;

        let ws_main = 24 * 1024 * 1024usize;
        let ws_aux_off = 24 * 1024 * 1024usize;
        let ws_aux = 8 * 1024 * 1024usize;

        {
            let mut p_ids = d_chunk_tokens;
            let mut p_emb = self.weights.embed_tokens;
            let mut p_out = pws.d_residual;
            let mut params = [
                arg_ptr(&mut p_ids),
                arg_ptr(&mut p_emb),
                arg_ptr(&mut p_out),
                arg_ptr(&mut m_i32),
                arg_ptr(&mut h_i32),
            ];
            cuda.launch(
                k.prefill_embed_lookup_scale,
                (chunk_len as u32, 1, 1),
                (352, 1, 1),
                0,
                s_main,
                &mut params,
            );
        }

        if let Some(dir) = dump_dir {
            self.dump_bf16(
                s_main,
                pws.d_residual,
                d_dump_f32,
                chunk_len * HIDDEN_SIZE,
                dir,
                "embed_out.f32",
            );
        }

        {
            let mut p_x = pws.d_residual;
            let mut p_w = self.weights.layers[0].input_layernorm;
            let mut p_out = pws.d_x_norm;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_w),
                arg_ptr(&mut p_out),
                arg_ptr(&mut m_i32),
                arg_ptr(&mut eps),
            ];
            cuda.launch(
                k.prefill_rmsnorm_h2816,
                (chunk_len as u32, 1, 1),
                (352, 1, 1),
                0,
                s_main,
                &mut params,
            );
        }

        let prev_slide_len = start_pos.min(SLIDING_WINDOW - 1);
        let need_slide_staging = start_pos > 0 || chunk_len > SLIDING_WINDOW;
        let slide_pf_stride = (prev_slide_len + chunk_len) as i32;

        for l in 0..NUM_LAYERS {
            let lw = &self.weights.layers[l];
            let kv = &kv_layers[l];
            let want_dump = dump_dir.is_some() && (l == 0 || l == 5 || l == 29);

            if want_dump {
                let dir = dump_dir.unwrap();
                self.dump_bf16(
                    s_main,
                    pws.d_residual,
                    d_dump_f32,
                    chunk_len * HIDDEN_SIZE,
                    dir,
                    &format!("layer{l}_input.f32"),
                );
                self.dump_bf16(
                    s_main,
                    pws.d_x_norm,
                    d_dump_f32,
                    chunk_len * HIDDEN_SIZE,
                    dir,
                    &format!("layer{l}_post_input_ln.f32"),
                );
            }

            if !lw.is_global {
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_main,
                    m_i32,
                    8192,
                    HIDDEN_SIZE as i32,
                    pws.d_x_norm,
                    lw.qkv_proj,
                    pws.d_q_raw,
                    CUDA_R_16BF,
                    0,
                    ws_main,
                );
                if prev_slide_len > 0 {
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut kpf = pws.d_k_prefill_hnd;
                    let mut vpf = pws.d_v_prefill_hnd;
                    let mut src_start = (start_pos - prev_slide_len) as i32;
                    let mut plen = prev_slide_len as i32;
                    let mut pstride = slide_pf_stride;
                    let mut params = [
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut kpf),
                        arg_ptr(&mut vpf),
                        arg_ptr(&mut src_start),
                        arg_ptr(&mut plen),
                        arg_ptr(&mut pstride),
                    ];
                    cuda.launch(
                        k.sliding_kv_stage_prefix,
                        (((prev_slide_len + 3) / 4) as u32, SLIDING_KV_HEADS as u32, 1),
                        (128, 1, 1),
                        0,
                        s_main,
                        &mut params,
                    );
                }
                let (k_pf, v_pf, attn_k, attn_v, kv_stride, n_kv_slide, q_off_slide) =
                    if !need_slide_staging {
                        (
                            0u64,
                            0u64,
                            kv.k_cache,
                            kv.v_cache,
                            SLIDING_WINDOW as i32,
                            m_i32,
                            0i32,
                        )
                    } else {
                        (
                            pws.d_k_prefill_hnd,
                            pws.d_v_prefill_hnd,
                            pws.d_k_prefill_hnd,
                            pws.d_v_prefill_hnd,
                            slide_pf_stride,
                            slide_pf_stride,
                            prev_slide_len as i32,
                        )
                    };
                {
                    let mut qkv_raw = pws.d_q_raw;
                    let mut q_nw = lw.q_norm;
                    let mut k_nw = lw.k_norm;
                    let mut inv_f = dws.d_inv_freq_sliding;
                    let mut q_out = pws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut kpo = k_pf;
                    let mut vpo = v_pf;
                    let mut sp = start_pos as i32;
                    let mut p_off = prev_slide_len as i32;
                    let mut p_str = slide_pf_stride;
                    let mut params = [
                        arg_ptr(&mut qkv_raw),
                        arg_ptr(&mut q_nw),
                        arg_ptr(&mut k_nw),
                        arg_ptr(&mut inv_f),
                        arg_ptr(&mut q_out),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut kpo),
                        arg_ptr(&mut vpo),
                        arg_ptr(&mut m_i32),
                        arg_ptr(&mut sp),
                        arg_ptr(&mut p_off),
                        arg_ptr(&mut p_str),
                        arg_ptr(&mut eps),
                    ];
                    cuda.launch(
                        k.attn_qkvn_rope_append_prefill_sliding_fast,
                        (chunk_len as u32, 2, 1),
                        (128, 1, 1),
                        0,
                        s_main,
                        &mut params,
                    );
                }
                {
                    let mut q_rot = pws.d_q_rot;
                    let mut ak = attn_k;
                    let mut av = attn_v;
                    let mut aout = pws.d_attn_out;
                    let mut n_kv = n_kv_slide;
                    let mut q_off = q_off_slide;
                    let mut kvs = kv_stride;
                    let mut scale = 1.0f32;
                    let mut params = [
                        arg_ptr(&mut q_rot),
                        arg_ptr(&mut ak),
                        arg_ptr(&mut av),
                        arg_ptr(&mut aout),
                        arg_ptr(&mut m_i32),
                        arg_ptr(&mut n_kv),
                        arg_ptr(&mut q_off),
                        arg_ptr(&mut kvs),
                        arg_ptr(&mut scale),
                    ];
                    cuda.launch(
                        k.attn_prefill_sliding,
                        (16, ((chunk_len + 63) / 64) as u32, 1),
                        (128, 1, 1),
                        98_304,
                        s_main,
                        &mut params,
                    );
                }
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_main,
                    m_i32,
                    HIDDEN_SIZE as i32,
                    SLIDING_Q_DIM as i32,
                    pws.d_attn_out,
                    lw.o_proj,
                    pws.d_o_proj_out,
                    CUDA_R_16BF,
                    0,
                    ws_main,
                );
            } else {
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_main,
                    m_i32,
                    9216,
                    HIDDEN_SIZE as i32,
                    pws.d_x_norm,
                    lw.qk_proj,
                    pws.d_q_raw,
                    CUDA_R_16BF,
                    0,
                    ws_main,
                );
                {
                    let mut qk_raw = pws.d_q_raw;
                    let mut q_nw = lw.q_norm;
                    let mut k_nw = lw.k_norm;
                    let mut inv_f = dws.d_inv_freq_global;
                    let mut q_out = pws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut sp = start_pos as i32;
                    let mut max_seq = kv.cache_cap;
                    let mut params = [
                        arg_ptr(&mut qk_raw),
                        arg_ptr(&mut q_nw),
                        arg_ptr(&mut k_nw),
                        arg_ptr(&mut inv_f),
                        arg_ptr(&mut q_out),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut m_i32),
                        arg_ptr(&mut sp),
                        arg_ptr(&mut max_seq),
                        arg_ptr(&mut eps),
                    ];
                    cuda.launch(
                        k.attn_qkvn_rope_append_prefill_global_fast,
                        (chunk_len as u32, 2, 1),
                        (256, 1, 1),
                        0,
                        s_main,
                        &mut params,
                    );
                }
                {
                    let mut q_rot = pws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut aout = pws.d_attn_out;
                    let mut n_kv = (start_pos + chunk_len) as i32;
                    let mut q_off = start_pos as i32;
                    let mut kvs = kv.cache_cap;
                    let mut scale = 1.0f32;
                    let mut params = [
                        arg_ptr(&mut q_rot),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut aout),
                        arg_ptr(&mut m_i32),
                        arg_ptr(&mut n_kv),
                        arg_ptr(&mut q_off),
                        arg_ptr(&mut kvs),
                        arg_ptr(&mut scale),
                    ];
                    if chunk_len >= 256 || (start_pos + chunk_len) >= 256 {
                        cuda.launch(
                            k.attn_prefill_global,
                            (16, ((chunk_len + 63) / 64) as u32, 1),
                            (256, 1, 1),
                            229_376,
                            s_main,
                            &mut params,
                        );
                    } else {
                        cuda.launch(
                            k.attn_prefill_global_small,
                            (16, ((chunk_len + 31) / 32) as u32, 1),
                            (256, 1, 1),
                            114_688,
                            s_main,
                            &mut params,
                        );
                    }
                }
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_main,
                    m_i32,
                    HIDDEN_SIZE as i32,
                    GLOBAL_Q_DIM as i32,
                    pws.d_attn_out,
                    lw.o_proj,
                    pws.d_o_proj_out,
                    CUDA_R_16BF,
                    0,
                    ws_main,
                );
            }

            if want_dump {
                self.dump_bf16(
                    s_main,
                    pws.d_o_proj_out,
                    d_dump_f32,
                    chunk_len * HIDDEN_SIZE,
                    dump_dir.unwrap(),
                    &format!("layer{l}_attn_out.f32"),
                );
            }

            {
                let mut ao = pws.d_o_proj_out;
                let mut wpa = lw.post_attention_layernorm;
                let mut r1 = pws.d_residual;
                let mut wpf1 = lw.pre_feedforward_layernorm;
                let mut wpf2 = lw.pre_feedforward_layernorm_2;
                let mut wrs = lw.router_scale;
                let mut r2 = pws.d_residual;
                let mut xmlp = pws.d_x_mlp;
                let mut xmoe = pws.d_x_moe;
                let mut xrtr = pws.d_x_router;
                let mut params = [
                    arg_ptr(&mut ao),
                    arg_ptr(&mut wpa),
                    arg_ptr(&mut r1),
                    arg_ptr(&mut wpf1),
                    arg_ptr(&mut wpf2),
                    arg_ptr(&mut wrs),
                    arg_ptr(&mut r2),
                    arg_ptr(&mut xmlp),
                    arg_ptr(&mut xmoe),
                    arg_ptr(&mut xrtr),
                    arg_ptr(&mut m_i32),
                    arg_ptr(&mut eps),
                ];
                cuda.launch(
                    k.prefill_post_attn_residual_pre_ffn,
                    (chunk_len as u32, 1, 1),
                    (352, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }

            if want_dump {
                self.dump_bf16(
                    s_main,
                    pws.d_residual,
                    d_dump_f32,
                    chunk_len * HIDDEN_SIZE,
                    dump_dir.unwrap(),
                    &format!("layer{l}_post_attn_residual.f32"),
                );
            }

            cuda.event_record(ev_fork, s_main);
            cuda.stream_wait_event(s_aux, ev_fork);

            self.runtime.gemm_bf16_rowmajor_lt(
                s_aux,
                m_i32,
                NUM_EXPERTS as i32,
                HIDDEN_SIZE as i32,
                pws.d_x_router,
                lw.router_proj,
                pws.d_router_logits,
                CUDA_R_32F,
                ws_aux_off,
                ws_aux,
            );
            {
                let mut rl = pws.d_router_logits;
                let mut pes = lw.router_per_expert_scale;
                let mut tki = pws.d_moe_topk_idx;
                let mut tkw = pws.d_moe_topk_weights;
                let mut params = [
                    arg_ptr(&mut rl),
                    arg_ptr(&mut pes),
                    arg_ptr(&mut tki),
                    arg_ptr(&mut tkw),
                    arg_ptr(&mut m_i32),
                ];
                cuda.launch(
                    k.moe_prefill_router_top8,
                    (((chunk_len + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    s_aux,
                    &mut params,
                );
            }

            self.runtime.gemm_bf16_rowmajor_lt(
                s_main,
                m_i32,
                (2 * DENSE_INTERMEDIATE_SIZE) as i32,
                HIDDEN_SIZE as i32,
                pws.d_x_mlp,
                lw.mlp_gate_up_proj,
                pws.d_mlp_gate_up,
                CUDA_R_16BF,
                0,
                ws_main,
            );
            {
                let mut gu = pws.d_mlp_gate_up;
                let mut mid = pws.d_mlp_mid;
                let mut inter = DENSE_INTERMEDIATE_SIZE as i32;
                let total_vecs = chunk_len * (DENSE_INTERMEDIATE_SIZE / 8);
                let mut params = [
                    arg_ptr(&mut gu),
                    arg_ptr(&mut mid),
                    arg_ptr(&mut m_i32),
                    arg_ptr(&mut inter),
                ];
                cuda.launch(
                    k.prefill_geglu_tanh_bf16,
                    (((total_vecs + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
            self.runtime.gemm_bf16_rowmajor_lt(
                s_main,
                m_i32,
                HIDDEN_SIZE as i32,
                DENSE_INTERMEDIATE_SIZE as i32,
                pws.d_mlp_mid,
                lw.mlp_down_proj,
                pws.d_mlp_out,
                CUDA_R_16BF,
                0,
                ws_main,
            );

            let total_pairs = chunk_len * TOP_K_EXPERTS;
            let mut t_i32 = total_pairs as i32;
            let tile_m: usize = if chunk_len <= 96 {
                32
            } else if chunk_len <= 256 {
                64
            } else {
                128
            };
            let max_tiles = (((total_pairs + tile_m - 1) / tile_m) + NUM_EXPERTS)
                .min(total_pairs.max(1)) as u32;
            let mut tm_i32 = tile_m as i32;

            if chunk_len <= 256 {
                let mut tki = pws.d_moe_topk_idx;
                let mut sts = pws.d_moe_sorted_tok_slot;
                let mut te = pws.d_moe_tile_expert;
                let mut ts = pws.d_moe_tile_m_start;
                let mut tc = pws.d_moe_tile_m_count;
                let mut tt = pws.d_moe_total_tiles;
                let mut params = [
                    arg_ptr(&mut tki),
                    arg_ptr(&mut sts),
                    arg_ptr(&mut te),
                    arg_ptr(&mut ts),
                    arg_ptr(&mut tc),
                    arg_ptr(&mut tt),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut tm_i32),
                ];
                cuda.launch(k.moe_sort_small, (1, 1, 1), (256, 1, 1), 0, s_aux, &mut params);
            } else {
                {
                    let mut tki = pws.d_moe_topk_idx;
                    let mut cnt = pws.d_moe_counts;
                    let mut params = [arg_ptr(&mut tki), arg_ptr(&mut cnt), arg_ptr(&mut t_i32)];
                    let h_blks = ((total_pairs + 1023) / 1024).min(64) as u32;
                    cuda.launch(
                        k.moe_hist_parallel,
                        (h_blks, 1, 1),
                        (256, 1, 1),
                        0,
                        s_aux,
                        &mut params,
                    );
                }
                {
                    let mut cnt = pws.d_moe_counts;
                    let mut cur = pws.d_moe_cursor;
                    let mut te = pws.d_moe_tile_expert;
                    let mut ts = pws.d_moe_tile_m_start;
                    let mut tc = pws.d_moe_tile_m_count;
                    let mut tt = pws.d_moe_total_tiles;
                    let mut params = [
                        arg_ptr(&mut cnt),
                        arg_ptr(&mut cur),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut tm_i32),
                    ];
                    cuda.launch(
                        k.moe_prefix_tiles,
                        (1, 1, 1),
                        (128, 1, 1),
                        0,
                        s_aux,
                        &mut params,
                    );
                }
                {
                    let mut tki = pws.d_moe_topk_idx;
                    let mut cur = pws.d_moe_cursor;
                    let mut sts = pws.d_moe_sorted_tok_slot;
                    let mut params = [
                        arg_ptr(&mut tki),
                        arg_ptr(&mut cur),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut t_i32),
                    ];
                    let s_blks = ((total_pairs + 255) / 256) as u32;
                    cuda.launch(
                        k.moe_scatter_parallel,
                        (s_blks, 1, 1),
                        (256, 1, 1),
                        0,
                        s_aux,
                        &mut params,
                    );
                }
            }

            {
                let mut xm = pws.d_x_moe;
                let mut gup = lw.experts_gate_up_proj;
                let mut sts = pws.d_moe_sorted_tok_slot;
                let mut te = pws.d_moe_tile_expert;
                let mut ts = pws.d_moe_tile_m_start;
                let mut tc = pws.d_moe_tile_m_count;
                let mut tt = pws.d_moe_total_tiles;
                let mut hs = pws.d_moe_mid;
                if chunk_len <= 96 {
                    let mut swap = 0i32;
                    let mut params = [
                        arg_ptr(&mut xm),
                        arg_ptr(&mut gup),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut hs),
                        arg_ptr(&mut swap),
                    ];
                    cuda.launch(
                        k.moe_tc32_gate_up_geglu,
                        (max_tiles, 22, 1),
                        (256, 1, 1),
                        98_304,
                        s_aux,
                        &mut params,
                    );
                } else if chunk_len <= 256 {
                    let mut params = [
                        arg_ptr(&mut xm),
                        arg_ptr(&mut gup),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut hs),
                    ];
                    cuda.launch(
                        k.moe_wgmma_gate_up_geglu_bm64,
                        (max_tiles, 11, 1),
                        (128, 1, 1),
                        74_240,
                        s_aux,
                        &mut params,
                    );
                } else {
                    let mut swap = 1i32;
                    let mut params = [
                        arg_ptr(&mut xm),
                        arg_ptr(&mut gup),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut hs),
                        arg_ptr(&mut swap),
                    ];
                    cuda.launch(
                        k.moe_wgmma_gu_m128n128,
                        (6, max_tiles, 1),
                        (512, 1, 1),
                        197_120,
                        s_aux,
                        &mut params,
                    );
                }
            }

            {
                let mut hs = pws.d_moe_mid;
                let mut dp = lw.experts_down_proj;
                let mut sts = pws.d_moe_sorted_tok_slot;
                let mut te = pws.d_moe_tile_expert;
                let mut ts = pws.d_moe_tile_m_start;
                let mut tc = pws.d_moe_tile_m_count;
                let mut tt = pws.d_moe_total_tiles;
                let mut yts = pws.d_moe_y_tok_slot;
                if chunk_len <= 96 {
                    let mut swap = 0i32;
                    let mut params = [
                        arg_ptr(&mut hs),
                        arg_ptr(&mut dp),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut yts),
                        arg_ptr(&mut swap),
                    ];
                    cuda.launch(
                        k.moe_tc32_down,
                        (max_tiles, 22, 1),
                        (256, 1, 1),
                        81_920,
                        s_aux,
                        &mut params,
                    );
                } else if chunk_len <= 256 {
                    let mut params = [
                        arg_ptr(&mut hs),
                        arg_ptr(&mut dp),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut yts),
                    ];
                    cuda.launch(
                        k.moe_wgmma_down_bm64,
                        (max_tiles, 22, 1),
                        (128, 1, 1),
                        74_240,
                        s_aux,
                        &mut params,
                    );
                } else {
                    let mut swap = 1i32;
                    let mut params = [
                        arg_ptr(&mut hs),
                        arg_ptr(&mut dp),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut yts),
                        arg_ptr(&mut swap),
                    ];
                    cuda.launch(
                        k.moe_wgmma_dn_m128n256,
                        (11, max_tiles, 1),
                        (512, 1, 1),
                        197_120,
                        s_aux,
                        &mut params,
                    );
                }
            }

            cuda.event_record(ev_join, s_aux);
            cuda.stream_wait_event(s_main, ev_join);

            if want_dump {
                let dir = dump_dir.unwrap();
                self.dump_bf16(
                    s_main,
                    pws.d_mlp_out,
                    d_dump_f32,
                    chunk_len * HIDDEN_SIZE,
                    dir,
                    &format!("layer{l}_dense_mlp_out.f32"),
                );
                self.dump_f32(
                    s_main,
                    pws.d_router_logits,
                    chunk_len * NUM_EXPERTS,
                    dir,
                    &format!("layer{l}_router_logits.f32"),
                );
                self.dump_i32(
                    s_main,
                    pws.d_moe_topk_idx,
                    chunk_len * TOP_K_EXPERTS,
                    dir,
                    &format!("layer{l}_topk_idx.i32"),
                );
                self.dump_f32(
                    s_main,
                    pws.d_moe_topk_weights,
                    chunk_len * TOP_K_EXPERTS,
                    dir,
                    &format!("layer{l}_topk_weights.f32"),
                );
            }

            {
                let mut res = pws.d_residual;
                let mut mlpo = pws.d_mlp_out;
                let mut yts = pws.d_moe_y_tok_slot;
                let mut tkw = pws.d_moe_topk_weights;
                let mut w1 = lw.post_feedforward_layernorm_1;
                let mut w2 = lw.post_feedforward_layernorm_2;
                let mut wp = lw.post_feedforward_layernorm;
                let mut sc = dws.layer_scalar_ptr(l);
                let mut w_next = if l + 1 < NUM_LAYERS {
                    self.weights.layers[l + 1].input_layernorm
                } else if is_last_chunk && dump_dir.is_some() {
                    self.weights.final_norm
                } else {
                    0
                };
                let mut next_normed = if w_next != 0 { pws.d_x_norm } else { 0 };
                let mut moe_dump = if want_dump { d_dump_moe } else { 0 };
                let mut last_only = if l + 1 == NUM_LAYERS && dump_dir.is_none() {
                    1i32
                } else {
                    0i32
                };
                let mut params = [
                    arg_ptr(&mut res),
                    arg_ptr(&mut mlpo),
                    arg_ptr(&mut yts),
                    arg_ptr(&mut tkw),
                    arg_ptr(&mut w1),
                    arg_ptr(&mut w2),
                    arg_ptr(&mut wp),
                    arg_ptr(&mut sc),
                    arg_ptr(&mut w_next),
                    arg_ptr(&mut next_normed),
                    arg_ptr(&mut moe_dump),
                    arg_ptr(&mut m_i32),
                    arg_ptr(&mut last_only),
                    arg_ptr(&mut eps),
                ];
                cuda.launch(
                    k.prefill_boundary_b_fused,
                    (chunk_len as u32, 1, 1),
                    (352, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }

            if want_dump {
                let dir = dump_dir.unwrap();
                self.dump_bf16(
                    s_main,
                    d_dump_moe,
                    d_dump_f32,
                    chunk_len * HIDDEN_SIZE,
                    dir,
                    &format!("layer{l}_moe_out.f32"),
                );
                self.dump_bf16(
                    s_main,
                    pws.d_residual,
                    d_dump_f32,
                    chunk_len * HIDDEN_SIZE,
                    dir,
                    &format!("layer{l}_output.f32"),
                );
            }
        }

        if !is_last_chunk {
            return;
        }

        if let Some(dir) = dump_dir {
            self.dump_bf16(
                s_main,
                pws.d_x_norm,
                d_dump_f32,
                chunk_len * HIDDEN_SIZE,
                dir,
                "final_norm_out.f32",
            );
        }

        let total_len = (start_pos + chunk_len) as i32;
        dws.reset_control_state_async(cuda, s_main, 0, total_len, total_len, 0);

        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        if let Some(dir) = dump_dir {
            let h_last_normed = pws.d_x_norm + ((chunk_len - 1) * HIDDEN_SIZE * 2) as u64;
            {
                let mut w_emb = self.weights.embed_tokens;
                let mut h = h_last_normed;
                let mut null_nw: CuDevicePtr = 0;
                let mut cap0 = 0.0f32;
                let mut out_l = dws.d_logits;
                let mut params = [
                    arg_ptr(&mut w_emb),
                    arg_ptr(&mut h),
                    arg_ptr(&mut null_nw),
                    arg_ptr(&mut cap0),
                    arg_ptr(&mut out_l),
                ];
                cuda.launch_pdl(
                    k.tk_lm_head_rmsnorm_logits_pdl,
                    (LM_HEAD_BLOCKS as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
            self.dump_f32(
                s_main,
                dws.d_logits,
                VOCAB_SIZE,
                dir,
                "prefill_last_logits_pre_softcap.f32",
            );
            {
                let mut in_l = dws.d_logits;
                let mut out_l = dws.d_logits;
                let mut n = VOCAB_SIZE as i32;
                let mut cap = FINAL_LOGIT_SOFTCAP;
                let mut params = [
                    arg_ptr(&mut in_l),
                    arg_ptr(&mut out_l),
                    arg_ptr(&mut n),
                    arg_ptr(&mut cap),
                ];
                cuda.launch(
                    k.prefill_logit_softcap_f32,
                    (((VOCAB_SIZE + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
            self.dump_f32(
                s_main,
                dws.d_logits,
                VOCAB_SIZE,
                dir,
                "prefill_last_logits.f32",
            );
            {
                let mut logits = dws.d_logits;
                let mut vocab = VOCAB_SIZE as i32;
                let mut temp = sampling.temperature;
                let mut topk = sampling.top_k as i32;
                let mut topp = sampling.top_p;
                let mut seed = sampling.seed ^ PREFILL_SEED_XOR;
                let mut cval = dws.d_sample_scratch;
                let mut cidx = dws.d_sample_scratch + 65_536;
                let mut rcnt = dws.d_lm_retire_cnt;
                let mut tok_id = dws.d_token_id;
                let mut n0: CuDevicePtr = 0;
                let mut n1: CuDevicePtr = 0;
                let mut n2: CuDevicePtr = 0;
                let mut n3: CuDevicePtr = 0;
                let mut n4: CuDevicePtr = 0;
                let mut ign = 0i32;
                let mut params = [
                    arg_ptr(&mut logits),
                    arg_ptr(&mut vocab),
                    arg_ptr(&mut temp),
                    arg_ptr(&mut topk),
                    arg_ptr(&mut topp),
                    arg_ptr(&mut seed),
                    arg_ptr(&mut cval),
                    arg_ptr(&mut cidx),
                    arg_ptr(&mut rcnt),
                    arg_ptr(&mut tok_id),
                    arg_ptr(&mut n0),
                    arg_ptr(&mut n1),
                    arg_ptr(&mut n2),
                    arg_ptr(&mut n3),
                    arg_ptr(&mut n4),
                    arg_ptr(&mut ign),
                ];
                cuda.launch_pdl(
                    k.sample_topk_topp_self_feed,
                    (64, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
        } else if is_greedy {
            let h_last_raw = pws.d_residual + ((chunk_len - 1) * HIDDEN_SIZE * 2) as u64;
            let mut w_emb = self.weights.embed_tokens;
            let mut h = h_last_raw;
            let mut fnw = self.weights.final_norm;
            let mut bmv = dws.d_lm_blk_max_val;
            let mut bmi = dws.d_lm_blk_max_idx;
            let mut rcnt = dws.d_lm_retire_cnt;
            let mut tok_id = dws.d_token_id;
            let mut n0: CuDevicePtr = 0;
            let mut n1: CuDevicePtr = 0;
            let mut n2: CuDevicePtr = 0;
            let mut n3: CuDevicePtr = 0;
            let mut n4: CuDevicePtr = 0;
            let mut ign = 0i32;
            let mut params = [
                arg_ptr(&mut w_emb),
                arg_ptr(&mut h),
                arg_ptr(&mut fnw),
                arg_ptr(&mut bmv),
                arg_ptr(&mut bmi),
                arg_ptr(&mut rcnt),
                arg_ptr(&mut tok_id),
                arg_ptr(&mut n0),
                arg_ptr(&mut n1),
                arg_ptr(&mut n2),
                arg_ptr(&mut n3),
                arg_ptr(&mut n4),
                arg_ptr(&mut ign),
            ];
            cuda.launch_pdl(
                k.tk_lm_head_rmsnorm_1pass_pdl,
                (LM_HEAD_BLOCKS as u32, 1, 1),
                (256, 1, 1),
                0,
                s_main,
                &mut params,
            );
        } else {
            let h_last_raw = pws.d_residual + ((chunk_len - 1) * HIDDEN_SIZE * 2) as u64;
            {
                let mut w_emb = self.weights.embed_tokens;
                let mut h = h_last_raw;
                let mut fnw = self.weights.final_norm;
                let mut cap = FINAL_LOGIT_SOFTCAP;
                let mut out_l = dws.d_logits;
                let mut params = [
                    arg_ptr(&mut w_emb),
                    arg_ptr(&mut h),
                    arg_ptr(&mut fnw),
                    arg_ptr(&mut cap),
                    arg_ptr(&mut out_l),
                ];
                cuda.launch_pdl(
                    k.tk_lm_head_rmsnorm_logits_pdl,
                    (LM_HEAD_BLOCKS as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
            {
                let mut logits = dws.d_logits;
                let mut vocab = VOCAB_SIZE as i32;
                let mut temp = sampling.temperature;
                let mut topk = sampling.top_k as i32;
                let mut topp = sampling.top_p;
                let mut seed = sampling.seed ^ PREFILL_SEED_XOR;
                let mut cval = dws.d_sample_scratch;
                let mut cidx = dws.d_sample_scratch + 65_536;
                let mut rcnt = dws.d_lm_retire_cnt;
                let mut tok_id = dws.d_token_id;
                let mut n0: CuDevicePtr = 0;
                let mut n1: CuDevicePtr = 0;
                let mut n2: CuDevicePtr = 0;
                let mut n3: CuDevicePtr = 0;
                let mut n4: CuDevicePtr = 0;
                let mut ign = 0i32;
                let mut params = [
                    arg_ptr(&mut logits),
                    arg_ptr(&mut vocab),
                    arg_ptr(&mut temp),
                    arg_ptr(&mut topk),
                    arg_ptr(&mut topp),
                    arg_ptr(&mut seed),
                    arg_ptr(&mut cval),
                    arg_ptr(&mut cidx),
                    arg_ptr(&mut rcnt),
                    arg_ptr(&mut tok_id),
                    arg_ptr(&mut n0),
                    arg_ptr(&mut n1),
                    arg_ptr(&mut n2),
                    arg_ptr(&mut n3),
                    arg_ptr(&mut n4),
                    arg_ptr(&mut ign),
                ];
                cuda.launch_pdl(
                    k.sample_topk_topp_self_feed,
                    (64, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
        }
    }

    fn warmup_prefill_graph(&mut self, token_ids: &[u32], sampling: &SamplingConfig) {
        let seq_len = token_ids.len();
        if seq_len == 0 || seq_len > 128 {
            return;
        }
        let key: PrefillGraphKey = (
            seq_len,
            sampling.temperature.to_bits(),
            sampling.top_p.to_bits(),
            sampling.top_k,
            sampling.seed,
        );
        if self.prefill_graph_key == Some(key) && !self.prefill_graph_exec.is_null() {
            return;
        }
        self.ensure_prefill_capacity(seq_len);
        let host_ids: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        self.runtime.cuda.memcpy_htod(self.d_prompt_tokens, &host_ids);
        let s_main = self.decode_graph.stream_main;
        let s_aux = self.decode_graph.stream_aux;
        self.emit_prefill_chunk(
            &self.kv_cache.layers,
            self.d_prompt_tokens,
            seq_len,
            0,
            true,
            sampling,
            None,
            0,
            0,
        );
        self.runtime.cuda.stream_sync(s_main);
        self.runtime.cuda.stream_sync(s_aux);

        self.destroy_prefill_graph();
        self.runtime.cuda.check(
            unsafe {
                (self.runtime.cuda.stream_begin_capture_v2)(
                    s_main,
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            },
            "cuStreamBeginCapture_v2(prefill)",
        );
        self.emit_prefill_chunk(
            &self.kv_cache.layers,
            self.d_prompt_tokens,
            seq_len,
            0,
            true,
            sampling,
            None,
            0,
            0,
        );
        let mut graph: CuGraph = null_mut();
        self.runtime.cuda.check(
            unsafe { (self.runtime.cuda.stream_end_capture)(s_main, &mut graph) },
            "cuStreamEndCapture(prefill)",
        );
        let mut graph_exec: CuGraphExec = null_mut();
        self.runtime.cuda.check(
            unsafe { (self.runtime.cuda.graph_instantiate_with_flags)(&mut graph_exec, graph, 0) },
            "cuGraphInstantiateWithFlags(prefill)",
        );
        self.runtime.cuda.check(
            unsafe { (self.runtime.cuda.graph_upload)(graph_exec, s_main) },
            "cuGraphUpload(prefill)",
        );
        self.runtime.cuda.stream_sync(s_main);
        self.prefill_graph = graph;
        self.prefill_graph_exec = graph_exec;
        self.prefill_graph_key = Some(key);
    }

    fn prefill(
        &mut self,
        token_ids: &[u32],
        sampling: &SamplingConfig,
        no_graph: bool,
        dump_dir: Option<&Path>,
    ) -> u32 {
        assert!(!token_ids.is_empty(), "prompt must have at least 1 token");
        let seq_len = token_ids.len();
        assert!(
            seq_len <= self.kv_cache.max_seq,
            "prompt length {seq_len} exceeds KvCache max_seq {}",
            self.kv_cache.max_seq
        );
        self.ensure_prefill_capacity(seq_len);

        let s_main = self.decode_graph.stream_main;
        let host_ids: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        self.runtime.cuda.memcpy_htod(self.d_prompt_tokens, &host_ids);

        let pkey: PrefillGraphKey = (
            seq_len,
            sampling.temperature.to_bits(),
            sampling.top_p.to_bits(),
            sampling.top_k,
            sampling.seed,
        );
        if !no_graph
            && dump_dir.is_none()
            && self.prefill_graph_key == Some(pkey)
            && !self.prefill_graph_exec.is_null()
        {
            self.runtime.cuda.check(
                unsafe { (self.runtime.cuda.graph_launch)(self.prefill_graph_exec, s_main) },
                "cuGraphLaunch(prefill)",
            );
            self.runtime.cuda.memcpy_dtoh_async(
                self.h_out_tokens.as_void_ptr(),
                self.decode_ws.d_token_id,
                4,
                s_main,
            );
            self.runtime.cuda.stream_sync(s_main);
            return self.h_out_tokens.as_slice()[0] as u32;
        }

        let max_chunk = seq_len.min(PREFILL_CHUNK_SIZE);
        let (d_dump_f32, d_dump_moe) = if dump_dir.is_some() {
            (
                self.runtime.cuda.alloc(max_chunk * HIDDEN_SIZE * 4),
                self.runtime.cuda.alloc(max_chunk * HIDDEN_SIZE * 2),
            )
        } else {
            (0, 0)
        };

        let mut pos = 0usize;
        while pos < seq_len {
            let end = (pos + PREFILL_CHUNK_SIZE).min(seq_len);
            let chunk_len = end - pos;
            let is_last = end == seq_len;
            let d_chunk_toks = self.d_prompt_tokens + (pos * 4) as u64;
            self.emit_prefill_chunk(
                &self.kv_cache.layers,
                d_chunk_toks,
                chunk_len,
                pos,
                is_last,
                sampling,
                dump_dir,
                d_dump_f32,
                d_dump_moe,
            );
            pos = end;
        }

        self.runtime.cuda.memcpy_dtoh_async(
            self.h_out_tokens.as_void_ptr(),
            self.decode_ws.d_token_id,
            4,
            s_main,
        );
        self.runtime.cuda.stream_sync(s_main);

        if d_dump_f32 != 0 {
            self.runtime.cuda.free(d_dump_f32);
        }
        if d_dump_moe != 0 {
            self.runtime.cuda.free(d_dump_moe);
        }

        self.h_out_tokens.as_slice()[0] as u32
    }

    fn ensure_decode_graph(&mut self, sampling: &SamplingConfig, ignore_eos: bool) {
        let key = (
            sampling.temperature.to_bits(),
            sampling.top_p.to_bits(),
            sampling.top_k,
            sampling.seed,
            ignore_eos,
        );
        if self.graph_key == Some(key) && self.decode_graph.is_captured() {
            return;
        }
        let cuda = &self.runtime.cuda;
        let decode_graph = &mut self.decode_graph;
        let weights = &self.weights;
        let kv_cache = &self.kv_cache;
        let decode_ws = &self.decode_ws;
        let kernels = &self.kernels;
        let tmp_self = DecodeStepRef {
            weights,
            kv_layers: &kv_cache.layers,
            decode_ws,
            kernels,
        };
        decode_graph.capture(cuda, |ctx| {
            tmp_self.emit(ctx, sampling, ignore_eos);
        });
        self.graph_key = Some(key);
    }

    fn decode_eager(
        &mut self,
        steps: usize,
        sampling: &SamplingConfig,
        ignore_eos: bool,
        mut on_token: Option<&mut dyn FnMut(u32)>,
    ) -> (Vec<u32>, Option<u32>) {
        let mut out = Vec::with_capacity(steps);
        let mut stop_tok = None;
        let s0 = self.decode_graph.stream_main;
        for step in 0..steps {
            let tmp_self = DecodeStepRef {
                weights: &self.weights,
                kv_layers: &self.kv_cache.layers,
                decode_ws: &self.decode_ws,
                kernels: &self.kernels,
            };
            self.decode_graph.run_eager(&self.runtime.cuda, |ctx| {
                tmp_self.emit(ctx, sampling, ignore_eos);
            });
            self.runtime.cuda.memcpy_dtoh_async(
                self.h_out_tokens.as_void_ptr(),
                self.decode_ws.d_out_tokens + (step * 4) as u64,
                4,
                s0,
            );
            self.runtime.cuda.stream_sync(s0);
            let tok = self.h_out_tokens.as_slice()[0] as u32;
            out.push(tok);
            if let Some(cb) = on_token.as_deref_mut() {
                cb(tok);
            }
            if is_eos_token(tok, ignore_eos) {
                stop_tok = Some(tok);
                break;
            }
        }
        (out, stop_tok)
    }

    fn decode_graph(
        &mut self,
        steps: usize,
        sampling: &SamplingConfig,
        ignore_eos: bool,
        stream_tokens: bool,
        mut on_token: Option<&mut dyn FnMut(u32)>,
    ) -> (Vec<u32>, Option<u32>) {
        self.ensure_decode_graph(sampling, ignore_eos);
        let mut out = Vec::with_capacity(steps);
        let mut stop_tok = None;
        let s0 = self.decode_graph.stream_main;
        if ignore_eos && !stream_tokens {
            self.decode_graph.launch_n(&self.runtime.cuda, steps);
            self.runtime.cuda.memcpy_dtoh_async(
                self.h_out_tokens.as_void_ptr(),
                self.decode_ws.d_out_tokens,
                steps * 4,
                s0,
            );
            self.decode_graph.sync(&self.runtime.cuda);
            for &raw in &self.h_out_tokens.as_slice()[..steps] {
                let tok = raw as u32;
                out.push(tok);
                if let Some(cb) = on_token.as_deref_mut() {
                    cb(tok);
                }
            }
            return (out, None);
        }

        let mut done = 0usize;
        while done < steps {
            self.decode_graph.launch(&self.runtime.cuda);
            self.runtime.cuda.memcpy_dtoh_async(
                self.h_out_tokens.as_void_ptr(),
                self.decode_ws.d_out_tokens + (done * 4) as u64,
                4,
                s0,
            );
            self.decode_graph.sync(&self.runtime.cuda);
            let tok = self.h_out_tokens.as_slice()[0] as u32;
            out.push(tok);
            if let Some(cb) = on_token.as_deref_mut() {
                cb(tok);
            }
            done += 1;
            if is_eos_token(tok, ignore_eos) {
                stop_tok = Some(tok);
                break;
            }
        }
        (out, stop_tok)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        sampling: &SamplingConfig,
        ignore_eos: bool,
        no_graph: bool,
        stream_tokens: bool,
        dump_dir: Option<&Path>,
        mut on_token: Option<&mut dyn FnMut(u32)>,
    ) -> GenerateOutcome {
        if max_tokens == 0 {
            return GenerateOutcome {
                generated_token_ids: Vec::new(),
                ttft_ms: 0.0,
                decode_time_s: 0.0,
                e2e_time_s: 0.0,
                finish_reason: "length".to_string(),
                stop_token_id: None,
            };
        }

        if !no_graph && max_tokens > 1 {
            self.ensure_decode_graph(sampling, ignore_eos);
        }

        let t_start = Instant::now();
        let first_tok = self.prefill(prompt_ids, sampling, no_graph, dump_dir);
        let ttft_s = t_start.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_tokens);
        generated.push(first_tok);
        if let Some(cb) = on_token.as_deref_mut() {
            cb(first_tok);
        }

        if is_eos_token(first_tok, ignore_eos) {
            return GenerateOutcome {
                generated_token_ids: generated,
                ttft_ms: ttft_s * 1000.0,
                decode_time_s: 0.0,
                e2e_time_s: ttft_s,
                finish_reason: "stop".to_string(),
                stop_token_id: Some(first_tok),
            };
        }

        if max_tokens == 1 {
            return GenerateOutcome {
                generated_token_ids: generated,
                ttft_ms: ttft_s * 1000.0,
                decode_time_s: 0.0,
                e2e_time_s: ttft_s,
                finish_reason: "length".to_string(),
                stop_token_id: None,
            };
        }

        let remaining = max_tokens - 1;
        let t_dec = Instant::now();
        let (more_toks, stop_tok) = if no_graph {
            self.decode_eager(remaining, sampling, ignore_eos, on_token)
        } else {
            self.decode_graph(remaining, sampling, ignore_eos, stream_tokens, on_token)
        };
        let decode_time_s = t_dec.elapsed().as_secs_f64();
        let e2e_time_s = t_start.elapsed().as_secs_f64();
        generated.extend_from_slice(&more_toks);

        let finish_reason = if stop_tok.is_some() {
            "stop".to_string()
        } else {
            "length".to_string()
        };

        GenerateOutcome {
            generated_token_ids: generated,
            ttft_ms: ttft_s * 1000.0,
            decode_time_s,
            e2e_time_s,
            finish_reason,
            stop_token_id: stop_tok,
        }
    }

    fn tune_batch_lt_plans(&mut self, batch_size: usize, is_greedy: bool) {
        let s_hi = self.decode_graph.stream_main;
        let ws_limit = self.runtime.cublas_workspace_bytes;
        let b = batch_size as i32;
        let bws = self.batch_ws.as_ref().expect("batch_ws missing");
        let l0 = &self.weights.layers[0];
        let l5 = &self.weights.layers[5];
        self.runtime.tune_lt_plan_bf16_rowmajor(
            s_hi,
            b,
            8192,
            HIDDEN_SIZE as i32,
            bws.d_x_norm,
            l0.qkv_proj,
            bws.d_qkv_raw,
            CUDA_R_16BF,
            0,
            ws_limit,
        );
        self.runtime.tune_lt_plan_bf16_rowmajor(
            s_hi,
            b,
            HIDDEN_SIZE as i32,
            SLIDING_Q_DIM as i32,
            bws.d_attn_out,
            l0.o_proj,
            bws.d_o_proj_out,
            CUDA_R_16BF,
            0,
            ws_limit,
        );
        self.runtime.tune_lt_plan_bf16_rowmajor(
            s_hi,
            b,
            9216,
            HIDDEN_SIZE as i32,
            bws.d_x_norm,
            l5.qk_proj,
            bws.d_qkv_raw,
            CUDA_R_16BF,
            0,
            ws_limit,
        );
        self.runtime.tune_lt_plan_bf16_rowmajor(
            s_hi,
            b,
            HIDDEN_SIZE as i32,
            GLOBAL_Q_DIM as i32,
            bws.d_attn_out,
            l5.o_proj,
            bws.d_o_proj_out,
            CUDA_R_16BF,
            0,
            ws_limit,
        );
        self.runtime.tune_lt_plan_bf16_rowmajor(
            s_hi,
            b,
            (2 * DENSE_INTERMEDIATE_SIZE) as i32,
            HIDDEN_SIZE as i32,
            bws.d_x_mlp,
            l0.mlp_gate_up_proj,
            bws.d_mlp_gate_up,
            CUDA_R_16BF,
            0,
            ws_limit,
        );
        self.runtime.tune_lt_plan_bf16_rowmajor(
            s_hi,
            b,
            HIDDEN_SIZE as i32,
            DENSE_INTERMEDIATE_SIZE as i32,
            bws.d_mlp_mid,
            l0.mlp_down_proj,
            bws.d_mlp_out,
            CUDA_R_16BF,
            0,
            ws_limit,
        );
        let lm_dtype = if is_greedy { CUDA_R_16BF } else { CUDA_R_32F };
        self.runtime.tune_lt_plan_bf16_rowmajor(
            s_hi,
            b,
            VOCAB_SIZE as i32,
            HIDDEN_SIZE as i32,
            bws.d_x_norm,
            self.weights.embed_tokens,
            bws.d_logits,
            lm_dtype,
            0,
            ws_limit,
        );
        self.runtime.cuda.stream_sync(s_hi);
    }

    fn emit_batch_decode_step(
        &self,
        batch_size: usize,
        sampling: &SamplingConfig,
        ignore_eos: bool,
    ) {
        let cuda = &self.runtime.cuda;
        let s_hi = self.decode_graph.stream_main;
        let s_lo = self.decode_graph.stream_aux;
        let ev_fork = self.decode_graph.ev_fork;
        let ev_join = self.decode_graph.ev_join;
        let bws = self.batch_ws.as_ref().expect("batch_ws missing");
        let bkv = self.batch_kv.as_ref().expect("batch_kv missing");
        let dws = &self.decode_ws;
        let k = &self.kernels;
        let ws_limit = self.runtime.cublas_workspace_bytes;

        let mut bb = batch_size as i32;
        let mut eps = RMS_NORM_EPS;
        let mut scale = 1.0f32;
        let mut sl_splits = batch_sliding_splits(batch_size);
        let mut gl_splits = batch_global_splits(batch_size);
        let use_simt = batch_size <= 8;
        let b_splits = if batch_size > 16 { 2u32 } else { 1u32 };
        let mt_simt = batch_moe_max_tiles(batch_size, 4);
        let mt_tc = batch_moe_max_tiles(batch_size, 16);

        {
            let mut p_ids = bws.d_token_ids;
            let mut p_emb = self.weights.embed_tokens;
            let mut p_nw = self.weights.layers[0].input_layernorm;
            let mut p_res = bws.d_residual;
            let mut p_hn = bws.d_x_norm;
            let mut params = [
                arg_ptr(&mut p_ids),
                arg_ptr(&mut p_emb),
                arg_ptr(&mut p_nw),
                arg_ptr(&mut p_res),
                arg_ptr(&mut p_hn),
                arg_ptr(&mut bb),
                arg_ptr(&mut eps),
            ];
            cuda.launch_pdl(
                k.batch_embed_decode_self_feed,
                (batch_size as u32, 1, 1),
                (352, 1, 1),
                0,
                s_hi,
                &mut params,
            );
        }

        for l in 0..NUM_LAYERS {
            let lw = &self.weights.layers[l];
            let kv = &bkv.layers[l];

            if !lw.is_global {
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_hi,
                    bb,
                    8192,
                    HIDDEN_SIZE as i32,
                    bws.d_x_norm,
                    lw.qkv_proj,
                    bws.d_qkv_raw,
                    CUDA_R_16BF,
                    0,
                    ws_limit,
                );
                {
                    let mut qr = bws.d_qkv_raw;
                    let mut kr = bws.d_qkv_raw + (SLIDING_Q_DIM * 2) as u64;
                    let mut vr = bws.d_qkv_raw + ((SLIDING_Q_DIM + SLIDING_KV_DIM) * 2) as u64;
                    let mut qs = 8192i32;
                    let mut ks = 8192i32;
                    let mut vs = 8192i32;
                    let mut qnw = lw.q_norm;
                    let mut knw = lw.k_norm;
                    let mut inv_f = dws.d_inv_freq_sliding;
                    let mut qo = bws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut d_pos = bws.d_pos;
                    let mut params = [
                        arg_ptr(&mut qr),
                        arg_ptr(&mut qs),
                        arg_ptr(&mut kr),
                        arg_ptr(&mut ks),
                        arg_ptr(&mut vr),
                        arg_ptr(&mut vs),
                        arg_ptr(&mut qnw),
                        arg_ptr(&mut knw),
                        arg_ptr(&mut inv_f),
                        arg_ptr(&mut qo),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut bb),
                        arg_ptr(&mut eps),
                    ];
                    cuda.launch_pdl(
                        k.batch_qkvn_rope_append_sliding,
                        (32, batch_size as u32, 1),
                        (128, 1, 1),
                        0,
                        s_hi,
                        &mut params,
                    );
                }
                {
                    let mut qo = bws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut po = bws.d_attn_partial_o;
                    let mut pml = bws.d_attn_partial_ml;
                    let mut d_pos = bws.d_pos;
                    let mut ao = bws.d_attn_out;
                    let mut asp = [
                        arg_ptr(&mut qo),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut po),
                        arg_ptr(&mut pml),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut bb),
                        arg_ptr(&mut sl_splits),
                        arg_ptr(&mut scale),
                    ];
                    cuda.launch_pdl(
                        k.batch_attn_decode_sliding_split,
                        (8, sl_splits as u32, batch_size as u32),
                        (256, 1, 1),
                        0,
                        s_hi,
                        &mut asp,
                    );
                    let mut ard = [
                        arg_ptr(&mut po),
                        arg_ptr(&mut pml),
                        arg_ptr(&mut ao),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut bb),
                        arg_ptr(&mut sl_splits),
                    ];
                    cuda.launch_pdl(
                        k.batch_attn_decode_sliding_reduce,
                        (16, 4, batch_size as u32),
                        (32, 1, 1),
                        0,
                        s_hi,
                        &mut ard,
                    );
                }
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_hi,
                    bb,
                    HIDDEN_SIZE as i32,
                    SLIDING_Q_DIM as i32,
                    bws.d_attn_out,
                    lw.o_proj,
                    bws.d_o_proj_out,
                    CUDA_R_16BF,
                    0,
                    ws_limit,
                );
            } else {
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_hi,
                    bb,
                    9216,
                    HIDDEN_SIZE as i32,
                    bws.d_x_norm,
                    lw.qk_proj,
                    bws.d_qkv_raw,
                    CUDA_R_16BF,
                    0,
                    ws_limit,
                );
                {
                    let mut qr = bws.d_qkv_raw;
                    let mut kr = bws.d_qkv_raw + (GLOBAL_Q_DIM * 2) as u64;
                    let mut qs = 9216i32;
                    let mut ks = 9216i32;
                    let mut qnw = lw.q_norm;
                    let mut knw = lw.k_norm;
                    let mut inv_f = dws.d_inv_freq_global;
                    let mut qo = bws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut d_pos = bws.d_pos;
                    let mut max_seq = kv.cache_cap;
                    let mut params = [
                        arg_ptr(&mut qr),
                        arg_ptr(&mut qs),
                        arg_ptr(&mut kr),
                        arg_ptr(&mut ks),
                        arg_ptr(&mut qnw),
                        arg_ptr(&mut knw),
                        arg_ptr(&mut inv_f),
                        arg_ptr(&mut qo),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut bb),
                        arg_ptr(&mut max_seq),
                        arg_ptr(&mut eps),
                    ];
                    cuda.launch_pdl(
                        k.batch_qkvn_rope_append_global,
                        (18, batch_size as u32, 1),
                        (256, 1, 1),
                        0,
                        s_hi,
                        &mut params,
                    );
                }
                {
                    let mut qo = bws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut po = bws.d_attn_partial_o;
                    let mut pml = bws.d_attn_partial_ml;
                    let mut d_pos = bws.d_pos;
                    let mut max_seq = kv.cache_cap;
                    let mut ao = bws.d_attn_out;
                    let mut asp = [
                        arg_ptr(&mut qo),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut po),
                        arg_ptr(&mut pml),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut bb),
                        arg_ptr(&mut max_seq),
                        arg_ptr(&mut gl_splits),
                        arg_ptr(&mut scale),
                    ];
                    cuda.launch_pdl(
                        k.batch_attn_decode_global_split,
                        (2, gl_splits as u32, batch_size as u32),
                        (128, 1, 1),
                        100_352,
                        s_hi,
                        &mut asp,
                    );
                    let mut ard = [
                        arg_ptr(&mut po),
                        arg_ptr(&mut pml),
                        arg_ptr(&mut ao),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut bb),
                        arg_ptr(&mut gl_splits),
                    ];
                    cuda.launch_pdl(
                        k.batch_attn_decode_global_reduce,
                        (16, 8, batch_size as u32),
                        (32, 1, 1),
                        0,
                        s_hi,
                        &mut ard,
                    );
                }
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_hi,
                    bb,
                    HIDDEN_SIZE as i32,
                    GLOBAL_Q_DIM as i32,
                    bws.d_attn_out,
                    lw.o_proj,
                    bws.d_o_proj_out,
                    CUDA_R_16BF,
                    0,
                    ws_limit,
                );
            }

            {
                let mut res = bws.d_residual;
                let mut ao = bws.d_o_proj_out;
                let mut wpa = lw.post_attention_layernorm;
                let mut wp1 = lw.pre_feedforward_layernorm;
                let mut wp2 = lw.pre_feedforward_layernorm_2;
                let mut wrs = lw.router_scale;
                let mut omlp = bws.d_x_mlp;
                let mut omoe = bws.d_x_moe;
                let mut ortr = bws.d_x_router;
                let mut params = [
                    arg_ptr(&mut res),
                    arg_ptr(&mut ao),
                    arg_ptr(&mut wpa),
                    arg_ptr(&mut wp1),
                    arg_ptr(&mut wp2),
                    arg_ptr(&mut wrs),
                    arg_ptr(&mut omlp),
                    arg_ptr(&mut omoe),
                    arg_ptr(&mut ortr),
                    arg_ptr(&mut bb),
                    arg_ptr(&mut eps),
                ];
                cuda.launch_pdl(
                    k.batch_boundary_a,
                    (batch_size as u32, 1, 1),
                    (352, 1, 1),
                    0,
                    s_hi,
                    &mut params,
                );
            }

            cuda.event_record(ev_fork, s_hi);
            cuda.stream_wait_event(s_lo, ev_fork);

            self.runtime.gemm_bf16_rowmajor_lt(
                s_hi,
                bb,
                (2 * DENSE_INTERMEDIATE_SIZE) as i32,
                HIDDEN_SIZE as i32,
                bws.d_x_mlp,
                lw.mlp_gate_up_proj,
                bws.d_mlp_gate_up,
                CUDA_R_16BF,
                0,
                ws_limit,
            );
            {
                let mut gu = bws.d_mlp_gate_up;
                let mut mid = bws.d_mlp_mid;
                let mut params = [arg_ptr(&mut gu), arg_ptr(&mut mid), arg_ptr(&mut bb)];
                cuda.launch_pdl(
                    k.batch_geglu_tanh_bf16,
                    (batch_size as u32, 1, 1),
                    (288, 1, 1),
                    0,
                    s_hi,
                    &mut params,
                );
            }
            self.runtime.gemm_bf16_rowmajor_lt(
                s_hi,
                bb,
                HIDDEN_SIZE as i32,
                DENSE_INTERMEDIATE_SIZE as i32,
                bws.d_mlp_mid,
                lw.mlp_down_proj,
                bws.d_mlp_out,
                CUDA_R_16BF,
                0,
                ws_limit,
            );

            {
                let mut xr = bws.d_x_router;
                let mut rp = lw.router_proj;
                let mut pes = lw.router_per_expert_scale;
                let mut lg = bws.d_moe_rtr_logits;
                let mut dc = bws.d_moe_done;
                let mut tki = bws.d_moe_topk_idx;
                let mut tkw = bws.d_moe_topk_weights;
                let mut sts = bws.d_moe_sorted_tok_slot;
                let mut sw = bws.d_moe_sorted_weight;
                let mut te = bws.d_moe_tile_expert;
                let mut ts = bws.d_moe_tile_m_start;
                let mut tc = bws.d_moe_tile_m_count;
                let mut tt = bws.d_moe_total_tiles;
                let mut ar = [
                    arg_ptr(&mut xr),
                    arg_ptr(&mut rp),
                    arg_ptr(&mut pes),
                    arg_ptr(&mut lg),
                    arg_ptr(&mut dc),
                    arg_ptr(&mut tki),
                    arg_ptr(&mut tkw),
                    arg_ptr(&mut sts),
                    arg_ptr(&mut sw),
                    arg_ptr(&mut te),
                    arg_ptr(&mut ts),
                    arg_ptr(&mut tc),
                    arg_ptr(&mut tt),
                    arg_ptr(&mut bb),
                ];
                let rs_fn = if use_simt {
                    k.batch_moe_router_sort_bm4
                } else {
                    k.batch_moe_router_sort_bm16
                };
                cuda.launch_pdl(rs_fn, (128, b_splits, 1), (256, 1, 1), 0, s_lo, &mut ar);

                let mut xm = bws.d_x_moe;
                let mut gu = lw.experts_gate_up_proj;
                let mut hs = bws.d_moe_h_sorted;
                let mut agu = [
                    arg_ptr(&mut xm),
                    arg_ptr(&mut gu),
                    arg_ptr(&mut sts),
                    arg_ptr(&mut te),
                    arg_ptr(&mut ts),
                    arg_ptr(&mut tc),
                    arg_ptr(&mut tt),
                    arg_ptr(&mut hs),
                ];
                if use_simt {
                    cuda.launch_pdl(
                        k.batch_moe_gate_up_gelu_simt_bm4,
                        (88, mt_simt, 1),
                        (256, 1, 1),
                        0,
                        s_lo,
                        &mut agu,
                    );
                } else {
                    cuda.launch_pdl(
                        k.batch_moe_gate_up_gelu_tc_bm16,
                        (11, mt_tc, 1),
                        (256, 1, 1),
                        55_296,
                        s_lo,
                        &mut agu,
                    );
                }

                let mut dn = lw.experts_down_proj;
                let mut yts = bws.d_moe_y_tok_slot;
                let mut adn = [
                    arg_ptr(&mut hs),
                    arg_ptr(&mut dn),
                    arg_ptr(&mut sts),
                    arg_ptr(&mut sw),
                    arg_ptr(&mut te),
                    arg_ptr(&mut ts),
                    arg_ptr(&mut tc),
                    arg_ptr(&mut tt),
                    arg_ptr(&mut yts),
                ];
                if use_simt {
                    cuda.launch_pdl(
                        k.batch_moe_down_simt_bm4,
                        (88, mt_simt, 1),
                        (256, 1, 1),
                        0,
                        s_lo,
                        &mut adn,
                    );
                } else {
                    cuda.launch_pdl(
                        k.batch_moe_down_tc_bm16,
                        (22, mt_tc, 1),
                        (256, 1, 1),
                        55_296,
                        s_lo,
                        &mut adn,
                    );
                }

                let mut yo = bws.d_moe_out;
                let mut ard = [arg_ptr(&mut yts), arg_ptr(&mut yo), arg_ptr(&mut bb)];
                cuda.launch_pdl(
                    k.batch_moe_reduce_finalize,
                    (batch_size as u32, 1, 1),
                    (352, 1, 1),
                    0,
                    s_lo,
                    &mut ard,
                );
            }

            cuda.event_record(ev_join, s_lo);
            cuda.stream_wait_event(s_hi, ev_join);

            {
                let mut res = bws.d_residual;
                let mut mlp = bws.d_mlp_out;
                let mut moe = bws.d_moe_out;
                let mut w1 = lw.post_feedforward_layernorm_1;
                let mut w2 = lw.post_feedforward_layernorm_2;
                let mut wp = lw.post_feedforward_layernorm;
                let mut sc = dws.layer_scalar_ptr(l);
                let mut wn = if l + 1 < NUM_LAYERS {
                    self.weights.layers[l + 1].input_layernorm
                } else {
                    self.weights.final_norm
                };
                let mut on = bws.d_x_norm;
                let mut params = [
                    arg_ptr(&mut res),
                    arg_ptr(&mut mlp),
                    arg_ptr(&mut moe),
                    arg_ptr(&mut w1),
                    arg_ptr(&mut w2),
                    arg_ptr(&mut wp),
                    arg_ptr(&mut sc),
                    arg_ptr(&mut wn),
                    arg_ptr(&mut on),
                    arg_ptr(&mut bb),
                    arg_ptr(&mut eps),
                ];
                cuda.launch_pdl(
                    k.batch_boundary_b,
                    (batch_size as u32, 1, 1),
                    (352, 1, 1),
                    0,
                    s_hi,
                    &mut params,
                );
            }
        }

        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        if is_greedy {
            self.runtime.gemm_bf16_rowmajor_lt(
                s_hi,
                bb,
                VOCAB_SIZE as i32,
                HIDDEN_SIZE as i32,
                bws.d_x_norm,
                self.weights.embed_tokens,
                bws.d_logits,
                CUDA_R_16BF,
                0,
                ws_limit,
            );
            let bps = (128usize / batch_size).max(1) as u32;
            let mut lg = bws.d_logits;
            let mut is_f32 = 0i32;
            let mut vocab = VOCAB_SIZE as i32;
            let mut sc = FINAL_LOGIT_SOFTCAP;
            let mut bv = bws.d_lm_blk_val;
            let mut bi = bws.d_lm_blk_idx;
            let mut rt = bws.d_lm_retire_cnt;
            let mut mv: CuDevicePtr = 0;
            let mut tid = bws.d_token_ids;
            let mut ot = bws.d_out_tokens;
            let mut out_stride = bws.max_output_tokens as i32;
            let mut d_pos = bws.d_pos;
            let mut d_kv = bws.d_kv_len;
            let mut d_step = bws.d_step;
            let mut d_sf = bws.d_stop_flags;
            let mut ign = if ignore_eos { 1i32 } else { 0i32 };
            let mut params = [
                arg_ptr(&mut lg),
                arg_ptr(&mut is_f32),
                arg_ptr(&mut bb),
                arg_ptr(&mut vocab),
                arg_ptr(&mut sc),
                arg_ptr(&mut bv),
                arg_ptr(&mut bi),
                arg_ptr(&mut rt),
                arg_ptr(&mut mv),
                arg_ptr(&mut tid),
                arg_ptr(&mut ot),
                arg_ptr(&mut out_stride),
                arg_ptr(&mut d_pos),
                arg_ptr(&mut d_kv),
                arg_ptr(&mut d_step),
                arg_ptr(&mut d_sf),
                arg_ptr(&mut ign),
            ];
            cuda.launch_pdl(
                k.batch_softcap_argmax_self_feed,
                (bps, batch_size as u32, 1),
                (256, 1, 1),
                0,
                s_hi,
                &mut params,
            );
        } else {
            self.runtime.gemm_bf16_rowmajor_lt(
                s_hi,
                bb,
                VOCAB_SIZE as i32,
                HIDDEN_SIZE as i32,
                bws.d_x_norm,
                self.weights.embed_tokens,
                bws.d_logits,
                CUDA_R_32F,
                0,
                ws_limit,
            );
            {
                let total_l = batch_size * VOCAB_SIZE;
                let mut in_l = bws.d_logits;
                let mut out_l = bws.d_logits;
                let mut n = total_l as i32;
                let mut cap = FINAL_LOGIT_SOFTCAP;
                let mut params = [
                    arg_ptr(&mut in_l),
                    arg_ptr(&mut out_l),
                    arg_ptr(&mut n),
                    arg_ptr(&mut cap),
                ];
                cuda.launch(
                    k.prefill_logit_softcap_f32,
                    (((total_l + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s_hi,
                    &mut params,
                );
            }
            for b in 0..batch_size {
                let mut logits = bws.d_logits + (b * VOCAB_SIZE * 4) as u64;
                let mut vocab = VOCAB_SIZE as i32;
                let mut temp = sampling.temperature;
                let mut topk = sampling.top_k as i32;
                let mut topp = sampling.top_p;
                let mut seed = sampling
                    .seed
                    .wrapping_add(((b as u64) + 1).wrapping_mul(PREFILL_SEED_XOR));
                let mut cval = dws.d_sample_scratch;
                let mut cidx = dws.d_sample_scratch + 65_536;
                let mut rcnt = bws.d_lm_retire_cnt;
                let mut tok_id = bws.d_token_ids + (b * 4) as u64;
                let mut out_toks = bws.d_out_tokens + (b * bws.max_output_tokens * 4) as u64;
                let mut d_pos = if b + 1 == batch_size { bws.d_pos } else { 0 };
                let mut d_kv = if b + 1 == batch_size { bws.d_kv_len } else { 0 };
                let mut d_step = if b + 1 == batch_size { bws.d_step } else { 0 };
                let mut d_sf = bws.d_stop_flags + (b * 4) as u64;
                let mut ign = if ignore_eos { 1i32 } else { 0i32 };
                let mut params = [
                    arg_ptr(&mut logits),
                    arg_ptr(&mut vocab),
                    arg_ptr(&mut temp),
                    arg_ptr(&mut topk),
                    arg_ptr(&mut topp),
                    arg_ptr(&mut seed),
                    arg_ptr(&mut cval),
                    arg_ptr(&mut cidx),
                    arg_ptr(&mut rcnt),
                    arg_ptr(&mut tok_id),
                    arg_ptr(&mut out_toks),
                    arg_ptr(&mut d_pos),
                    arg_ptr(&mut d_kv),
                    arg_ptr(&mut d_step),
                    arg_ptr(&mut d_sf),
                    arg_ptr(&mut ign),
                ];
                cuda.launch_pdl(
                    k.sample_topk_topp_self_feed,
                    (64, 1, 1),
                    (256, 1, 1),
                    0,
                    s_hi,
                    &mut params,
                );
            }
        }
    }

    fn ensure_batch_decode_graph(
        &mut self,
        batch_size: usize,
        sampling: &SamplingConfig,
        ignore_eos: bool,
    ) {
        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        assert!(is_greedy, "batch decode graph is greedy-only");
        let bkv_seq = self.batch_kv.as_ref().expect("batch_kv").max_seq;
        let bws_out = self.batch_ws.as_ref().expect("batch_ws").max_output_tokens;
        let key: BatchGraphKey = (batch_size, bkv_seq, bws_out, ignore_eos);
        if self.batch_graph_key == Some(key) && !self.batch_graph_exec.is_null() {
            return;
        }
        self.tune_batch_lt_plans(batch_size, true);
        let s_hi = self.decode_graph.stream_main;
        let s_lo = self.decode_graph.stream_aux;
        self.runtime.cuda.stream_sync(s_hi);
        self.runtime.cuda.stream_sync(s_lo);

        self.destroy_batch_graph();
        self.runtime.cuda.check(
            unsafe {
                (self.runtime.cuda.stream_begin_capture_v2)(
                    s_hi,
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            },
            "cuStreamBeginCapture_v2(batch_decode)",
        );
        self.emit_batch_decode_step(batch_size, sampling, ignore_eos);
        let mut graph: CuGraph = null_mut();
        self.runtime.cuda.check(
            unsafe { (self.runtime.cuda.stream_end_capture)(s_hi, &mut graph) },
            "cuStreamEndCapture(batch_decode)",
        );
        let mut graph_exec: CuGraphExec = null_mut();
        self.runtime.cuda.check(
            unsafe { (self.runtime.cuda.graph_instantiate_with_flags)(&mut graph_exec, graph, 0) },
            "cuGraphInstantiateWithFlags(batch_decode)",
        );
        self.runtime.cuda.check(
            unsafe { (self.runtime.cuda.graph_upload)(graph_exec, s_hi) },
            "cuGraphUpload(batch_decode)",
        );
        self.runtime.cuda.stream_sync(s_hi);
        self.batch_graph = graph;
        self.batch_graph_exec = graph_exec;
        self.batch_graph_key = Some(key);
    }

    fn prefill_batch_packed(
        &mut self,
        prompts: &[Vec<u32>],
        sampling: &SamplingConfig,
    ) -> Vec<u32> {
        let batch_size = prompts.len();
        let total_tokens: usize = prompts.iter().map(|p| p.len()).sum();
        let max_len = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
        assert!(total_tokens > 0 && max_len > 0);

        if total_tokens > PREFILL_CHUNK_SIZE || max_len > SLIDING_WINDOW {
            let s_main = self.decode_graph.stream_main;
            let mut first_toks = Vec::with_capacity(batch_size);
            for (b, prompt_ids) in prompts.iter().enumerate() {
                let seq_len = prompt_ids.len();
                self.ensure_prefill_capacity(seq_len);
                let host_ids: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
                self.runtime.cuda.memcpy_htod(self.d_prompt_tokens, &host_ids);
                let slot_kv = self.batch_kv.as_ref().unwrap().slot_layer_kv_caches(b);
                let mut pos = 0usize;
                while pos < seq_len {
                    let end = (pos + PREFILL_CHUNK_SIZE).min(seq_len);
                    let chunk_len = end - pos;
                    let is_last = end == seq_len;
                    let d_chunk_toks = self.d_prompt_tokens + (pos * 4) as u64;
                    self.emit_prefill_chunk(
                        &slot_kv,
                        d_chunk_toks,
                        chunk_len,
                        pos,
                        is_last,
                        sampling,
                        None,
                        0,
                        0,
                    );
                    pos = end;
                }
                self.runtime.cuda.memcpy_dtoh_async(
                    self.h_out_tokens.as_void_ptr(),
                    self.decode_ws.d_token_id,
                    4,
                    s_main,
                );
                self.runtime.cuda.stream_sync(s_main);
                first_toks.push(self.h_out_tokens.as_slice()[0] as u32);
            }
            let bws = self.batch_ws.as_ref().unwrap();
            let first_i32: Vec<i32> = first_toks.iter().map(|&t| t as i32).collect();
            self.runtime.cuda.memcpy_htod(bws.d_token_ids, &first_i32);
            return first_toks;
        }

        self.ensure_prefill_capacity(total_tokens);
        let mut packed_ids = Vec::with_capacity(total_tokens);
        let mut seq_starts = Vec::with_capacity(batch_size);
        for p in prompts {
            seq_starts.push(packed_ids.len());
            for &t in p {
                packed_ids.push(t as i32);
            }
        }
        self.runtime.cuda.memcpy_htod(self.d_prompt_tokens, &packed_ids);

        let s_main = self.decode_graph.stream_main;
        let s_aux = self.decode_graph.stream_aux;
        let ev_fork = self.decode_graph.ev_fork;
        let ev_join = self.decode_graph.ev_join;
        let cuda = &self.runtime.cuda;
        let pws = &self.prefill_ws;
        let dws = &self.decode_ws;
        let bws = self.batch_ws.as_ref().unwrap();
        let bkv = self.batch_kv.as_ref().unwrap();
        let k = &self.kernels;

        let mut m_i32 = total_tokens as i32;
        let mut h_i32 = HIDDEN_SIZE as i32;
        let mut eps = RMS_NORM_EPS;
        let ws_main = 24 * 1024 * 1024usize;
        let ws_aux_off = 24 * 1024 * 1024usize;
        let ws_aux = 8 * 1024 * 1024usize;

        {
            let mut p_ids = self.d_prompt_tokens;
            let mut p_emb = self.weights.embed_tokens;
            let mut p_out = pws.d_residual;
            let mut params = [
                arg_ptr(&mut p_ids),
                arg_ptr(&mut p_emb),
                arg_ptr(&mut p_out),
                arg_ptr(&mut m_i32),
                arg_ptr(&mut h_i32),
            ];
            cuda.launch(
                k.prefill_embed_lookup_scale,
                (total_tokens as u32, 1, 1),
                (352, 1, 1),
                0,
                s_main,
                &mut params,
            );
        }
        {
            let mut p_x = pws.d_residual;
            let mut p_w = self.weights.layers[0].input_layernorm;
            let mut p_out = pws.d_x_norm;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_w),
                arg_ptr(&mut p_out),
                arg_ptr(&mut m_i32),
                arg_ptr(&mut eps),
            ];
            cuda.launch(
                k.prefill_rmsnorm_h2816,
                (total_tokens as u32, 1, 1),
                (352, 1, 1),
                0,
                s_main,
                &mut params,
            );
        }

        for l in 0..NUM_LAYERS {
            let lw = &self.weights.layers[l];
            let kv = &bkv.layers[l];

            if !lw.is_global {
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_main,
                    m_i32,
                    8192,
                    HIDDEN_SIZE as i32,
                    pws.d_x_norm,
                    lw.qkv_proj,
                    pws.d_q_raw,
                    CUDA_R_16BF,
                    0,
                    ws_main,
                );
                for (b, prompt_ids) in prompts.iter().enumerate() {
                    let slen = prompt_ids.len();
                    let off = seq_starts[b];
                    let mut slen_i32 = slen as i32;
                    let mut qkv_raw = pws.d_q_raw + (off * 8192 * 2) as u64;
                    let mut q_nw = lw.q_norm;
                    let mut k_nw = lw.k_norm;
                    let mut inv_f = dws.d_inv_freq_sliding;
                    let mut q_out = pws.d_q_rot + (off * SLIDING_Q_DIM * 2) as u64;
                    let mut kc = kv.k_cache + (b * kv.k_seq_stride_bytes) as u64;
                    let mut vc = kv.v_cache + (b * kv.v_seq_stride_bytes) as u64;
                    let mut kpo: CuDevicePtr = 0;
                    let mut vpo: CuDevicePtr = 0;
                    let mut sp = 0i32;
                    let mut p_off = 0i32;
                    let mut p_str = slen_i32;
                    let mut params = [
                        arg_ptr(&mut qkv_raw),
                        arg_ptr(&mut q_nw),
                        arg_ptr(&mut k_nw),
                        arg_ptr(&mut inv_f),
                        arg_ptr(&mut q_out),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut kpo),
                        arg_ptr(&mut vpo),
                        arg_ptr(&mut slen_i32),
                        arg_ptr(&mut sp),
                        arg_ptr(&mut p_off),
                        arg_ptr(&mut p_str),
                        arg_ptr(&mut eps),
                    ];
                    cuda.launch(
                        k.attn_qkvn_rope_append_prefill_sliding_fast,
                        (slen as u32, 2, 1),
                        (128, 1, 1),
                        0,
                        s_main,
                        &mut params,
                    );
                    let mut aout = pws.d_attn_out + (off * SLIDING_Q_DIM * 2) as u64;
                    let mut n_kv = slen_i32;
                    let mut q_off = 0i32;
                    let mut kvs = SLIDING_WINDOW as i32;
                    let mut scale = 1.0f32;
                    let mut ap = [
                        arg_ptr(&mut q_out),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut aout),
                        arg_ptr(&mut slen_i32),
                        arg_ptr(&mut n_kv),
                        arg_ptr(&mut q_off),
                        arg_ptr(&mut kvs),
                        arg_ptr(&mut scale),
                    ];
                    cuda.launch(
                        k.attn_prefill_sliding,
                        (16, ((slen + 63) / 64) as u32, 1),
                        (128, 1, 1),
                        98_304,
                        s_main,
                        &mut ap,
                    );
                }
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_main,
                    m_i32,
                    HIDDEN_SIZE as i32,
                    SLIDING_Q_DIM as i32,
                    pws.d_attn_out,
                    lw.o_proj,
                    pws.d_o_proj_out,
                    CUDA_R_16BF,
                    0,
                    ws_main,
                );
            } else {
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_main,
                    m_i32,
                    9216,
                    HIDDEN_SIZE as i32,
                    pws.d_x_norm,
                    lw.qk_proj,
                    pws.d_q_raw,
                    CUDA_R_16BF,
                    0,
                    ws_main,
                );
                for (b, prompt_ids) in prompts.iter().enumerate() {
                    let slen = prompt_ids.len();
                    let off = seq_starts[b];
                    let mut slen_i32 = slen as i32;
                    let mut qk_raw = pws.d_q_raw + (off * 9216 * 2) as u64;
                    let mut q_nw = lw.q_norm;
                    let mut k_nw = lw.k_norm;
                    let mut inv_f = dws.d_inv_freq_global;
                    let mut q_out = pws.d_q_rot + (off * GLOBAL_Q_DIM * 2) as u64;
                    let mut kc = kv.k_cache + (b * kv.k_seq_stride_bytes) as u64;
                    let mut vc = kv.v_cache + (b * kv.v_seq_stride_bytes) as u64;
                    let mut sp = 0i32;
                    let mut max_seq = kv.cache_cap;
                    let mut params = [
                        arg_ptr(&mut qk_raw),
                        arg_ptr(&mut q_nw),
                        arg_ptr(&mut k_nw),
                        arg_ptr(&mut inv_f),
                        arg_ptr(&mut q_out),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut slen_i32),
                        arg_ptr(&mut sp),
                        arg_ptr(&mut max_seq),
                        arg_ptr(&mut eps),
                    ];
                    cuda.launch(
                        k.attn_qkvn_rope_append_prefill_global_fast,
                        (slen as u32, 2, 1),
                        (256, 1, 1),
                        0,
                        s_main,
                        &mut params,
                    );
                    let mut aout = pws.d_attn_out + (off * GLOBAL_Q_DIM * 2) as u64;
                    let mut n_kv = slen_i32;
                    let mut q_off = 0i32;
                    let mut kvs = kv.cache_cap;
                    let mut scale = 1.0f32;
                    let mut ap = [
                        arg_ptr(&mut q_out),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut aout),
                        arg_ptr(&mut slen_i32),
                        arg_ptr(&mut n_kv),
                        arg_ptr(&mut q_off),
                        arg_ptr(&mut kvs),
                        arg_ptr(&mut scale),
                    ];
                    if slen >= 256 {
                        cuda.launch(
                            k.attn_prefill_global,
                            (16, ((slen + 63) / 64) as u32, 1),
                            (256, 1, 1),
                            229_376,
                            s_main,
                            &mut ap,
                        );
                    } else {
                        cuda.launch(
                            k.attn_prefill_global_small,
                            (16, ((slen + 31) / 32) as u32, 1),
                            (256, 1, 1),
                            114_688,
                            s_main,
                            &mut ap,
                        );
                    }
                }
                self.runtime.gemm_bf16_rowmajor_lt(
                    s_main,
                    m_i32,
                    HIDDEN_SIZE as i32,
                    GLOBAL_Q_DIM as i32,
                    pws.d_attn_out,
                    lw.o_proj,
                    pws.d_o_proj_out,
                    CUDA_R_16BF,
                    0,
                    ws_main,
                );
            }

            {
                let mut ao = pws.d_o_proj_out;
                let mut wpa = lw.post_attention_layernorm;
                let mut r1 = pws.d_residual;
                let mut wpf1 = lw.pre_feedforward_layernorm;
                let mut wpf2 = lw.pre_feedforward_layernorm_2;
                let mut wrs = lw.router_scale;
                let mut r2 = pws.d_residual;
                let mut xmlp = pws.d_x_mlp;
                let mut xmoe = pws.d_x_moe;
                let mut xrtr = pws.d_x_router;
                let mut params = [
                    arg_ptr(&mut ao),
                    arg_ptr(&mut wpa),
                    arg_ptr(&mut r1),
                    arg_ptr(&mut wpf1),
                    arg_ptr(&mut wpf2),
                    arg_ptr(&mut wrs),
                    arg_ptr(&mut r2),
                    arg_ptr(&mut xmlp),
                    arg_ptr(&mut xmoe),
                    arg_ptr(&mut xrtr),
                    arg_ptr(&mut m_i32),
                    arg_ptr(&mut eps),
                ];
                cuda.launch(
                    k.prefill_post_attn_residual_pre_ffn,
                    (total_tokens as u32, 1, 1),
                    (352, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }

            cuda.event_record(ev_fork, s_main);
            cuda.stream_wait_event(s_aux, ev_fork);

            self.runtime.gemm_bf16_rowmajor_lt(
                s_aux,
                m_i32,
                NUM_EXPERTS as i32,
                HIDDEN_SIZE as i32,
                pws.d_x_router,
                lw.router_proj,
                pws.d_router_logits,
                CUDA_R_32F,
                ws_aux_off,
                ws_aux,
            );
            {
                let mut rl = pws.d_router_logits;
                let mut pes = lw.router_per_expert_scale;
                let mut tki = pws.d_moe_topk_idx;
                let mut tkw = pws.d_moe_topk_weights;
                let mut params = [
                    arg_ptr(&mut rl),
                    arg_ptr(&mut pes),
                    arg_ptr(&mut tki),
                    arg_ptr(&mut tkw),
                    arg_ptr(&mut m_i32),
                ];
                cuda.launch(
                    k.moe_prefill_router_top8,
                    (((total_tokens + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    s_aux,
                    &mut params,
                );
            }

            self.runtime.gemm_bf16_rowmajor_lt(
                s_main,
                m_i32,
                (2 * DENSE_INTERMEDIATE_SIZE) as i32,
                HIDDEN_SIZE as i32,
                pws.d_x_mlp,
                lw.mlp_gate_up_proj,
                pws.d_mlp_gate_up,
                CUDA_R_16BF,
                0,
                ws_main,
            );
            {
                let mut gu = pws.d_mlp_gate_up;
                let mut mid = pws.d_mlp_mid;
                let mut inter = DENSE_INTERMEDIATE_SIZE as i32;
                let total_vecs = total_tokens * (DENSE_INTERMEDIATE_SIZE / 8);
                let mut params = [
                    arg_ptr(&mut gu),
                    arg_ptr(&mut mid),
                    arg_ptr(&mut m_i32),
                    arg_ptr(&mut inter),
                ];
                cuda.launch(
                    k.prefill_geglu_tanh_bf16,
                    (((total_vecs + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
            self.runtime.gemm_bf16_rowmajor_lt(
                s_main,
                m_i32,
                HIDDEN_SIZE as i32,
                DENSE_INTERMEDIATE_SIZE as i32,
                pws.d_mlp_mid,
                lw.mlp_down_proj,
                pws.d_mlp_out,
                CUDA_R_16BF,
                0,
                ws_main,
            );

            let total_pairs = total_tokens * TOP_K_EXPERTS;
            let mut t_i32 = total_pairs as i32;
            let tile_m: usize = if total_tokens <= 96 {
                32
            } else if total_tokens <= 256 {
                64
            } else {
                128
            };
            let max_tiles = (((total_pairs + tile_m - 1) / tile_m) + NUM_EXPERTS)
                .min(total_pairs.max(1)) as u32;
            let mut tm_i32 = tile_m as i32;

            if total_tokens <= 256 {
                let mut tki = pws.d_moe_topk_idx;
                let mut sts = pws.d_moe_sorted_tok_slot;
                let mut te = pws.d_moe_tile_expert;
                let mut ts = pws.d_moe_tile_m_start;
                let mut tc = pws.d_moe_tile_m_count;
                let mut tt = pws.d_moe_total_tiles;
                let mut params = [
                    arg_ptr(&mut tki),
                    arg_ptr(&mut sts),
                    arg_ptr(&mut te),
                    arg_ptr(&mut ts),
                    arg_ptr(&mut tc),
                    arg_ptr(&mut tt),
                    arg_ptr(&mut t_i32),
                    arg_ptr(&mut tm_i32),
                ];
                cuda.launch(k.moe_sort_small, (1, 1, 1), (256, 1, 1), 0, s_aux, &mut params);
            } else {
                {
                    let mut tki = pws.d_moe_topk_idx;
                    let mut cnt = pws.d_moe_counts;
                    let mut params = [arg_ptr(&mut tki), arg_ptr(&mut cnt), arg_ptr(&mut t_i32)];
                    let h_blks = ((total_pairs + 1023) / 1024).min(64) as u32;
                    cuda.launch(
                        k.moe_hist_parallel,
                        (h_blks, 1, 1),
                        (256, 1, 1),
                        0,
                        s_aux,
                        &mut params,
                    );
                }
                {
                    let mut cnt = pws.d_moe_counts;
                    let mut cur = pws.d_moe_cursor;
                    let mut te = pws.d_moe_tile_expert;
                    let mut ts = pws.d_moe_tile_m_start;
                    let mut tc = pws.d_moe_tile_m_count;
                    let mut tt = pws.d_moe_total_tiles;
                    let mut params = [
                        arg_ptr(&mut cnt),
                        arg_ptr(&mut cur),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut tm_i32),
                    ];
                    cuda.launch(
                        k.moe_prefix_tiles,
                        (1, 1, 1),
                        (128, 1, 1),
                        0,
                        s_aux,
                        &mut params,
                    );
                }
                {
                    let mut tki = pws.d_moe_topk_idx;
                    let mut cur = pws.d_moe_cursor;
                    let mut sts = pws.d_moe_sorted_tok_slot;
                    let mut params = [
                        arg_ptr(&mut tki),
                        arg_ptr(&mut cur),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut t_i32),
                    ];
                    let s_blks = ((total_pairs + 255) / 256) as u32;
                    cuda.launch(
                        k.moe_scatter_parallel,
                        (s_blks, 1, 1),
                        (256, 1, 1),
                        0,
                        s_aux,
                        &mut params,
                    );
                }
            }

            {
                let mut xm = pws.d_x_moe;
                let mut gup = lw.experts_gate_up_proj;
                let mut sts = pws.d_moe_sorted_tok_slot;
                let mut te = pws.d_moe_tile_expert;
                let mut ts = pws.d_moe_tile_m_start;
                let mut tc = pws.d_moe_tile_m_count;
                let mut tt = pws.d_moe_total_tiles;
                let mut hs = pws.d_moe_mid;
                if total_tokens <= 96 {
                    let mut swap = 0i32;
                    let mut params = [
                        arg_ptr(&mut xm),
                        arg_ptr(&mut gup),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut hs),
                        arg_ptr(&mut swap),
                    ];
                    cuda.launch(
                        k.moe_tc32_gate_up_geglu,
                        (max_tiles, 22, 1),
                        (256, 1, 1),
                        98_304,
                        s_aux,
                        &mut params,
                    );
                } else if total_tokens <= 256 {
                    let mut params = [
                        arg_ptr(&mut xm),
                        arg_ptr(&mut gup),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut hs),
                    ];
                    cuda.launch(
                        k.moe_wgmma_gate_up_geglu_bm64,
                        (max_tiles, 11, 1),
                        (128, 1, 1),
                        74_240,
                        s_aux,
                        &mut params,
                    );
                } else {
                    let mut swap = 1i32;
                    let mut params = [
                        arg_ptr(&mut xm),
                        arg_ptr(&mut gup),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut hs),
                        arg_ptr(&mut swap),
                    ];
                    cuda.launch(
                        k.moe_wgmma_gu_m128n128,
                        (6, max_tiles, 1),
                        (512, 1, 1),
                        197_120,
                        s_aux,
                        &mut params,
                    );
                }
            }

            {
                let mut hs = pws.d_moe_mid;
                let mut dp = lw.experts_down_proj;
                let mut sts = pws.d_moe_sorted_tok_slot;
                let mut te = pws.d_moe_tile_expert;
                let mut ts = pws.d_moe_tile_m_start;
                let mut tc = pws.d_moe_tile_m_count;
                let mut tt = pws.d_moe_total_tiles;
                let mut yts = pws.d_moe_y_tok_slot;
                if total_tokens <= 96 {
                    let mut swap = 0i32;
                    let mut params = [
                        arg_ptr(&mut hs),
                        arg_ptr(&mut dp),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut yts),
                        arg_ptr(&mut swap),
                    ];
                    cuda.launch(
                        k.moe_tc32_down,
                        (max_tiles, 22, 1),
                        (256, 1, 1),
                        81_920,
                        s_aux,
                        &mut params,
                    );
                } else if total_tokens <= 256 {
                    let mut params = [
                        arg_ptr(&mut hs),
                        arg_ptr(&mut dp),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut yts),
                    ];
                    cuda.launch(
                        k.moe_wgmma_down_bm64,
                        (max_tiles, 22, 1),
                        (128, 1, 1),
                        74_240,
                        s_aux,
                        &mut params,
                    );
                } else {
                    let mut swap = 1i32;
                    let mut params = [
                        arg_ptr(&mut hs),
                        arg_ptr(&mut dp),
                        arg_ptr(&mut sts),
                        arg_ptr(&mut te),
                        arg_ptr(&mut ts),
                        arg_ptr(&mut tc),
                        arg_ptr(&mut tt),
                        arg_ptr(&mut yts),
                        arg_ptr(&mut swap),
                    ];
                    cuda.launch(
                        k.moe_wgmma_dn_m128n256,
                        (11, max_tiles, 1),
                        (512, 1, 1),
                        197_120,
                        s_aux,
                        &mut params,
                    );
                }
            }

            cuda.event_record(ev_join, s_aux);
            cuda.stream_wait_event(s_main, ev_join);

            {
                let mut res = pws.d_residual;
                let mut mlpo = pws.d_mlp_out;
                let mut yts = pws.d_moe_y_tok_slot;
                let mut tkw = pws.d_moe_topk_weights;
                let mut w1 = lw.post_feedforward_layernorm_1;
                let mut w2 = lw.post_feedforward_layernorm_2;
                let mut wp = lw.post_feedforward_layernorm;
                let mut sc = dws.layer_scalar_ptr(l);
                let mut w_next = if l + 1 < NUM_LAYERS {
                    self.weights.layers[l + 1].input_layernorm
                } else {
                    self.weights.final_norm
                };
                let mut next_normed = pws.d_x_norm;
                let mut moe_dump: CuDevicePtr = 0;
                let mut last_only = 0i32;
                let mut params = [
                    arg_ptr(&mut res),
                    arg_ptr(&mut mlpo),
                    arg_ptr(&mut yts),
                    arg_ptr(&mut tkw),
                    arg_ptr(&mut w1),
                    arg_ptr(&mut w2),
                    arg_ptr(&mut wp),
                    arg_ptr(&mut sc),
                    arg_ptr(&mut w_next),
                    arg_ptr(&mut next_normed),
                    arg_ptr(&mut moe_dump),
                    arg_ptr(&mut m_i32),
                    arg_ptr(&mut last_only),
                    arg_ptr(&mut eps),
                ];
                cuda.launch(
                    k.prefill_boundary_b_fused,
                    (total_tokens as u32, 1, 1),
                    (352, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
        }

        for (b, prompt_ids) in prompts.iter().enumerate() {
            let last_tok_idx = seq_starts[b] + prompt_ids.len() - 1;
            let src = pws.d_x_norm + (last_tok_idx * HIDDEN_SIZE * 2) as u64;
            let dst = bws.d_x_norm + (b * HIDDEN_SIZE * 2) as u64;
            cuda.memcpy_dtod_async(dst, src, HIDDEN_SIZE * 2, s_main);
        }

        let ws_full = self.runtime.cublas_workspace_bytes;
        let mut bb = batch_size as i32;
        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        cuda.memset_d32_async(bws.d_lm_retire_cnt, 0, 1, s_main);
        if is_greedy {
            self.runtime.gemm_bf16_rowmajor_lt(
                s_main,
                bb,
                VOCAB_SIZE as i32,
                HIDDEN_SIZE as i32,
                bws.d_x_norm,
                self.weights.embed_tokens,
                bws.d_logits,
                CUDA_R_16BF,
                0,
                ws_full,
            );
            let bps = (128usize / batch_size).max(1) as u32;
            let mut lg = bws.d_logits;
            let mut is_f32 = 0i32;
            let mut vocab = VOCAB_SIZE as i32;
            let mut sc = FINAL_LOGIT_SOFTCAP;
            let mut bv = bws.d_lm_blk_val;
            let mut bi = bws.d_lm_blk_idx;
            let mut rt = bws.d_lm_retire_cnt;
            let mut n0: CuDevicePtr = 0;
            let mut tid = bws.d_token_ids;
            let mut out_stride = bws.max_output_tokens as i32;
            let mut ign = 0i32;
            let mut params = [
                arg_ptr(&mut lg),
                arg_ptr(&mut is_f32),
                arg_ptr(&mut bb),
                arg_ptr(&mut vocab),
                arg_ptr(&mut sc),
                arg_ptr(&mut bv),
                arg_ptr(&mut bi),
                arg_ptr(&mut rt),
                arg_ptr(&mut n0),
                arg_ptr(&mut tid),
                arg_ptr(&mut n0),
                arg_ptr(&mut out_stride),
                arg_ptr(&mut n0),
                arg_ptr(&mut n0),
                arg_ptr(&mut n0),
                arg_ptr(&mut n0),
                arg_ptr(&mut ign),
            ];
            cuda.launch_pdl(
                k.batch_softcap_argmax_self_feed,
                (bps, batch_size as u32, 1),
                (256, 1, 1),
                0,
                s_main,
                &mut params,
            );
        } else {
            self.runtime.gemm_bf16_rowmajor_lt(
                s_main,
                bb,
                VOCAB_SIZE as i32,
                HIDDEN_SIZE as i32,
                bws.d_x_norm,
                self.weights.embed_tokens,
                bws.d_logits,
                CUDA_R_32F,
                0,
                ws_full,
            );
            {
                let total_l = batch_size * VOCAB_SIZE;
                let mut in_l = bws.d_logits;
                let mut out_l = bws.d_logits;
                let mut n = total_l as i32;
                let mut cap = FINAL_LOGIT_SOFTCAP;
                let mut params = [
                    arg_ptr(&mut in_l),
                    arg_ptr(&mut out_l),
                    arg_ptr(&mut n),
                    arg_ptr(&mut cap),
                ];
                cuda.launch(
                    k.prefill_logit_softcap_f32,
                    (((total_l + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
            for b in 0..batch_size {
                let mut logits = bws.d_logits + (b * VOCAB_SIZE * 4) as u64;
                let mut vocab = VOCAB_SIZE as i32;
                let mut temp = sampling.temperature;
                let mut topk = sampling.top_k as i32;
                let mut topp = sampling.top_p;
                let mut seed = sampling
                    .seed
                    .wrapping_add(((b as u64) + 1).wrapping_mul(PREFILL_SEED_XOR))
                    ^ PREFILL_SEED_XOR;
                let mut cval = dws.d_sample_scratch;
                let mut cidx = dws.d_sample_scratch + 65_536;
                let mut rcnt = bws.d_lm_retire_cnt;
                let mut tok_id = bws.d_token_ids + (b * 4) as u64;
                let mut n0: CuDevicePtr = 0;
                let mut ign = 0i32;
                let mut params = [
                    arg_ptr(&mut logits),
                    arg_ptr(&mut vocab),
                    arg_ptr(&mut temp),
                    arg_ptr(&mut topk),
                    arg_ptr(&mut topp),
                    arg_ptr(&mut seed),
                    arg_ptr(&mut cval),
                    arg_ptr(&mut cidx),
                    arg_ptr(&mut rcnt),
                    arg_ptr(&mut tok_id),
                    arg_ptr(&mut n0),
                    arg_ptr(&mut n0),
                    arg_ptr(&mut n0),
                    arg_ptr(&mut n0),
                    arg_ptr(&mut n0),
                    arg_ptr(&mut ign),
                ];
                cuda.launch_pdl(
                    k.sample_topk_topp_self_feed,
                    (64, 1, 1),
                    (256, 1, 1),
                    0,
                    s_main,
                    &mut params,
                );
            }
        }

        let h_buf = self.h_batch_stop_flags.as_ref().unwrap();
        cuda.memcpy_dtoh_async(h_buf.as_void_ptr(), bws.d_token_ids, batch_size * 4, s_main);
        cuda.stream_sync(s_main);
        h_buf.as_slice()[..batch_size]
            .iter()
            .map(|&t| t as u32)
            .collect()
    }

    fn generate_batch(
        &mut self,
        prompts: &[Vec<u32>],
        max_tokens: usize,
        sampling: &SamplingConfig,
        ignore_eos: bool,
        no_graph: bool,
    ) -> BatchGenerateOutcome {
        let batch_size = prompts.len();
        assert!(
            batch_size >= 2 && batch_size <= 32,
            "generate_batch supports batch_size in 2..=32, got {batch_size}"
        );
        let total_prompt_tokens: usize = prompts.iter().map(|p| p.len()).sum();
        if max_tokens == 0 {
            return BatchGenerateOutcome {
                generated_token_ids: vec![Vec::new(); batch_size],
                prefill_time_s: 0.0,
                decode_time_s: 0.0,
                e2e_time_s: 0.0,
                total_prompt_tokens,
                total_generated_tokens: 0,
            };
        }

        let max_prompt_len = prompts.iter().map(|p| p.len()).max().unwrap_or(1);
        let min_prompt_len = prompts.iter().map(|p| p.len()).min().unwrap_or(1);
        let needed_seq = (max_prompt_len + max_tokens + 64).max(512);
        self.ensure_batch_resources(batch_size, needed_seq, max_tokens.max(512));

        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        if !no_graph && is_greedy && max_tokens > 1 {
            self.ensure_batch_decode_graph(batch_size, sampling, ignore_eos);
        } else {
            self.tune_batch_lt_plans(batch_size, is_greedy);
        }

        let t_start = Instant::now();
        let first_tokens = self.prefill_batch_packed(prompts, sampling);
        let prefill_time_s = t_start.elapsed().as_secs_f64();

        let mut generated: Vec<Vec<u32>> = first_tokens
            .iter()
            .map(|&t| {
                let mut v = Vec::with_capacity(max_tokens);
                v.push(t);
                v
            })
            .collect();
        let mut cur_toks: Vec<i32> = first_tokens.iter().map(|&t| t as i32).collect();
        let mut done_flags: Vec<i32> = first_tokens
            .iter()
            .map(|&t| i32::from(is_eos_token(t, ignore_eos)))
            .collect();

        if max_tokens == 1 || done_flags.iter().all(|&f| f != 0) {
            let total_generated_tokens: usize = generated.iter().map(|v| v.len()).sum();
            return BatchGenerateOutcome {
                generated_token_ids: generated,
                prefill_time_s,
                decode_time_s: 0.0,
                e2e_time_s: t_start.elapsed().as_secs_f64(),
                total_prompt_tokens,
                total_generated_tokens,
            };
        }

        let t_dec = Instant::now();
        let s_hi = self.decode_graph.stream_main;

        if min_prompt_len < max_prompt_len {
            for b in 0..batch_size {
                let p_len = prompts[b].len();
                let catchup = (max_prompt_len - p_len).min(max_tokens - 1);
                if catchup == 0 {
                    continue;
                }
                let slot_kv = self.batch_kv.as_ref().unwrap().slot_layer_kv_caches(b);
                self.decode_ws.reset_control_state_async(
                    &self.runtime.cuda,
                    s_hi,
                    cur_toks[b],
                    p_len as i32,
                    p_len as i32,
                    0,
                );
                for step in 0..catchup {
                    let tmp_self = DecodeStepRef {
                        weights: &self.weights,
                        kv_layers: &slot_kv,
                        decode_ws: &self.decode_ws,
                        kernels: &self.kernels,
                    };
                    self.decode_graph.run_eager(&self.runtime.cuda, |ctx| {
                        tmp_self.emit(ctx, sampling, true);
                    });
                    self.runtime.cuda.memcpy_dtoh_async(
                        self.h_out_tokens.as_void_ptr(),
                        self.decode_ws.d_out_tokens + (step * 4) as u64,
                        4,
                        s_hi,
                    );
                    self.runtime.cuda.stream_sync(s_hi);
                    let tok = self.h_out_tokens.as_slice()[0] as u32;
                    cur_toks[b] = tok as i32;
                    if done_flags[b] == 0 {
                        generated[b].push(tok);
                        if is_eos_token(tok, ignore_eos) {
                            done_flags[b] = 1;
                        }
                    }
                }
            }
            let bws = self.batch_ws.as_ref().unwrap();
            self.runtime.cuda.memcpy_htod(bws.d_token_ids, &cur_toks);
        }

        let remaining = (0..batch_size)
            .filter(|&b| done_flags[b] == 0)
            .map(|b| max_tokens.saturating_sub(generated[b].len()))
            .max()
            .unwrap_or(0);

        if remaining > 0 {
            let bws = self.batch_ws.as_ref().unwrap();
            bws.reset_control_state_async(
                &self.runtime.cuda,
                s_hi,
                batch_size,
                max_prompt_len as i32,
                max_prompt_len as i32,
            );
            if !ignore_eos {
                self.runtime.cuda.memcpy_htod(bws.d_stop_flags, &done_flags);
            }

            let out_stride = bws.max_output_tokens;
            let mut steps_done = 0usize;
            if !no_graph && is_greedy {
                let exec = self.batch_graph_exec;
                if ignore_eos {
                    for _ in 0..remaining {
                        self.runtime.cuda.check(
                            unsafe { (self.runtime.cuda.graph_launch)(exec, s_hi) },
                            "cuGraphLaunch(batch_decode)",
                        );
                    }
                    steps_done = remaining;
                } else {
                    let h_sf = self.h_batch_stop_flags.as_ref().unwrap();
                    let d_sf = bws.d_stop_flags;
                    for _ in 0..remaining {
                        self.runtime.cuda.check(
                            unsafe { (self.runtime.cuda.graph_launch)(exec, s_hi) },
                            "cuGraphLaunch(batch_decode)",
                        );
                        steps_done += 1;
                        self.runtime.cuda.memcpy_dtoh_async(
                            h_sf.as_void_ptr(),
                            d_sf,
                            batch_size * 4,
                            s_hi,
                        );
                        self.runtime.cuda.stream_sync(s_hi);
                        if h_sf.as_slice()[..batch_size].iter().all(|&f| f != 0) {
                            break;
                        }
                    }
                }
            } else {
                for _ in 0..remaining {
                    self.emit_batch_decode_step(batch_size, sampling, ignore_eos);
                    steps_done += 1;
                    if !ignore_eos {
                        let bws_r = self.batch_ws.as_ref().unwrap();
                        let h_sf = self.h_batch_stop_flags.as_ref().unwrap();
                        self.runtime.cuda.memcpy_dtoh_async(
                            h_sf.as_void_ptr(),
                            bws_r.d_stop_flags,
                            batch_size * 4,
                            s_hi,
                        );
                        self.runtime.cuda.stream_sync(s_hi);
                        if h_sf.as_slice()[..batch_size].iter().all(|&f| f != 0) {
                            break;
                        }
                    }
                }
            }

            let bws = self.batch_ws.as_ref().unwrap();
            let h_out = self.h_batch_out_tokens.as_ref().unwrap();
            self.runtime.cuda.memcpy_dtoh_async(
                h_out.as_void_ptr(),
                bws.d_out_tokens,
                batch_size * out_stride * 4,
                s_hi,
            );
            self.runtime.cuda.stream_sync(s_hi);

            let slice = h_out.as_slice();
            for b in 0..batch_size {
                if done_flags[b] != 0 {
                    continue;
                }
                let row = &slice[b * out_stride..b * out_stride + steps_done];
                for &raw in row {
                    if generated[b].len() >= max_tokens {
                        break;
                    }
                    let tok = raw as u32;
                    generated[b].push(tok);
                    if is_eos_token(tok, ignore_eos) {
                        break;
                    }
                }
            }
        }

        let decode_time_s = t_dec.elapsed().as_secs_f64();
        let e2e_time_s = t_start.elapsed().as_secs_f64();
        let total_generated_tokens: usize = generated.iter().map(|v| v.len()).sum();

        BatchGenerateOutcome {
            generated_token_ids: generated,
            prefill_time_s,
            decode_time_s,
            e2e_time_s,
            total_prompt_tokens,
            total_generated_tokens,
        }
    }
}

struct DecodeStepRef<'a> {
    weights: &'a ModelWeights,
    kv_layers: &'a [LayerKvCache; NUM_LAYERS],
    decode_ws: &'a DecodeWorkspace,
    kernels: &'a EngineKernels,
}

impl<'a> DecodeStepRef<'a> {
    fn emit(&self, ctx: &ForkJoinCtx<'_>, sampling: &SamplingConfig, ignore_eos: bool) {
        let cuda = ctx.cuda;
        let s0 = ctx.stream_main;
        let dws = self.decode_ws;
        let k = self.kernels;

        {
            let mut tok_id = dws.d_token_id;
            let mut w_emb = self.weights.embed_tokens;
            let mut w_ln0 = self.weights.layers[0].input_layernorm;
            let mut res = dws.d_residual;
            let mut xn = dws.d_x_norm;
            let mut params = [
                arg_ptr(&mut tok_id),
                arg_ptr(&mut w_emb),
                arg_ptr(&mut w_ln0),
                arg_ptr(&mut res),
                arg_ptr(&mut xn),
            ];
            cuda.launch_pdl(
                k.tk_embed_rmsnorm_pdl,
                (1, 1, 1),
                (352, 1, 1),
                0,
                s0,
                &mut params,
            );
        }

        for l in 0..NUM_LAYERS {
            let lw = &self.weights.layers[l];
            let kv = &self.kv_layers[l];

            if !lw.is_global {
                {
                    let mut w_qkv = lw.qkv_proj;
                    let mut x = dws.d_x_norm;
                    let mut y = dws.d_q_raw;
                    let mut n_rows = 8192i32;
                    let mut params = [
                        arg_ptr(&mut w_qkv),
                        arg_ptr(&mut x),
                        arg_ptr(&mut y),
                        arg_ptr(&mut n_rows),
                    ];
                    cuda.launch_pdl(
                        k.tk_qkv_sliding_1w4_pdl,
                        (2048, 1, 1),
                        (128, 1, 1),
                        0,
                        s0,
                        &mut params,
                    );
                }
                {
                    let mut q_raw = dws.d_q_raw;
                    let mut k_raw = dws.d_q_raw + (SLIDING_Q_DIM * 2) as u64;
                    let mut v_raw = dws.d_q_raw + ((SLIDING_Q_DIM + SLIDING_KV_DIM) * 2) as u64;
                    let mut q_nw = lw.q_norm;
                    let mut k_nw = lw.k_norm;
                    let mut inv_f = dws.d_inv_freq_sliding;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut out = dws.d_attn_out;
                    let mut d_pos = dws.d_pos;
                    let mut cap = SLIDING_WINDOW as i32;
                    let mut win = SLIDING_WINDOW as i32;
                    let mut params = [
                        arg_ptr(&mut q_raw),
                        arg_ptr(&mut k_raw),
                        arg_ptr(&mut v_raw),
                        arg_ptr(&mut q_nw),
                        arg_ptr(&mut k_nw),
                        arg_ptr(&mut inv_f),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut out),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut cap),
                        arg_ptr(&mut win),
                    ];
                    cuda.launch_pdl_cluster(
                        k.tk_qkvn_attn_d256_cl8_16w_pdl,
                        (8, 8, 1),
                        (512, 1, 1),
                        (1, 8, 1),
                        0,
                        s0,
                        &mut params,
                    );
                }
                {
                    let mut w = lw.o_proj;
                    let mut x = dws.d_attn_out;
                    let mut y = dws.d_o_proj_out;
                    let mut params = [arg_ptr(&mut w), arg_ptr(&mut x), arg_ptr(&mut y)];
                    cuda.launch_pdl(
                        k.tk_oproj_sliding_528_pdl,
                        (528, 1, 1),
                        (256, 1, 1),
                        0,
                        s0,
                        &mut params,
                    );
                }
            } else {
                {
                    let mut w_qk = lw.qk_proj;
                    let mut x = dws.d_x_norm;
                    let mut y = dws.d_q_raw;
                    let mut params = [arg_ptr(&mut w_qk), arg_ptr(&mut x), arg_ptr(&mut y)];
                    cuda.launch_pdl(
                        k.tk_qk_global_1w4_1152_pdl,
                        (1152, 1, 1),
                        (128, 1, 1),
                        0,
                        s0,
                        &mut params,
                    );
                }
                {
                    let mut q_raw = dws.d_q_raw;
                    let mut k_raw = dws.d_q_raw + (GLOBAL_Q_DIM * 2) as u64;
                    let mut q_nw = lw.q_norm;
                    let mut k_nw = lw.k_norm;
                    let mut inv_f = dws.d_inv_freq_global;
                    let mut q_rot = dws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut d_pos = dws.d_pos;
                    let mut max_seq = kv.cache_cap;
                    let mut params = [
                        arg_ptr(&mut q_raw),
                        arg_ptr(&mut k_raw),
                        arg_ptr(&mut q_nw),
                        arg_ptr(&mut k_nw),
                        arg_ptr(&mut inv_f),
                        arg_ptr(&mut q_rot),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut max_seq),
                    ];
                    cuda.launch_pdl(
                        k.tk_qkvn_rope_append_d512_keqv_pdl,
                        (18, 1, 1),
                        (256, 1, 1),
                        0,
                        s0,
                        &mut params,
                    );
                }
                let mut partial_o = dws.d_splitkv_workspace;
                let mut partial_ml = partial_o
                    + (NUM_Q_HEADS * GLOBAL_DECODE_MAX_SPLITS as usize * GLOBAL_HEAD_DIM * 4)
                        as u64;
                let mut max_spl = GLOBAL_DECODE_MAX_SPLITS;
                {
                    let mut q = dws.d_q_rot;
                    let mut kc = kv.k_cache;
                    let mut vc = kv.v_cache;
                    let mut d_pos = dws.d_pos;
                    let mut max_seq = kv.cache_cap;
                    let mut params = [
                        arg_ptr(&mut q),
                        arg_ptr(&mut kc),
                        arg_ptr(&mut vc),
                        arg_ptr(&mut partial_o),
                        arg_ptr(&mut partial_ml),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut max_seq),
                        arg_ptr(&mut max_spl),
                    ];
                    cuda.launch_pdl(
                        k.tk_decode_attn_d512_tc_s1_pdl,
                        (2, max_spl as u32, 1),
                        (128, 1, 1),
                        100_352,
                        s0,
                        &mut params,
                    );
                }
                {
                    let mut out = dws.d_attn_out;
                    let mut d_pos = dws.d_pos;
                    let mut params = [
                        arg_ptr(&mut partial_o),
                        arg_ptr(&mut partial_ml),
                        arg_ptr(&mut out),
                        arg_ptr(&mut d_pos),
                        arg_ptr(&mut max_spl),
                    ];
                    cuda.launch_pdl(
                        k.tk_decode_attn_d512_s2_pdl,
                        (16, 2, 1),
                        (128, 1, 1),
                        0,
                        s0,
                        &mut params,
                    );
                }
                {
                    let mut w = lw.o_proj;
                    let mut x = dws.d_attn_out;
                    let mut y = dws.d_o_proj_out;
                    let mut params = [arg_ptr(&mut w), arg_ptr(&mut x), arg_ptr(&mut y)];
                    cuda.launch_pdl(
                        k.tk_oproj_global_pdl,
                        (2816, 1, 1),
                        (512, 1, 1),
                        0,
                        s0,
                        &mut params,
                    );
                }
            }

            {
                let mut res = dws.d_residual;
                let mut ao = dws.d_o_proj_out;
                let mut wpa = lw.post_attention_layernorm;
                let mut wpf1 = lw.pre_feedforward_layernorm;
                let mut wpf2 = lw.pre_feedforward_layernorm_2;
                let mut wrs = lw.router_scale;
                let mut o_mlp = dws.d_x_mlp;
                let mut o_moe = dws.d_x_moe;
                let mut o_rtr = dws.d_x_router;
                let mut params = [
                    arg_ptr(&mut res),
                    arg_ptr(&mut ao),
                    arg_ptr(&mut wpa),
                    arg_ptr(&mut wpf1),
                    arg_ptr(&mut wpf2),
                    arg_ptr(&mut wrs),
                    arg_ptr(&mut o_mlp),
                    arg_ptr(&mut o_moe),
                    arg_ptr(&mut o_rtr),
                ];
                cuda.launch_pdl(
                    k.tk_boundary_a_pdl,
                    (1, 1, 1),
                    (352, 1, 1),
                    0,
                    s0,
                    &mut params,
                );
            }

            ctx.fork_join(|s_main, s_aux| {
                {
                    let mut xr = dws.d_x_router;
                    let mut rp = lw.router_proj;
                    let mut pes = lw.router_per_expert_scale;
                    let mut rl = dws.d_router_logits;
                    let mut dc = dws.d_router_done;
                    let mut tki = dws.d_moe_topk_idx;
                    let mut tkw = dws.d_moe_topk_weights;
                    let mut params = [
                        arg_ptr(&mut xr),
                        arg_ptr(&mut rp),
                        arg_ptr(&mut pes),
                        arg_ptr(&mut rl),
                        arg_ptr(&mut dc),
                        arg_ptr(&mut tki),
                        arg_ptr(&mut tkw),
                    ];
                    cuda.launch_pdl(
                        k.tk_moe_router_32blk_pdl,
                        (32, 1, 1),
                        (352, 1, 1),
                        0,
                        s_main,
                        &mut params,
                    );
                }
                {
                    let mut xm = dws.d_x_moe;
                    let mut gup = lw.experts_gate_up_proj;
                    let mut tki = dws.d_moe_topk_idx;
                    let mut ha = dws.d_moe_mid;
                    let mut params = [
                        arg_ptr(&mut xm),
                        arg_ptr(&mut gup),
                        arg_ptr(&mut tki),
                        arg_ptr(&mut ha),
                    ];
                    cuda.launch_pdl(
                        k.tk_moe_gate_up_gelu_pdl,
                        (88, 8, 1),
                        (256, 1, 1),
                        0,
                        s_main,
                        &mut params,
                    );
                }
                {
                    let mut ha = dws.d_moe_mid;
                    let mut dp = lw.experts_down_proj;
                    let mut tki = dws.d_moe_topk_idx;
                    let mut tkw = dws.d_moe_topk_weights;
                    let mut yo = dws.d_moe_out;
                    let mut params = [
                        arg_ptr(&mut ha),
                        arg_ptr(&mut dp),
                        arg_ptr(&mut tki),
                        arg_ptr(&mut tkw),
                        arg_ptr(&mut yo),
                    ];
                    cuda.launch_pdl(
                        k.tk_moe_down_ring_pdl,
                        (352, 1, 1),
                        (256, 1, 1),
                        0,
                        s_main,
                        &mut params,
                    );
                }
                {
                    let mut w_g = lw.mlp_gate_proj;
                    let mut w_u = lw.mlp_up_proj;
                    let mut x = dws.d_x_mlp;
                    let mut h = dws.d_mlp_mid;
                    let mut params = [
                        arg_ptr(&mut w_g),
                        arg_ptr(&mut w_u),
                        arg_ptr(&mut x),
                        arg_ptr(&mut h),
                    ];
                    cuda.launch_pdl(
                        k.tk_dense_gate_up_geglu_pdl,
                        (1056, 1, 1),
                        (128, 1, 1),
                        0,
                        s_aux,
                        &mut params,
                    );
                }
                {
                    let mut w_dn = lw.mlp_down_proj;
                    let mut x = dws.d_mlp_mid;
                    let mut y = dws.d_mlp_out;
                    let mut params = [arg_ptr(&mut w_dn), arg_ptr(&mut x), arg_ptr(&mut y)];
                    cuda.launch_pdl(
                        k.tk_dense_down_pdl,
                        (1408, 1, 1),
                        (128, 1, 1),
                        0,
                        s_aux,
                        &mut params,
                    );
                }
            });

            {
                let mut res = dws.d_residual;
                let mut mlpo = dws.d_mlp_out;
                let mut moeo = dws.d_moe_out;
                let mut w1 = lw.post_feedforward_layernorm_1;
                let mut w2 = lw.post_feedforward_layernorm_2;
                let mut wp = lw.post_feedforward_layernorm;
                let mut sc = dws.layer_scalar_ptr(l);
                let mut w_next: CuDevicePtr = if l + 1 < NUM_LAYERS {
                    self.weights.layers[l + 1].input_layernorm
                } else {
                    0
                };
                let mut next_normed: CuDevicePtr = if l + 1 < NUM_LAYERS {
                    dws.d_x_norm
                } else {
                    0
                };
                let mut null_reset: CuDevicePtr = 0;
                let mut params = [
                    arg_ptr(&mut res),
                    arg_ptr(&mut mlpo),
                    arg_ptr(&mut moeo),
                    arg_ptr(&mut w1),
                    arg_ptr(&mut w2),
                    arg_ptr(&mut wp),
                    arg_ptr(&mut sc),
                    arg_ptr(&mut w_next),
                    arg_ptr(&mut next_normed),
                    arg_ptr(&mut null_reset),
                ];
                cuda.launch_pdl(
                    k.tk_boundary_b_pdl,
                    (1, 1, 1),
                    (352, 1, 1),
                    0,
                    s0,
                    &mut params,
                );
            }
        }

        let mut ign_eos = if ignore_eos { 1i32 } else { 0i32 };
        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        if is_greedy {
            let mut w_emb = self.weights.embed_tokens;
            let mut h = dws.d_residual;
            let mut fnw = self.weights.final_norm;
            let mut bmv = dws.d_lm_blk_max_val;
            let mut bmi = dws.d_lm_blk_max_idx;
            let mut rcnt = dws.d_lm_retire_cnt;
            let mut tok_id = dws.d_token_id;
            let mut out_toks = dws.d_out_tokens;
            let mut d_pos = dws.d_pos;
            let mut d_kv = dws.d_kv_len;
            let mut d_step = dws.d_step;
            let mut d_stop = dws.d_stop_flag;
            let mut params = [
                arg_ptr(&mut w_emb),
                arg_ptr(&mut h),
                arg_ptr(&mut fnw),
                arg_ptr(&mut bmv),
                arg_ptr(&mut bmi),
                arg_ptr(&mut rcnt),
                arg_ptr(&mut tok_id),
                arg_ptr(&mut out_toks),
                arg_ptr(&mut d_pos),
                arg_ptr(&mut d_kv),
                arg_ptr(&mut d_step),
                arg_ptr(&mut d_stop),
                arg_ptr(&mut ign_eos),
            ];
            cuda.launch_pdl(
                k.tk_lm_head_rmsnorm_1pass_pdl,
                (LM_HEAD_BLOCKS as u32, 1, 1),
                (256, 1, 1),
                0,
                s0,
                &mut params,
            );
        } else {
            {
                let mut w_emb = self.weights.embed_tokens;
                let mut h = dws.d_residual;
                let mut fnw = self.weights.final_norm;
                let mut cap = FINAL_LOGIT_SOFTCAP;
                let mut out_l = dws.d_logits;
                let mut params = [
                    arg_ptr(&mut w_emb),
                    arg_ptr(&mut h),
                    arg_ptr(&mut fnw),
                    arg_ptr(&mut cap),
                    arg_ptr(&mut out_l),
                ];
                cuda.launch_pdl(
                    k.tk_lm_head_rmsnorm_logits_pdl,
                    (LM_HEAD_BLOCKS as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s0,
                    &mut params,
                );
            }
            {
                let mut logits = dws.d_logits;
                let mut vocab = VOCAB_SIZE as i32;
                let mut temp = sampling.temperature;
                let mut topk = sampling.top_k as i32;
                let mut topp = sampling.top_p;
                let mut seed = sampling.seed;
                let mut cval = dws.d_sample_scratch;
                let mut cidx = dws.d_sample_scratch + 65_536;
                let mut rcnt = dws.d_lm_retire_cnt;
                let mut tok_id = dws.d_token_id;
                let mut out_toks = dws.d_out_tokens;
                let mut d_pos = dws.d_pos;
                let mut d_kv = dws.d_kv_len;
                let mut d_step = dws.d_step;
                let mut d_stop = dws.d_stop_flag;
                let mut params = [
                    arg_ptr(&mut logits),
                    arg_ptr(&mut vocab),
                    arg_ptr(&mut temp),
                    arg_ptr(&mut topk),
                    arg_ptr(&mut topp),
                    arg_ptr(&mut seed),
                    arg_ptr(&mut cval),
                    arg_ptr(&mut cidx),
                    arg_ptr(&mut rcnt),
                    arg_ptr(&mut tok_id),
                    arg_ptr(&mut out_toks),
                    arg_ptr(&mut d_pos),
                    arg_ptr(&mut d_kv),
                    arg_ptr(&mut d_step),
                    arg_ptr(&mut d_stop),
                    arg_ptr(&mut ign_eos),
                ];
                cuda.launch_pdl(
                    k.sample_topk_topp_self_feed,
                    (64, 1, 1),
                    (256, 1, 1),
                    0,
                    s0,
                    &mut params,
                );
            }
        }
    }
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn build_prompt_ids(
    tokenizer: &Gemma4Tokenizer,
    user_prompt: &str,
    system_prompt: Option<&str>,
    enable_thinking: bool,
) -> Vec<u32> {
    let mut messages = Vec::new();
    if let Some(sys) = system_prompt {
        messages.push(ChatMessage::new("system", sys));
    }
    messages.push(ChatMessage::new("user", user_prompt));
    let rendered = Gemma4Tokenizer::render_chat(&messages, enable_thinking);
    tokenizer.encode(&rendered)
}

const BENCH_TOPICS_45: [&str; 32] = [
    "tensor core matrix multiplication",
    "modern GPU warp scheduling",
    "mixture of experts routing",
    "CUDA graph replay overhead",
    "flash attention online softmax",
    "floating point numerical stability",
    "continuous batch request scheduling",
    "rotary position embedding math",
    "RMSNorm kernel fusion",
    "speculative token decoding methods",
    "sliding window attention masks",
    "expert parallelism load balancing",
    "quantized matrix vector tiling",
    "async memory prefetching",
    "persistent kernel launch loops",
    "shared memory bank conflicts",
    "warp matrix multiply instructions",
    "asynchronous tensor memory copies",
    "grouped matrix dynamic tiling",
    "cluster distributed shared memory",
    "programmatic dependent kernel launch",
    "split KV attention reduction",
    "ring buffer sliding caches",
    "fused activation math kernels",
    "warp shuffle tree reductions",
    "streaming cache eviction policies",
    "register pressure spill avoidance",
    "PCIe DMA transfer pipelines",
    "transformer KV cache layouts",
    "parallel prefix sum algorithms",
    "data parallel replica scaling",
    "host pinned ring buffers",
];

fn build_bench_batch_prompts(
    tokenizer: &Gemma4Tokenizer,
    batch_size: usize,
    offset: usize,
    system: Option<&str>,
    enable_thinking: bool,
) -> Vec<Vec<u32>> {
    (0..batch_size)
        .map(|i| {
            let topic = BENCH_TOPICS_45[(offset + i) % BENCH_TOPICS_45.len()];
            let text = format!(
                "[Bench-b{:02}-{:02}] Write a detailed technical overview about {} covering architecture, memory hierarchy, scheduling, and optimization strategies.",
                batch_size, i, topic
            );
            build_prompt_ids(tokenizer, &text, system, enable_thinking)
        })
        .collect()
}

fn bench_single_batch_size(
    engine: &mut Engine,
    prompts: &[Vec<u32>],
    max_tokens: usize,
    sampling: &SamplingConfig,
    ignore_eos: bool,
    no_graph: bool,
) -> BenchBatchReport {
    let bs = prompts.len();
    let _ = engine.generate_batch(prompts, 8.min(max_tokens), sampling, true, no_graph);
    let mut wall_trials = Vec::with_capacity(3);
    let mut dec_trials = Vec::with_capacity(3);
    let mut total_prompt = 0usize;
    let mut total_gen = 0usize;
    for _ in 0..3 {
        let res = engine.generate_batch(prompts, max_tokens, sampling, ignore_eos, no_graph);
        total_prompt = res.total_prompt_tokens;
        total_gen = res.total_generated_tokens;
        wall_trials.push(res.e2e_time_s);
        dec_trials.push(res.decode_time_s);
    }
    let median_wall = median_f64(&mut wall_trials);
    let median_dec = median_f64(&mut dec_trials);
    let agg_tps = if median_wall > 0.0 {
        (total_gen as f64) / median_wall
    } else {
        0.0
    };
    let per_req_tps = if bs > 0 { agg_tps / (bs as f64) } else { 0.0 };
    let dec_tokens = total_gen.saturating_sub(bs);
    let dec_tps = if median_dec > 0.0 && dec_tokens > 0 {
        (dec_tokens as f64) / median_dec
    } else {
        agg_tps
    };
    BenchBatchReport {
        batch_size: bs,
        prompt_tokens: total_prompt,
        generated_tokens: total_gen,
        wall_time_s: median_wall,
        e2e_tok_per_s: agg_tps,
        decode_tok_per_s: dec_tps,
        aggregate_tok_per_s: agg_tps,
        per_request_e2e_tok_per_s: per_req_tps,
    }
}

fn run_bench(cfg: &CliConfig, tokenizer: &Gemma4Tokenizer, engine: &mut Engine) {
    let prompt_str = cfg.prompt.as_deref().unwrap_or(BENCH_DEFAULT_PROMPT);
    let prompt_ids = build_prompt_ids(
        tokenizer,
        prompt_str,
        cfg.system.as_deref(),
        cfg.enable_thinking,
    );
    let sampling = cfg.sampling_config();
    let max_tokens = cfg.max_tokens.max(1);

    let t_warm = Instant::now();
    if !cfg.no_graph {
        engine.warmup_prefill_graph(&prompt_ids, &sampling);
    }
    let _ = engine.generate(
        &prompt_ids,
        8.min(max_tokens),
        &sampling,
        true,
        cfg.no_graph,
        false,
        None,
        None,
    );
    let warmup_time_s = t_warm.elapsed().as_secs_f64();

    let mut ttft_trials = Vec::with_capacity(3);
    for _ in 0..3 {
        let res = engine.generate(
            &prompt_ids,
            1,
            &sampling,
            true,
            cfg.no_graph,
            false,
            None,
            None,
        );
        ttft_trials.push(res.ttft_ms);
    }
    let mut ttft_sorted = ttft_trials.clone();
    let median_ttft_ms = median_f64(&mut ttft_sorted);

    if cfg.batch_size > 1 {
        let prompts = build_bench_batch_prompts(
            tokenizer,
            cfg.batch_size,
            0,
            cfg.system.as_deref(),
            cfg.enable_thinking,
        );
        let rep = bench_single_batch_size(
            engine,
            &prompts,
            max_tokens,
            &sampling,
            cfg.ignore_eos,
            cfg.no_graph,
        );
        let report = BenchReport {
            load_time_s: engine.load_time_s,
            warmup_time_s,
            ttft_ms: median_ttft_ms,
            ttft_prompt_tokens: prompt_ids.len(),
            ttft_trials_ms: ttft_trials,
            batch_1: rep.clone(),
            batch_4: if cfg.batch_size == 4 { Some(rep.clone()) } else { None },
            batch_16: if cfg.batch_size == 16 { Some(rep) } else { None },
        };
        eprintln!("{}", report.to_json_line());
        return;
    }

    let mut wall_trials = Vec::with_capacity(3);
    let mut dec_trials = Vec::with_capacity(3);
    let mut gen_count = max_tokens;
    for _ in 0..3 {
        let res = engine.generate(
            &prompt_ids,
            max_tokens,
            &sampling,
            cfg.ignore_eos,
            cfg.no_graph,
            false,
            None,
            None,
        );
        gen_count = res.generated_token_ids.len();
        wall_trials.push(res.e2e_time_s);
        dec_trials.push(res.decode_time_s);
    }
    let median_wall_s = median_f64(&mut wall_trials);
    let median_dec_s = median_f64(&mut dec_trials);
    let decode_steps = gen_count.saturating_sub(1);
    let e2e_tok_per_s = if median_wall_s > 0.0 {
        (gen_count as f64) / median_wall_s
    } else {
        0.0
    };
    let decode_tok_per_s = if median_dec_s > 0.0 && decode_steps > 0 {
        (decode_steps as f64) / median_dec_s
    } else {
        e2e_tok_per_s
    };

    let prompts_4 = build_bench_batch_prompts(
        tokenizer,
        4,
        0,
        cfg.system.as_deref(),
        cfg.enable_thinking,
    );
    let prompts_16 = build_bench_batch_prompts(
        tokenizer,
        16,
        0,
        cfg.system.as_deref(),
        cfg.enable_thinking,
    );
    let max_batch_seq = (45 + max_tokens + 64).max(512);
    engine.ensure_batch_resources(16, max_batch_seq, max_tokens.max(512));
    let batch_4 = bench_single_batch_size(
        engine,
        &prompts_4,
        max_tokens,
        &sampling,
        cfg.ignore_eos,
        cfg.no_graph,
    );
    let batch_16 = bench_single_batch_size(
        engine,
        &prompts_16,
        max_tokens,
        &sampling,
        cfg.ignore_eos,
        cfg.no_graph,
    );

    let report = BenchReport {
        load_time_s: engine.load_time_s,
        warmup_time_s,
        ttft_ms: median_ttft_ms,
        ttft_prompt_tokens: prompt_ids.len(),
        ttft_trials_ms: ttft_trials,
        batch_1: BenchBatchReport {
            batch_size: 1,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_count,
            wall_time_s: median_wall_s,
            e2e_tok_per_s,
            decode_tok_per_s,
            aggregate_tok_per_s: e2e_tok_per_s,
            per_request_e2e_tok_per_s: e2e_tok_per_s,
        },
        batch_4: Some(batch_4),
        batch_16: Some(batch_16),
    };
    eprintln!("{}", report.to_json_line());
}

fn run_bench_dp(cfg: &CliConfig, model_dir: &Path, tokenizer: &Gemma4Tokenizer) {
    let world_size = cfg.gpus.len();
    assert!(world_size > 0);
    let libs = SharedCudaLibs::load_and_init();
    let count = libs.cuda.device_count();
    for &dev in &cfg.gpus {
        assert!(
            dev >= 0 && dev < count,
            "requested GPU {dev} out of range (available: {count})"
        );
    }

    let cubin_res = compile_nvcc_default(CUDA_KERNELS, false);
    let shared_source = SharedModelSource::open(model_dir, world_size, 2 * 1024 * 1024);
    let max_tokens = cfg.max_tokens.max(1);
    let sampling = cfg.sampling_config();
    let per_gpu_batches = [1usize, 4usize, 16usize];
    let batch_prompts: Vec<Vec<Vec<u32>>> = per_gpu_batches
        .iter()
        .map(|&pg| {
            build_bench_batch_prompts(
                tokenizer,
                pg * world_size,
                0,
                cfg.system.as_deref(),
                cfg.enable_thinking,
            )
        })
        .collect();

    let load_start_bar = Barrier::new(world_size);
    let load_end_bar = Barrier::new(world_size);
    let warmup_end_bar = Barrier::new(world_size);
    let batch_start_bars: Vec<Barrier> = (0..per_gpu_batches.len())
        .map(|_| Barrier::new(world_size))
        .collect();
    let batch_end_bars: Vec<Barrier> = (0..per_gpu_batches.len())
        .map(|_| Barrier::new(world_size))
        .collect();

    let mut per_worker = Vec::with_capacity(world_size);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(world_size);
        for (rank, &gpu_id) in cfg.gpus.iter().enumerate() {
            let libs_c = Arc::clone(&libs);
            let shared_c = Arc::clone(&shared_source);
            let cubin_ref = &cubin_res.cubin;
            let bp_ref = &batch_prompts;
            let (ls_bar, le_bar, we_bar) = (&load_start_bar, &load_end_bar, &warmup_end_bar);
            let (bs_bars, be_bars) = (&batch_start_bars, &batch_end_bars);
            handles.push(scope.spawn(move || {
                let runtime = CudaRuntime::new_with_libs(
                    libs_c,
                    gpu_id,
                    world_size,
                    cfg.numa_pin,
                    DEFAULT_CUBLAS_WORKSPACE_BYTES,
                );
                let numa_node = runtime.numa_node;
                let cpus_str = format_cpulist(&runtime.numa_cpus);
                let pinned = runtime.pinned_affinity;
                let load_threads = 16usize.min(runtime.numa_cpus.len().max(1)).max(1);

                ls_bar.wait();
                let load_t0 = Instant::now();
                let weights = ModelWeights::load_from_shared(
                    &shared_c,
                    &runtime.cuda,
                    load_threads,
                    CU_MEMHOSTALLOC_WRITECOMBINED,
                );
                let worker_load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;
                le_bar.wait();
                let load_wall_s = load_t0.elapsed().as_secs_f64();
                drop(shared_c);

                let gpu_bytes = weights.arena_bytes;
                let load_gbps = if worker_load_ms > 0.0 {
                    (gpu_bytes as f64 / 1e9) / (worker_load_ms / 1000.0)
                } else {
                    0.0
                };
                let load_report = DpWorkerLoadReport {
                    rank,
                    gpu: gpu_id,
                    numa_node,
                    cpus: cpus_str.clone(),
                    pinned_affinity: pinned,
                    load_ms: worker_load_ms,
                    gpu_bytes,
                    load_gbps,
                };

                let warm_t0 = Instant::now();
                let max_seq = (45 + max_tokens + 64).max(1024);
                let mut engine = Engine::new_with_weights(
                    runtime,
                    cubin_ref,
                    weights,
                    max_seq,
                    16 * 45,
                    max_tokens.max(512),
                    load_wall_s,
                );
                engine.ensure_batch_resources(16, (45 + max_tokens + 64).max(512), max_tokens.max(512));

                let w1_prompts = &bp_ref[0][rank..rank + 1];
                if !cfg.no_graph {
                    engine.warmup_prefill_graph(&w1_prompts[0], &sampling);
                }
                let _ = engine.generate(
                    &w1_prompts[0],
                    8.min(max_tokens),
                    &sampling,
                    true,
                    cfg.no_graph,
                    false,
                    None,
                    None,
                );
                let w4_prompts = &bp_ref[1][rank * 4..(rank + 1) * 4];
                let _ = engine.generate_batch(
                    w4_prompts,
                    8.min(max_tokens),
                    &sampling,
                    true,
                    cfg.no_graph,
                );
                let w16_prompts = &bp_ref[2][rank * 16..(rank + 1) * 16];
                let _ = engine.generate_batch(
                    w16_prompts,
                    8.min(max_tokens),
                    &sampling,
                    true,
                    cfg.no_graph,
                );
                we_bar.wait();
                let warmup_wall_s = warm_t0.elapsed().as_secs_f64();

                let mut batch_reps = Vec::with_capacity(per_gpu_batches.len());
                for (bi, &pg) in per_gpu_batches.iter().enumerate() {
                    let local_prompts = &bp_ref[bi][rank * pg..(rank + 1) * pg];
                    bs_bars[bi].wait();
                    let agg_t0 = Instant::now();
                    let (prompt_tokens, gen_tokens, dec_s, wall_s) = if pg == 1 {
                        let res = engine.generate(
                            &local_prompts[0],
                            max_tokens,
                            &sampling,
                            true,
                            cfg.no_graph,
                            false,
                            None,
                            None,
                        );
                        (
                            local_prompts[0].len(),
                            res.generated_token_ids.len(),
                            res.decode_time_s,
                            res.e2e_time_s,
                        )
                    } else {
                        let res = engine.generate_batch(
                            local_prompts,
                            max_tokens,
                            &sampling,
                            true,
                            cfg.no_graph,
                        );
                        (
                            res.total_prompt_tokens,
                            res.total_generated_tokens,
                            res.decode_time_s,
                            res.e2e_time_s,
                        )
                    };
                    be_bars[bi].wait();
                    let agg_wall_s = agg_t0.elapsed().as_secs_f64();

                    let dec_toks = gen_tokens.saturating_sub(pg);
                    let dec_tps = if dec_s > 0.0 && dec_toks > 0 {
                        (dec_toks as f64) / dec_s
                    } else if wall_s > 0.0 {
                        (gen_tokens as f64) / wall_s
                    } else {
                        0.0
                    };
                    let e2e_tps = if wall_s > 0.0 {
                        (gen_tokens as f64) / wall_s
                    } else {
                        0.0
                    };
                    let wrep = DpWorkerBatchReport {
                        rank,
                        gpu: gpu_id,
                        numa_node,
                        cpus: cpus_str.clone(),
                        batch_size: pg,
                        prompt_tokens,
                        generated_tokens: gen_tokens,
                        decode_wall_s: dec_s,
                        wall_s,
                        decode_tok_per_s: dec_tps,
                        e2e_tok_per_s: e2e_tps,
                    };
                    batch_reps.push((wrep, agg_wall_s));
                }

                drop(engine);
                (load_report, load_wall_s, warmup_wall_s, batch_reps)
            }));
        }
        drop(shared_source);
        for h in handles {
            per_worker.push(h.join().expect("DP worker thread panicked"));
        }
    });

    let load_wall_s = per_worker.iter().map(|(_, l, _, _)| *l).fold(0.0f64, f64::max);
    let warmup_wall_s = per_worker.iter().map(|(_, _, w, _)| *w).fold(0.0f64, f64::max);
    let total_loaded_bytes: usize = per_worker.iter().map(|(lr, _, _, _)| lr.gpu_bytes).sum();
    let combined_load_gbps = if load_wall_s > 0.0 {
        (total_loaded_bytes as f64 / 1e9) / load_wall_s
    } else {
        0.0
    };
    let worker_loads: Vec<DpWorkerLoadReport> =
        per_worker.iter().map(|(lr, _, _, _)| lr.clone()).collect();
    let mut batch_workers: Vec<Vec<DpWorkerBatchReport>> = (0..per_gpu_batches.len())
        .map(|_| Vec::with_capacity(world_size))
        .collect();
    let mut batch_agg_walls = vec![0.0f64; per_gpu_batches.len()];
    for (_, _, _, breps) in per_worker {
        for (bi, (wrep, agg_w)) in breps.into_iter().enumerate() {
            batch_agg_walls[bi] = batch_agg_walls[bi].max(agg_w);
            batch_workers[bi].push(wrep);
        }
    }
    let batches: Vec<DpBatchBenchReport> = per_gpu_batches
        .iter()
        .enumerate()
        .zip(batch_workers)
        .map(|((bi, &pg), w_reps)| {
            DpBatchBenchReport::from_workers(pg * world_size, batch_agg_walls[bi], w_reps)
        })
        .collect();

    let report = DpBenchReport {
        gpus: cfg.gpus.clone(),
        world_size,
        numa_pin: cfg.numa_pin,
        load_wall_s,
        total_loaded_bytes,
        combined_load_gbps,
        warmup_wall_s,
        worker_loads,
        batches,
    };
    eprintln!("{}", report.to_json_line());
}

fn collect_batch_prompts(
    cfg: &CliConfig,
    tokenizer: &Gemma4Tokenizer,
) -> Vec<Vec<u32>> {
    let mut texts: Vec<String> = Vec::new();
    if let Some(ref pfile) = cfg.prompts_file {
        let content = fs::read_to_string(pfile).unwrap_or_else(|e| {
            eprintln!("failed to read --prompts-file {pfile}: {e}");
            std::process::exit(1);
        });
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                texts.push(trimmed.to_string());
            }
        }
    }
    if !cfg.prompts.is_empty() {
        texts.extend(cfg.prompts.iter().cloned());
    }
    if texts.is_empty() {
        texts.push(
            cfg.prompt
                .clone()
                .unwrap_or_else(|| BENCH_DEFAULT_PROMPT.to_string()),
        );
    }
    let target_b = cfg.batch_size.max(texts.len());
    let mut out = Vec::with_capacity(target_b);
    for i in 0..target_b {
        let text = &texts[i % texts.len()];
        out.push(build_prompt_ids(
            tokenizer,
            text,
            cfg.system.as_deref(),
            cfg.enable_thinking,
        ));
    }
    out
}

fn run_generate_dp(
    cfg: &CliConfig,
    model_dir: &Path,
    tokenizer: &Gemma4Tokenizer,
    prompts: &[Vec<u32>],
) {
    let world_size = cfg.gpus.len();
    let libs = SharedCudaLibs::load_and_init();
    let count = libs.cuda.device_count();
    for &dev in &cfg.gpus {
        assert!(
            dev >= 0 && dev < count,
            "requested GPU {dev} out of range (available: {count})"
        );
    }
    let cubin_res = compile_nvcc_default(CUDA_KERNELS, false);
    let shared_source = SharedModelSource::open(model_dir, world_size, 2 * 1024 * 1024);
    let prompt_lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let buckets = partition_balanced_by_len(&prompt_lens, world_size);
    let sampling = cfg.sampling_config();

    let load_start_bar = Barrier::new(world_size);
    let load_end_bar = Barrier::new(world_size);
    let mut all_outs: Vec<Option<Vec<u32>>> = (0..prompts.len()).map(|_| None).collect();
    let mut load_wall_s = 0.0f64;

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(world_size);
        for (rank, &gpu_id) in cfg.gpus.iter().enumerate() {
            let libs_c = Arc::clone(&libs);
            let shared_c = Arc::clone(&shared_source);
            let cubin_ref = &cubin_res.cubin;
            let bucket = &buckets[rank];
            let (ls_bar, le_bar) = (&load_start_bar, &load_end_bar);
            handles.push(scope.spawn(move || {
                let runtime = CudaRuntime::new_with_libs(
                    libs_c,
                    gpu_id,
                    world_size,
                    cfg.numa_pin,
                    DEFAULT_CUBLAS_WORKSPACE_BYTES,
                );
                let load_threads = 16usize.min(runtime.numa_cpus.len().max(1)).max(1);
                ls_bar.wait();
                let t0 = Instant::now();
                let weights = ModelWeights::load_from_shared(
                    &shared_c,
                    &runtime.cuda,
                    load_threads,
                    CU_MEMHOSTALLOC_WRITECOMBINED,
                );
                le_bar.wait();
                let lw = t0.elapsed().as_secs_f64();
                drop(shared_c);

                let local_prompts: Vec<Vec<u32>> =
                    bucket.iter().map(|&idx| prompts[idx].clone()).collect();
                let max_p = local_prompts.iter().map(|p| p.len()).max().unwrap_or(64);
                let max_seq = (max_p + cfg.max_tokens + 64).max(1024);
                let mut engine = Engine::new_with_weights(
                    runtime,
                    cubin_ref,
                    weights,
                    max_seq,
                    max_p.min(PREFILL_CHUNK_SIZE).max(64),
                    cfg.max_tokens.max(512),
                    lw,
                );
                let mut res_pairs = Vec::with_capacity(bucket.len());
                if local_prompts.len() == 1 {
                    let out = engine.generate(
                        &local_prompts[0],
                        cfg.max_tokens,
                        &sampling,
                        cfg.ignore_eos,
                        cfg.no_graph,
                        false,
                        None,
                        None,
                    );
                    res_pairs.push((bucket[0], out.generated_token_ids));
                } else if local_prompts.len() >= 2 {
                    let out = engine.generate_batch(
                        &local_prompts,
                        cfg.max_tokens,
                        &sampling,
                        cfg.ignore_eos,
                        cfg.no_graph,
                    );
                    for (slot, toks) in out.generated_token_ids.into_iter().enumerate() {
                        res_pairs.push((bucket[slot], toks));
                    }
                }
                drop(engine);
                (lw, res_pairs)
            }));
        }
        drop(shared_source);
        for h in handles {
            let (lw, pairs) = h.join().expect("DP worker thread panicked");
            load_wall_s = load_wall_s.max(lw);
            for (idx, toks) in pairs {
                all_outs[idx] = Some(toks);
            }
        }
    });

    let mut texts_json = Vec::with_capacity(prompts.len());
    for (idx, opt) in all_outs.into_iter().enumerate() {
        let toks = opt.expect("missing DP output");
        let text = tokenizer.decode(&toks, true);
        println!("[{idx}] {text}");
        texts_json.push(format!(
            "{{\"index\":{},\"generated_token_ids\":{},\"generated_text\":{}}}",
            idx,
            format_u32_slice_json(&toks),
            escape_json_string(&text)
        ));
    }
    eprintln!(
        "BATCH_JSON:{{\"batch_size\":{},\"world_size\":{},\"load_time_s\":{},\"outputs\":[{}]}}",
        prompts.len(),
        world_size,
        format_f64_json(load_wall_s),
        texts_json.join(",")
    );
}

fn main() {
    let cfg = match CliConfig::parse_env() {
        Ok(c) => c,
        Err(CliError::Help(msg)) => {
            println!("{msg}");
            return;
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    if !cfg.bench && !cfg.bench_dp && cfg.prompt.is_none() && cfg.prompts_file.is_none() {
        eprintln!(
            "error: --prompt <text>, --prompts-file <path>, --bench, or --bench-dp is required\n{}",
            usage_string()
        );
        std::process::exit(2);
    }

    let model_dir = PathBuf::from(&cfg.model);
    let tokenizer_path = model_dir.join("tokenizer.json");
    let tokenizer = Gemma4Tokenizer::from_file(&tokenizer_path).unwrap_or_else(|e| {
        eprintln!("failed to load tokenizer {}: {e}", tokenizer_path.display());
        std::process::exit(1);
    });

    if cfg.bench_dp {
        run_bench_dp(&cfg, &model_dir, &tokenizer);
        return;
    }

    let effective_batch = if cfg.prompts_file.is_some() || cfg.prompts.len() > 1 {
        let p = collect_batch_prompts(&cfg, &tokenizer);
        if cfg.gpus.len() > 1 && p.len() >= 2 && !cfg.bench {
            run_generate_dp(&cfg, &model_dir, &tokenizer, &p);
            return;
        }
        p.len()
    } else {
        cfg.batch_size
    };

    if cfg.gpus.len() > 1 && effective_batch >= 2 && !cfg.bench {
        let prompts = collect_batch_prompts(&cfg, &tokenizer);
        run_generate_dp(&cfg, &model_dir, &tokenizer, &prompts);
        return;
    }

    if effective_batch > 32 {
        eprintln!(
            "error: single-GPU batch_size={} exceeds max 32 (use --gpus 0,1 for larger batches)",
            effective_batch
        );
        std::process::exit(2);
    }

    if effective_batch >= 2 && !cfg.bench {
        let prompts = collect_batch_prompts(&cfg, &tokenizer);
        let max_p = prompts.iter().map(|p| p.len()).max().unwrap_or(64);
        let total_p: usize = prompts.iter().map(|p| p.len()).sum();
        let max_seq = (max_p + cfg.max_tokens + 64).max(1024);
        let max_prefill = total_p.min(PREFILL_CHUNK_SIZE).max(64);
        let max_out = cfg.max_tokens.max(512);
        let mut engine = Engine::new(
            &model_dir,
            cfg.gpu,
            cfg.numa_pin,
            max_seq,
            max_prefill,
            max_out,
        );
        let sampling = cfg.sampling_config();
        let outcome = engine.generate_batch(
            &prompts,
            cfg.max_tokens,
            &sampling,
            cfg.ignore_eos,
            cfg.no_graph,
        );
        let mut outs_json = Vec::with_capacity(prompts.len());
        for (idx, toks) in outcome.generated_token_ids.iter().enumerate() {
            let text = tokenizer.decode(toks, true);
            println!("[{idx}] {text}");
            outs_json.push(format!(
                "{{\"index\":{},\"generated_token_ids\":{},\"generated_text\":{}}}",
                idx,
                format_u32_slice_json(toks),
                escape_json_string(&text)
            ));
        }
        let agg_tps = if outcome.e2e_time_s > 0.0 {
            (outcome.total_generated_tokens as f64) / outcome.e2e_time_s
        } else {
            0.0
        };
        let dec_toks = outcome.total_generated_tokens.saturating_sub(prompts.len());
        let dec_tps = if outcome.decode_time_s > 0.0 && dec_toks > 0 {
            (dec_toks as f64) / outcome.decode_time_s
        } else {
            agg_tps
        };
        eprintln!(
            "BATCH_JSON:{{\"batch_size\":{},\"load_time_s\":{},\"prefill_time_s\":{},\"decode_time_s\":{},\"e2e_time_s\":{},\"decode_tok_per_s\":{},\"aggregate_tok_per_s\":{},\"outputs\":[{}]}}",
            prompts.len(),
            format_f64_json(engine.load_time_s),
            format_f64_json(outcome.prefill_time_s),
            format_f64_json(outcome.decode_time_s),
            format_f64_json(outcome.e2e_time_s),
            format_f64_json(dec_tps),
            format_f64_json(agg_tps),
            outs_json.join(",")
        );
        return;
    }

    let prompt_str = cfg.prompt.as_deref().unwrap_or(BENCH_DEFAULT_PROMPT);
    let prompt_ids = build_prompt_ids(
        &tokenizer,
        prompt_str,
        cfg.system.as_deref(),
        cfg.enable_thinking,
    );

    let max_seq = (prompt_ids.len() + cfg.max_tokens + 64).max(4096);
    let max_prefill = prompt_ids.len().min(PREFILL_CHUNK_SIZE).max(64);
    let max_out = cfg.max_tokens.max(512);

    let mut engine = Engine::new(
        &model_dir,
        cfg.gpu,
        cfg.numa_pin,
        max_seq,
        max_prefill,
        max_out,
    );

    if cfg.bench {
        run_bench(&cfg, &tokenizer, &mut engine);
        return;
    }

    let sampling = cfg.sampling_config();
    let dump_path = cfg.dump_dir.as_ref().map(PathBuf::from);

    let outcome = if cfg.stream {
        let mut sdec = StreamDecoder::new(true);
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        let mut cb = |tok: u32| {
            let piece = tokenizer.decode_stream_step(&mut sdec, tok);
            if !piece.is_empty() {
                let _ = lock.write_all(piece.as_bytes());
                let _ = lock.flush();
            }
        };
        let res = engine.generate(
            &prompt_ids,
            cfg.max_tokens,
            &sampling,
            cfg.ignore_eos,
            cfg.no_graph,
            true,
            dump_path.as_deref(),
            Some(&mut cb),
        );
        let tail = tokenizer.decode_stream_flush(&mut sdec);
        if !tail.is_empty() {
            let _ = lock.write_all(tail.as_bytes());
        }
        let _ = lock.write_all(b"\n");
        let _ = lock.flush();
        res
    } else {
        engine.generate(
            &prompt_ids,
            cfg.max_tokens,
            &sampling,
            cfg.ignore_eos,
            cfg.no_graph,
            false,
            dump_path.as_deref(),
            None,
        )
    };

    let generated_text = tokenizer.decode(&outcome.generated_token_ids, true);
    if !cfg.stream {
        println!("{generated_text}");
    }

    let gen_count = outcome.generated_token_ids.len();
    let decode_steps = gen_count.saturating_sub(1);
    let decode_tok_per_s = if outcome.decode_time_s > 0.0 && decode_steps > 0 {
        (decode_steps as f64) / outcome.decode_time_s
    } else {
        0.0
    };
    let e2e_tok_per_s = if outcome.e2e_time_s > 0.0 && gen_count > 0 {
        (gen_count as f64) / outcome.e2e_time_s
    } else {
        0.0
    };

    let report = GenerationReport {
        prompt_token_ids: prompt_ids,
        generated_token_ids: outcome.generated_token_ids,
        generated_text,
        load_time_s: engine.load_time_s,
        ttft_ms: outcome.ttft_ms,
        decode_time_s: outcome.decode_time_s,
        e2e_time_s: outcome.e2e_time_s,
        decode_tok_per_s,
        e2e_tok_per_s,
        finish_reason: outcome.finish_reason,
        stop_token_id: outcome.stop_token_id,
    };
    eprintln!("{}", report.to_json_line());
}
