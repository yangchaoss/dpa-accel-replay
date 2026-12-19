#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __attribute__((always_inline)) inline
#define __restrict__ __restrict
#define __MUSACC_RTC__ 1

#define TID_X ((int)__musa_read_ptx_sreg_tid_x())
#define TID_Y ((int)__musa_read_ptx_sreg_tid_y())
#define BID_X ((int)__musa_read_ptx_sreg_ctaid_x())
#define BID_Y ((int)__musa_read_ptx_sreg_ctaid_y())
#define BDIM_X ((int)__musa_read_ptx_sreg_ntid_x())
#define BDIM_Y ((int)__musa_read_ptx_sreg_ntid_y())
#define GDIM_X ((int)__musa_read_ptx_sreg_nctaid_x())

static __device__ __forceinline__ void __syncthreads() {
    __musa_barrier0();
}

static __device__ __forceinline__ float sinf(float x) {
    return __musa_sin_f(x);
}

static __device__ __forceinline__ float cosf(float x) {
    return __musa_cos_f(x);
}

static __device__ __forceinline__ float expf(float x) {
    return __musa_exp2_f(x * 1.44269504088896340736f);
}

static __device__ __forceinline__ float sqrtf(float x) {
    return __musa_sqrt_f(x);
}

static __device__ __forceinline__ float rcpf(float x) {
    return __musa_rcp_rn_f(x);
}

static __device__ __forceinline__ float rsqrtf(float x) {
    return __musa_rsqrt_rn_f(x);
}

static __device__ __forceinline__ float tanhf(float x) { return __musa_tanh_f(x); }

static __device__ __forceinline__ float sigmoidf(float x) {
    return __musa_rcp_rn_f(1.0f + expf(-x));
}

struct __attribute__((aligned(16))) float4 {
    float x, y, z, w;
};

struct __attribute__((aligned(16))) uint4 {
    unsigned int x, y, z, w;
};

struct __attribute__((aligned(8))) int2 {
    int x, y;
};

// Global / Shared memory FP32 atomicAdd (hardware supported on MP31)
static __device__ __forceinline__ float atomicAdd_g(float* addr, float val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
static __device__ __forceinline__ float atomicAdd_g(float __attribute__((address_space(1)))* addr, float val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
static __device__ __forceinline__ float atomicAdd_s(float __attribute__((address_space(3)))* addr, float val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
