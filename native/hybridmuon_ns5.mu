// SPDX-License-Identifier: LGPL-3.0-or-later
// Generalized small-matrix HybridMuon kernels for MTT S5000 (mp_31).
//
// r3_hybridmuon_step : per-Muon-matrix, wide orientation (min(M,N) <= 96,
//                      max(M,N) <= 128).  Optionally folds the Nesterov
//                      momentum update, Magma-lite damping and weight decay
//                      into the same block, then runs five FP32 Gram /
//                      Newton-Schulz steps and applies the parameter update.
// r3_hybridmuon_adam : per Adam parameter, bias-corrected moments and update.
//
// The struct layouts below MUST stay identical to musa_driver_bridge.cpp.

#define R3_MAX_MATRICES 16
#define R3_MAX_ADAM 16
#define R3_STRIDE_A 132
#define R3_STRIDE_B 100
#define R3_TR 6
#define R3_TC 8
#define R3_NS_EPS 1.0e-7f
#define R3_MAGMA_EMA 0.9f
#define R3_MAGMA_MIN 0.1f
#define R3_MAGMA_EPS 1.0e-12f
#define R3_MAGMA_SMIN 0.3775406687981454f
#define R3_MAGMA_SMAX 0.6224593312018546f

struct R3MuonBatch {
    long long grad[R3_MAX_MATRICES];
    long long momentum[R3_MAX_MATRICES];
    long long param[R3_MAX_MATRICES];
    long long magma[R3_MAX_MATRICES];
    float lr_scale[R3_MAX_MATRICES];
    float decay[R3_MAX_MATRICES];
    float damping[R3_MAX_MATRICES];
    int rows[R3_MAX_MATRICES];
    int cols[R3_MAX_MATRICES];
    int count;
    int use_momentum;
    int use_magma;
};

struct R3AdamBatch {
    long long grad[R3_MAX_ADAM];
    long long exp_avg[R3_MAX_ADAM];
    long long exp_avg_sq[R3_MAX_ADAM];
    long long param[R3_MAX_ADAM];
    float step_size[R3_MAX_ADAM];
    float bias_corr2[R3_MAX_ADAM];
    float decay[R3_MAX_ADAM];
    int numel[R3_MAX_ADAM];
    int count;
};

extern "C" __global__ void r3_hybridmuon_step(R3MuonBatch batch, float momentum) {
    const int m = BID_X;
    if (m >= batch.count) {
        return;
    }
    const int tid = TID_X;
    const int tx = tid & 15;
    const int ty = tid >> 4;

    const int orows = batch.rows[m];
    const int ocols = batch.cols[m];
    const int transposed = orows > ocols ? 1 : 0;
    const int wrows = transposed ? ocols : orows;
    const int wcols = transposed ? orows : ocols;
    const int elements = orows * ocols;

    const float* grad_ptr = (const float*)batch.grad[m];
    float* momentum_ptr = (float*)batch.momentum[m];
    float* param_ptr = (float*)batch.param[m];
    float* score_ptr = (float*)batch.magma[m];

    __shared__ float s_a[96 * R3_STRIDE_A];
    __shared__ float s_b[96 * R3_STRIDE_B];
    __shared__ float partial[4][256];
    __shared__ float s_norm;
    __shared__ float s_damp;

    float sum_x = 0.0f;
    float sum_mg = 0.0f;
    float sum_m = 0.0f;
    float sum_g = 0.0f;
    for (int idx = tid; idx < elements; idx += 256) {
        const int row = idx / ocols;
        const int col = idx - row * ocols;
        const int wr = transposed ? col : row;
        const int wc = transposed ? row : col;
        const float grad = grad_ptr[idx];
        float value = grad;
        if (batch.use_momentum) {
            const float old = momentum_ptr[idx];
            const float updated = momentum * old + (1.0f - momentum) * grad;
            momentum_ptr[idx] = updated;
            value = grad + momentum * (updated - grad);
        }
        s_a[wr * R3_STRIDE_A + wc] = value;
        sum_x = __builtin_fmaf(value, value, sum_x);
        if (batch.use_magma) {
            sum_mg = __builtin_fmaf(momentum_ptr[idx], grad, sum_mg);
            sum_m = __builtin_fmaf(momentum_ptr[idx], momentum_ptr[idx], sum_m);
            sum_g = __builtin_fmaf(grad, grad, sum_g);
        }
    }
    partial[0][tid] = sum_x;
    partial[1][tid] = sum_mg;
    partial[2][tid] = sum_m;
    partial[3][tid] = sum_g;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            partial[0][tid] += partial[0][tid + offset];
            partial[1][tid] += partial[1][tid + offset];
            partial[2][tid] += partial[2][tid + offset];
            partial[3][tid] += partial[3][tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float norm = sqrtf(partial[0][0]);
        if (norm < R3_NS_EPS) {
            norm = R3_NS_EPS;
        }
        s_norm = norm;
        float damp = batch.damping[m];
        if (batch.use_magma) {
            float denom = sqrtf(partial[2][0]) * sqrtf(partial[3][0]);
            if (denom < R3_MAGMA_EPS) {
                denom = R3_MAGMA_EPS;
            }
            float cosine = partial[1][0] / denom;
            if (cosine > 1.0f) cosine = 1.0f;
            if (cosine < -1.0f) cosine = -1.0f;
            const float sigmoid = sigmoidf(cosine * 0.5f);
            float raw = (sigmoid - R3_MAGMA_SMIN) / (R3_MAGMA_SMAX - R3_MAGMA_SMIN);
            if (raw < 0.0f) raw = 0.0f;
            if (raw > 1.0f) raw = 1.0f;
            const float score = R3_MAGMA_EMA * score_ptr[0] + (1.0f - R3_MAGMA_EMA) * raw;
            score_ptr[0] = score;
            damp = R3_MAGMA_MIN + (1.0f - R3_MAGMA_MIN) * score;
        }
        s_damp = damp;
    }
    __syncthreads();

    const float inverse_norm = 1.0f / s_norm;
    for (int idx = tid; idx < wrows * wcols; idx += 256) {
        const int wr = idx / wcols;
        const int wc = idx - wr * wcols;
        s_a[wr * R3_STRIDE_A + wc] *= inverse_norm;
    }
    __syncthreads();

    float x_reg[R3_TR][R3_TC];
    float q_reg[R3_TR][R3_TC];
    float acc[R3_TR][R3_TC];

    for (int step = 0; step < 5; ++step) {
        #pragma unroll
        for (int i = 0; i < R3_TR; ++i) {
            const int row = ty * R3_TR + i;
            #pragma unroll
            for (int j = 0; j < R3_TC; ++j) {
                const int col = tx * R3_TC + j;
                x_reg[i][j] = (row < wrows && col < wcols)
                    ? s_a[row * R3_STRIDE_A + col] : 0.0f;
                acc[i][j] = 0.0f;
            }
        }

        // G = X X^T, output (wrows, wrows).
        for (int k = 0; k < wcols; ++k) {
            float av[R3_TR];
            float bv[R3_TC];
            #pragma unroll
            for (int i = 0; i < R3_TR; ++i) {
                const int row = ty * R3_TR + i;
                av[i] = row < wrows ? s_a[row * R3_STRIDE_A + k] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < R3_TC; ++j) {
                const int col = tx * R3_TC + j;
                bv[j] = col < wrows ? s_a[col * R3_STRIDE_A + k] : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < R3_TR; ++i) {
                #pragma unroll
                for (int j = 0; j < R3_TC; ++j) {
                    acc[i][j] = __builtin_fmaf(av[i], bv[j], acc[i][j]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < R3_TR; ++i) {
            const int row = ty * R3_TR + i;
            #pragma unroll
            for (int j = 0; j < R3_TC; ++j) {
                const int col = tx * R3_TC + j;
                if (row < wrows && col < wrows) {
                    s_b[row * R3_STRIDE_B + col] = acc[i][j];
                }
                acc[i][j] = 0.0f;
            }
        }
        __syncthreads();

        // Q = G X, output (wrows, wcols).
        for (int k = 0; k < wrows; ++k) {
            float av[R3_TR];
            float bv[R3_TC];
            #pragma unroll
            for (int i = 0; i < R3_TR; ++i) {
                const int row = ty * R3_TR + i;
                av[i] = row < wrows ? s_b[row * R3_STRIDE_B + k] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < R3_TC; ++j) {
                const int col = tx * R3_TC + j;
                bv[j] = col < wcols ? s_a[k * R3_STRIDE_A + col] : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < R3_TR; ++i) {
                #pragma unroll
                for (int j = 0; j < R3_TC; ++j) {
                    acc[i][j] = __builtin_fmaf(av[i], bv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < R3_TR; ++i) {
            const int row = ty * R3_TR + i;
            #pragma unroll
            for (int j = 0; j < R3_TC; ++j) {
                const int col = tx * R3_TC + j;
                if (row < wrows && col < wcols) {
                    s_a[row * R3_STRIDE_A + col] = acc[i][j];
                    q_reg[i][j] = acc[i][j];
                }
                acc[i][j] = 0.0f;
            }
        }
        __syncthreads();

        // R = G Q, output (wrows, wcols).
        for (int k = 0; k < wrows; ++k) {
            float av[R3_TR];
            float bv[R3_TC];
            #pragma unroll
            for (int i = 0; i < R3_TR; ++i) {
                const int row = ty * R3_TR + i;
                av[i] = row < wrows ? s_b[row * R3_STRIDE_B + k] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < R3_TC; ++j) {
                const int col = tx * R3_TC + j;
                bv[j] = col < wcols ? s_a[k * R3_STRIDE_A + col] : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < R3_TR; ++i) {
                #pragma unroll
                for (int j = 0; j < R3_TC; ++j) {
                    acc[i][j] = __builtin_fmaf(av[i], bv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < R3_TR; ++i) {
            const int row = ty * R3_TR + i;
            #pragma unroll
            for (int j = 0; j < R3_TC; ++j) {
                const int col = tx * R3_TC + j;
                if (row < wrows && col < wcols) {
                    s_a[row * R3_STRIDE_A + col] = __builtin_fmaf(
                        2.0315f, acc[i][j],
                        __builtin_fmaf(-4.7750f, q_reg[i][j], 3.4445f * x_reg[i][j]));
                }
            }
        }
        __syncthreads();
    }

    const float lr_scale = batch.lr_scale[m];
    const float decay = batch.decay[m];
    const float damp = s_damp;
    for (int idx = tid; idx < elements; idx += 256) {
        const int row = idx / ocols;
        const int col = idx - row * ocols;
        const int wr = transposed ? col : row;
        const int wc = transposed ? row : col;
        const float orth = s_a[wr * R3_STRIDE_A + wc];
        param_ptr[idx] = param_ptr[idx] * decay - lr_scale * damp * orth;
    }
}

extern "C" __global__ void r3_hybridmuon_adam(R3AdamBatch batch, float beta1, float beta2, float eps) {
    const int p = BID_X;
    if (p >= batch.count) {
        return;
    }
    const int tid = TID_X;
    const int n = batch.numel[p];
    const float* grad_ptr = (const float*)batch.grad[p];
    float* exp_avg_ptr = (float*)batch.exp_avg[p];
    float* exp_avg_sq_ptr = (float*)batch.exp_avg_sq[p];
    float* param_ptr = (float*)batch.param[p];
    const float step_size = batch.step_size[p];
    const float bias_corr2 = batch.bias_corr2[p];
    const float decay = batch.decay[p];
    for (int idx = tid; idx < n; idx += 256) {
        const float grad = grad_ptr[idx];
        const float m = exp_avg_ptr[idx] + (1.0f - beta1) * (grad - exp_avg_ptr[idx]);
        const float v = exp_avg_sq_ptr[idx] + (1.0f - beta2) * (grad * grad - exp_avg_sq_ptr[idx]);
        exp_avg_ptr[idx] = m;
        exp_avg_sq_ptr[idx] = v;
        const float denom = sqrtf(v / bias_corr2) + eps;
        param_ptr[idx] = param_ptr[idx] * decay - step_size * (m / denom);
    }
}
