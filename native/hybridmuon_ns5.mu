extern "C" __global__ void r3_hybridmuon_ns5(
    const float* update0, const float* update1, const float* update2,
    const float* update3, const float* update4, const float* update5,
    const float* update6, const float* update7, const float* update8,
    const float* update9,
    float* parameter0, float* parameter1, float* parameter2,
    float* parameter3, float* parameter4, float* parameter5,
    float* parameter6, float* parameter7, float* parameter8,
    float* parameter9,
    float learning_rate) {
    const int matrix = BID_X;
    const float* update = update0;
    float* parameter = parameter0;
    if (matrix == 1) { update = update1; parameter = parameter1; }
    else if (matrix == 2) { update = update2; parameter = parameter2; }
    else if (matrix == 3) { update = update3; parameter = parameter3; }
    else if (matrix == 4) { update = update4; parameter = parameter4; }
    else if (matrix == 5) { update = update5; parameter = parameter5; }
    else if (matrix == 6) { update = update6; parameter = parameter6; }
    else if (matrix == 7) { update = update7; parameter = parameter7; }
    else if (matrix == 8) { update = update8; parameter = parameter8; }
    else if (matrix == 9) { update = update9; parameter = parameter9; }

    const int rows = matrix < 6 ? 70 : 96;
    const int elements = rows * 96;
    const int vector_elements = elements / 4;
    const int tid = TID_X;
    const int tx = tid & 15;
    const int ty = tid >> 4;

    __shared__ float s_a[96 * 100];
    __shared__ float s_b[96 * 100];
    __shared__ float norm_partials[256];

    float local_sum = 0.0f;
    const float4* update_vec4 = reinterpret_cast<const float4*>(update);
    for (int vector_index = tid; vector_index < vector_elements; vector_index += 256) {
        const float4 value = update_vec4[vector_index];
        const int index = vector_index * 4;
        const int row = index / 96;
        const int col = index - row * 96;
        s_a[row * 100 + col] = value.x;
        s_a[row * 100 + col + 1] = value.y;
        s_a[row * 100 + col + 2] = value.z;
        s_a[row * 100 + col + 3] = value.w;
        local_sum = __builtin_fmaf(value.x, value.x, local_sum);
        local_sum = __builtin_fmaf(value.y, value.y, local_sum);
        local_sum = __builtin_fmaf(value.z, value.z, local_sum);
        local_sum = __builtin_fmaf(value.w, value.w, local_sum);
    }
    norm_partials[tid] = local_sum;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            norm_partials[tid] += norm_partials[tid + offset];
        }
        __syncthreads();
    }
    float norm = sqrtf(norm_partials[0]);
    if (norm < 1.0e-7f) norm = 1.0e-7f;
    for (int index = tid; index < elements; index += 256) {
        const int row = index / 96;
        const int col = index - row * 96;
        s_a[row * 100 + col] /= norm;
    }
    __syncthreads();

    float x_reg[6][6];
    float q_reg[6][6];
    float acc[6][6];
    float a_reg[6];
    float b_reg[6];

    for (int step = 0; step < 5; ++step) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int row = ty * 6 + i;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = tx * 6 + j;
                x_reg[i][j] = row < rows ? s_a[row * 100 + col] : 0.0f;
                acc[i][j] = 0.0f;
            }
        }

        // G = X X^T. Each k step reuses six A and six B values for 36 FMAs.
        #pragma unroll 2
        for (int k = 0; k < 96; ++k) {
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int row = ty * 6 + i;
                a_reg[i] = row < rows ? s_a[row * 100 + k] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = tx * 6 + j;
                b_reg[j] = col < rows ? s_a[col * 100 + k] : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    acc[i][j] = __builtin_fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int row = ty * 6 + i;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = tx * 6 + j;
                if (row < rows && col < rows) {
                    s_b[row * 100 + col] = acc[i][j];
                }
                acc[i][j] = 0.0f;
            }
        }
        __syncthreads();

        // Q = G X; overwrite X only after preserving each thread's 6x6 X tile.
        #pragma unroll 2
        for (int k = 0; k < rows; ++k) {
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int row = ty * 6 + i;
                a_reg[i] = row < rows ? s_b[row * 100 + k] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = tx * 6 + j;
                b_reg[j] = s_a[k * 100 + col];
            }
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    acc[i][j] = __builtin_fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int row = ty * 6 + i;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = tx * 6 + j;
                if (row < rows) s_a[row * 100 + col] = acc[i][j];
                q_reg[i][j] = acc[i][j];
                acc[i][j] = 0.0f;
            }
        }
        __syncthreads();

        // R = G Q. Keep Q in shared memory and in the output tile registers.
        #pragma unroll 2
        for (int k = 0; k < rows; ++k) {
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int row = ty * 6 + i;
                a_reg[i] = row < rows ? s_b[row * 100 + k] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = tx * 6 + j;
                b_reg[j] = s_a[k * 100 + col];
            }
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    acc[i][j] = __builtin_fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int row = ty * 6 + i;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = tx * 6 + j;
                if (row < rows) {
                    s_a[row * 100 + col] = __builtin_fmaf(
                        2.0315f, acc[i][j],
                        __builtin_fmaf(-4.7750f, q_reg[i][j], 3.4445f * x_reg[i][j]));
                }
            }
        }
        __syncthreads();
    }

    const float step_scale = learning_rate * 0.18f * sqrtf(96.0f);
    const float4* parameter_vec4 = reinterpret_cast<const float4*>(parameter);
    float4* parameter_out4 = reinterpret_cast<float4*>(parameter);
    for (int vector_index = tid; vector_index < vector_elements; vector_index += 256) {
        const int index = vector_index * 4;
        const int row = index / 96;
        const int col = index - row * 96;
        const float4 old_parameter = parameter_vec4[vector_index];
        float4 new_parameter;
        new_parameter.x = old_parameter.x - step_scale * s_a[row * 100 + col];
        new_parameter.y = old_parameter.y - step_scale * s_a[row * 100 + col + 1];
        new_parameter.z = old_parameter.z - step_scale * s_a[row * 100 + col + 2];
        new_parameter.w = old_parameter.w - step_scale * s_a[row * 100 + col + 3];
        parameter_out4[vector_index] = new_parameter;
    }
}
