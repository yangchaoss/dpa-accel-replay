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
    const int thread = TID_X;
    const int threads = BDIM_X;

    __shared__ float x_a[96 * 96];
    __shared__ float x_b[96 * 96];
    __shared__ float gram[96 * 96];
    __shared__ float gram_poly[96 * 96];
    __shared__ float norm_partials[256];

    float* current = x_a;
    float* next = x_b;
    float local_sum = 0.0f;
    for (int index = thread; index < elements; index += threads) {
        const float value = update[index];
        current[index] = value;
        local_sum += value * value;
    }
    norm_partials[thread] = local_sum;
    __syncthreads();
    for (int offset = threads / 2; offset > 0; offset >>= 1) {
        if (thread < offset) {
            norm_partials[thread] += norm_partials[thread + offset];
        }
        __syncthreads();
    }
    float norm = sqrtf(norm_partials[0]);
    if (norm < 1.0e-7f) norm = 1.0e-7f;
    for (int index = thread; index < elements; index += threads) {
        current[index] /= norm;
    }
    __syncthreads();

    for (int step = 0; step < 5; ++step) {
        for (int index = thread; index < rows * rows; index += threads) {
            const int row = index / rows;
            const int col = index - row * rows;
            float sum = 0.0f;
            for (int k = 0; k < 96; ++k) {
                sum += current[row * 96 + k] * current[col * 96 + k];
            }
            gram[row * 96 + col] = sum;
        }
        __syncthreads();

        for (int index = thread; index < rows * rows; index += threads) {
            const int row = index / rows;
            const int col = index - row * rows;
            float sum = 0.0f;
            for (int k = 0; k < rows; ++k) {
                sum += gram[row * 96 + k] * gram[k * 96 + col];
            }
            gram_poly[row * 96 + col] = -4.7750f * gram[row * 96 + col]
                                         + 2.0315f * sum;
        }
        __syncthreads();

        for (int index = thread; index < elements; index += threads) {
            const int row = index / 96;
            const int col = index - row * 96;
            float sum = 0.0f;
            for (int k = 0; k < rows; ++k) {
                sum += gram_poly[row * 96 + k] * current[k * 96 + col];
            }
            next[index] = 3.4445f * current[index] + sum;
        }
        __syncthreads();
        float* swap = current;
        current = next;
        next = swap;
    }

    const float scale = 0.18f * sqrtf(96.0f);
    for (int index = thread; index < elements; index += threads) {
        parameter[index] -= learning_rate * scale * current[index];
    }
}
