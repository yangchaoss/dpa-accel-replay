#include <musa.h>

#include <cmath>
#include <cstddef>

// The struct layouts below MUST stay identical to native/hybridmuon_ns5.mu.
constexpr int R3_MAX_MATRICES = 16;
constexpr int R3_MAX_ADAM = 16;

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

namespace {
MUmodule module = nullptr;
MUfunction vector_add = nullptr;
MUfunction hybridmuon_step = nullptr;
MUfunction hybridmuon_adam = nullptr;
bool context_checked = false;
}

static int ensure_context() {
    MUresult status = muInit(0);
    if (status != MUSA_SUCCESS) {
        return static_cast<int>(status);
    }
    MUcontext context = nullptr;
    status = muCtxGetCurrent(&context);
    if (status != MUSA_SUCCESS || context == nullptr) {
        return static_cast<int>(status == MUSA_SUCCESS ? MUSA_ERROR_INVALID_CONTEXT : status);
    }
    context_checked = true;
    return 0;
}

extern "C" int r3_musa_load_module(const char* path) {
    if (path == nullptr) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    int status = ensure_context();
    if (status != 0) {
        return status;
    }
    status = static_cast<int>(muModuleLoad(&module, path));
    if (status != 0) {
        return status;
    }
    return static_cast<int>(muModuleGetFunction(&vector_add, module, "r3_vector_add"));
}

extern "C" int r3_musa_launch_vector_add(
    const float* left, const float* right, float* output, int count, void* stream) {
    if (vector_add == nullptr || left == nullptr || right == nullptr || output == nullptr || count < 0) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    void* arguments[] = {
        &left,
        &right,
        &output,
        &count,
    };
    const unsigned int blocks = static_cast<unsigned int>((count + 255) / 256);
    return static_cast<int>(muLaunchKernel(
        vector_add, blocks, 1, 1, 256, 1, 1, 0,
        reinterpret_cast<MUstream>(stream), arguments, nullptr));
}

extern "C" int r3_musa_unload_module() {
    if (module == nullptr) {
        return static_cast<int>(MUSA_SUCCESS);
    }
    vector_add = nullptr;
    hybridmuon_step = nullptr;
    hybridmuon_adam = nullptr;
    const MUresult status = muModuleUnload(module);
    module = nullptr;
    return static_cast<int>(status);
}

extern "C" int r3_musa_load_hybrid_module(const char* path) {
    if (path == nullptr) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    int status = ensure_context();
    if (status != 0) {
        return status;
    }
    if (module != nullptr) {
        status = static_cast<int>(muModuleUnload(module));
        module = nullptr;
        vector_add = nullptr;
        hybridmuon_step = nullptr;
        hybridmuon_adam = nullptr;
        if (status != 0) {
            return status;
        }
    }
    status = static_cast<int>(muModuleLoad(&module, path));
    if (status != 0) {
        return status;
    }
    status = static_cast<int>(muModuleGetFunction(&hybridmuon_step, module, "r3_hybridmuon_step"));
    if (status != 0) {
        return status;
    }
    return static_cast<int>(muModuleGetFunction(&hybridmuon_adam, module, "r3_hybridmuon_adam"));
}

extern "C" int r3_musa_launch_hybridmuon_step(
    const long long* grad,
    const long long* momentum,
    const long long* param,
    const long long* magma,
    const float* lr_scale,
    const float* decay,
    const float* damping,
    const int* rows,
    const int* cols,
    int count,
    int use_momentum,
    int use_magma,
    float momentum_value,
    void* stream) {
    if (hybridmuon_step == nullptr || grad == nullptr || momentum == nullptr || param == nullptr ||
        lr_scale == nullptr || decay == nullptr || damping == nullptr || rows == nullptr ||
        cols == nullptr) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    if (count <= 0 || count > R3_MAX_MATRICES) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    if (use_magma && magma == nullptr) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    R3MuonBatch batch;
    for (int index = 0; index < count; ++index) {
        batch.grad[index] = grad[index];
        batch.momentum[index] = momentum[index];
        batch.param[index] = param[index];
        batch.magma[index] = magma == nullptr ? 0 : magma[index];
        batch.lr_scale[index] = lr_scale[index];
        batch.decay[index] = decay[index];
        batch.damping[index] = damping[index];
        batch.rows[index] = rows[index];
        batch.cols[index] = cols[index];
    }
    batch.count = count;
    batch.use_momentum = use_momentum ? 1 : 0;
    batch.use_magma = use_magma ? 1 : 0;
    void* arguments[] = {&batch, &momentum_value};
    return static_cast<int>(muLaunchKernel(
        hybridmuon_step, static_cast<unsigned int>(count), 1, 1, 256, 1, 1, 0,
        reinterpret_cast<MUstream>(stream), arguments, nullptr));
}

extern "C" int r3_musa_launch_hybridmuon_adam(
    const long long* grad,
    const long long* exp_avg,
    const long long* exp_avg_sq,
    const long long* param,
    const float* step_size,
    const float* bias_corr2,
    const float* decay,
    const long long* numel,
    int count,
    float beta1,
    float beta2,
    float eps,
    void* stream) {
    if (hybridmuon_adam == nullptr || grad == nullptr || exp_avg == nullptr ||
        exp_avg_sq == nullptr || param == nullptr || step_size == nullptr ||
        bias_corr2 == nullptr || decay == nullptr || numel == nullptr) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    if (count <= 0 || count > R3_MAX_ADAM) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    R3AdamBatch batch;
    for (int index = 0; index < count; ++index) {
        batch.grad[index] = grad[index];
        batch.exp_avg[index] = exp_avg[index];
        batch.exp_avg_sq[index] = exp_avg_sq[index];
        batch.param[index] = param[index];
        batch.step_size[index] = step_size[index];
        batch.bias_corr2[index] = bias_corr2[index];
        batch.decay[index] = decay[index];
        batch.numel[index] = static_cast<int>(numel[index]);
    }
    batch.count = count;
    void* arguments[] = {&batch, &beta1, &beta2, &eps};
    return static_cast<int>(muLaunchKernel(
        hybridmuon_adam, static_cast<unsigned int>(count), 1, 1, 256, 1, 1, 0,
        reinterpret_cast<MUstream>(stream), arguments, nullptr));
}

extern "C" int r3_musa_launch_hybridmuon_ns5(
    const long long* updates,
    const long long* parameters,
    float learning_rate,
    void* stream) {
    // Legacy ten-slot entry point: six 70x96 then four 96x96, magma/momentum off.
    static const int rows_table[10] = {70, 70, 70, 70, 70, 70, 96, 96, 96, 96};
    static const int cols_table[10] = {96, 96, 96, 96, 96, 96, 96, 96, 96, 96};
    long long momentum_ptrs[R3_MAX_MATRICES] = {0};
    float lr_scale[R3_MAX_MATRICES];
    float decay[R3_MAX_MATRICES];
    float damping[R3_MAX_MATRICES];
    long long param_ptrs[R3_MAX_MATRICES];
    for (int index = 0; index < 10; ++index) {
        const int big = rows_table[index] > cols_table[index] ? rows_table[index] : cols_table[index];
        lr_scale[index] = static_cast<float>(learning_rate * 0.18 * std::sqrt(static_cast<double>(big)));
        decay[index] = 1.0f;
        damping[index] = 1.0f;
        param_ptrs[index] = parameters[index];
    }
    return r3_musa_launch_hybridmuon_step(
        updates, momentum_ptrs, param_ptrs, nullptr,
        lr_scale, decay, damping, rows_table, cols_table, 10,
        0, 0, 0.0f, stream);
}
