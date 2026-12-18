#include <musa.h>

#include <cstddef>

namespace {
MUmodule module = nullptr;
MUfunction vector_add = nullptr;
MUfunction hybridmuon_ns5 = nullptr;
}

extern "C" int r3_musa_load_module(const char* path) {
    if (path == nullptr) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    MUresult status = muInit(0);
    if (status != MUSA_SUCCESS) {
        return static_cast<int>(status);
    }
    MUcontext context = nullptr;
    status = muCtxGetCurrent(&context);
    if (status != MUSA_SUCCESS || context == nullptr) {
        return static_cast<int>(status == MUSA_SUCCESS ? MUSA_ERROR_INVALID_CONTEXT : status);
    }
    status = muModuleLoad(&module, path);
    if (status != MUSA_SUCCESS) {
        return static_cast<int>(status);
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
    hybridmuon_ns5 = nullptr;
    const MUresult status = muModuleUnload(module);
    module = nullptr;
    return static_cast<int>(status);
}

extern "C" int r3_musa_load_hybrid_module(const char* path) {
    if (path == nullptr) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    MUresult status = muInit(0);
    if (status != MUSA_SUCCESS) {
        return static_cast<int>(status);
    }
    MUcontext context = nullptr;
    status = muCtxGetCurrent(&context);
    if (status != MUSA_SUCCESS || context == nullptr) {
        return static_cast<int>(status == MUSA_SUCCESS ? MUSA_ERROR_INVALID_CONTEXT : status);
    }
    if (module != nullptr) {
        status = muModuleUnload(module);
        module = nullptr;
        vector_add = nullptr;
        hybridmuon_ns5 = nullptr;
        if (status != MUSA_SUCCESS) {
            return static_cast<int>(status);
        }
    }
    status = muModuleLoad(&module, path);
    if (status != MUSA_SUCCESS) {
        return static_cast<int>(status);
    }
    return static_cast<int>(muModuleGetFunction(&hybridmuon_ns5, module, "r3_hybridmuon_ns5"));
}

extern "C" int r3_musa_launch_hybridmuon_ns5(
    void** updates, void** parameters, void* workspace, float learning_rate,
    void* stream) {
    if (hybridmuon_ns5 == nullptr || updates == nullptr || parameters == nullptr || workspace == nullptr) {
        return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
    }
    for (int index = 0; index < 10; ++index) {
        if (updates[index] == nullptr || parameters[index] == nullptr) {
            return static_cast<int>(MUSA_ERROR_INVALID_VALUE);
        }
    }
    void* arguments[22];
    for (int index = 0; index < 10; ++index) {
        arguments[index] = &updates[index];
        arguments[index + 10] = &parameters[index];
    }
    arguments[20] = &workspace;
    arguments[21] = &learning_rate;
    return static_cast<int>(muLaunchKernel(
        hybridmuon_ns5, 10, 1, 1, 128, 1, 1, 0,
        reinterpret_cast<MUstream>(stream), arguments, nullptr));
}
