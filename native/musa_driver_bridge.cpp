#include <musa.h>

#include <cstddef>

namespace {
MUmodule module = nullptr;
MUfunction vector_add = nullptr;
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
    const MUresult status = muModuleUnload(module);
    module = nullptr;
    return static_cast<int>(status);
}
