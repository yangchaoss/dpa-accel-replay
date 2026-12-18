#include "musa_rtc_header.h"

extern "C" __global__ void r3_vector_add(
    const float* left, const float* right, float* output, int count) {
    const int index = BID_X * BDIM_X + TID_X;
    if (index < count) {
        output[index] = left[index] + right[index];
    }
}
