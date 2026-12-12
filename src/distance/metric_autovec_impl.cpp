module;

#include <cstddef>

module hector.distance;

namespace hector {

float L2SquaredAutoVec(const float *a, const float *b, size_t dim) {
#pragma clang fp reassociate(on)
    float sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

float InnerProductAutoVec(const float *a, const float *b, size_t dim) {
#pragma clang fp reassociate(on)
    float sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

} // namespace hector
