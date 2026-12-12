#include <benchmark/benchmark.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

import hector.common;
import hector.distance;

namespace {

std::vector<float> RandomVector(size_t dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> values(dim);
    for (float &value : values) {
        value = dist(rng);
    }
    return values;
}

void BM_DistanceKernel(benchmark::State &state) {
    constexpr std::array kernels = {std::array{hector::L2SquaredScalar, hector::L2SquaredAutoVec, hector::L2SquaredNeon},
                                    std::array{hector::InnerProductScalar, hector::InnerProductAutoVec, hector::InnerProductNeon}};
    const auto dim = static_cast<size_t>(state.range(0));
    const auto metric = static_cast<size_t>(state.range(1));
    const auto kernel = static_cast<size_t>(state.range(2));
    const auto distance = kernels[metric][kernel];
    const auto a = RandomVector(dim, 42);
    const auto b = RandomVector(dim, 7);

    for ([[maybe_unused]] auto _ : state) {
        benchmark::DoNotOptimize(distance(a.data(), b.data(), dim));
    }
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_DistanceKernel)->ArgsProduct({{128, 384, 768, 1024, 4096}, {0, 1}, {0, 1, 2}})->ArgNames({"dim", "metric", "kernel"});

} // namespace
