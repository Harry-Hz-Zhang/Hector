#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include <algorithm>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <pthread.h>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <thread>
#include <utility>
#include <vector>

import hector.common;
import hector.distance;
import hector.eval_io;
import hector.index;

namespace {
using namespace hector;
using Clock = std::chrono::steady_clock;
using Neighbors = std::vector<std::vector<int32_t>>;

void RequireOk(const absl::Status &status) {
    if (!status.ok()) {
        throw std::runtime_error(status.ToString());
    }
}

template <class T> T Unwrap(absl::StatusOr<T> result) {
    RequireOk(result.status());
    return *std::move(result);
}

uint32_t Number(const std::string &s, bool allow_zero = false) {
    uint32_t value = 0;
    const auto end = s.data() + s.size();
    auto [ptr, ec] = std::from_chars(s.data(), end, value);
    if (ec != std::errc{} || ptr != end || (!allow_zero && value == 0)) {
        throw std::invalid_argument("invalid integer: " + s);
    }
    return value;
}

class Args {
  public:
    Args(int argc, char **argv) {
        for (int i = 2; i < argc; ++i) {
            std::string key = argv[i];
            if (!key.starts_with("--")) {
                throw std::invalid_argument("expected --option, got " + key);
            }
            key.erase(0, 2);
            const size_t split = key.find('=');
            if (split != std::string::npos) {
                values_[key.substr(0, split)] = key.substr(split + 1);
            } else if (key == "flat_baseline") {
                values_[key] = "1";
            } else if (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--")) {
                values_[key] = argv[++i];
            } else {
                throw std::invalid_argument("missing value for --" + key);
            }
        }
    }

    std::string Get(const std::string &name, const std::string &fallback = "") const {
        const auto pos = values_.find(name);
        if (pos != values_.end()) {
            return pos->second;
        }
        if (fallback.empty()) {
            throw std::invalid_argument("missing --" + name);
        }
        return fallback;
    }

    uint32_t Count(const std::string &name, uint32_t fallback, bool allow_zero = false) const {
        const auto pos = values_.find(name);
        return pos == values_.end() ? fallback : Number(pos->second, allow_zero);
    }

  private:
    std::map<std::string, std::string> values_;
};

void Synth(const Args &args) {
    const std::filesystem::path dir(args.Get("out"));
    std::filesystem::create_directories(dir);
    const uint32_t dim = args.Count("dim", 16);
    const uint32_t clusters = args.Count("clusters", 16);
    std::mt19937 rng(args.Count("seed", 42, true));
    std::normal_distribution<float> normal;
    std::vector<float> centers(static_cast<size_t>(clusters) * dim);
    for (float &x : centers) {
        x = normal(rng);
    }
    const auto generate = [&](size_t rows, const char *name) {
        FloatMatrix matrix{dim, std::vector<float>(rows * dim)};
        for (size_t i = 0; i < matrix.data.size(); ++i) {
            matrix.data[i] = centers[i % centers.size()] + 0.5F * normal(rng);
        }
        RequireOk(WriteFvecs((dir / name).string(), matrix));
    };
    generate(args.Count("n", 2000), "base.fvecs");
    generate(args.Count("nq", 50), "query.fvecs");
}

class Vectors final : public DenseVectorAccessor {
  public:
    Vectors(const std::string &path, size_t limit, MetricType metric) : matrix_(Unwrap(ReadFvecs(path, limit))) {
        if (metric == MetricType::kCosine) {
            for (size_t offset = 0; offset < matrix_.data.size(); offset += dim()) {
                NormalizeInPlace(std::span(matrix_.data).subspan(offset, dim()));
            }
        }
    }
    uint32_t dim() const override { return matrix_.dim; }
    RowId size() const override { return static_cast<RowId>(matrix_.rows()); }
    std::span<const float> Get(RowId id) const override { return std::span(matrix_.data).subspan(static_cast<size_t>(id) * dim(), dim()); }

  private:
    FloatMatrix matrix_;
};

MetricType ParseMetric(const std::string &name) {
    if (name == "l2") {
        return MetricType::kL2;
    }
    if (name == "ip") {
        return MetricType::kInnerProduct;
    }
    if (name == "cosine") {
        return MetricType::kCosine;
    }
    throw std::invalid_argument("unknown metric: " + name);
}

DistanceKernel ParseKernel(const std::string &name) {
    if (name == "scalar") {
        return DistanceKernel::kScalar;
    }
    if (name == "autovec") {
        return DistanceKernel::kAutoVec;
    }
    if (name == "neon") {
        return DistanceKernel::kNeon;
    }
    throw std::invalid_argument("unknown kernel: " + name);
}

struct Data {
    const std::string metric_name;
    const MetricType metric;
    const Vectors base;
    const Vectors query;
    const RowFilter all;
    const uint32_t k;

    explicit Data(const Args &args, uint32_t default_k)
        : metric_name(args.Get("metric", "l2")), metric(ParseMetric(metric_name)), base(args.Get("base"), args.Count("n", UINT32_MAX), metric),
          query(args.Get("query"), args.Count("nq", UINT32_MAX), metric), all(RowFilter::AllowAll(base.size())), k(args.Count("k", default_k)) {
        if (base.dim() != query.dim() || k > base.size()) {
            throw std::invalid_argument("base/query dimensions differ or k exceeds the base size");
        }
    }
};

double Build(VectorIndex &index, RowId n) {
    const auto start = Clock::now();
    for (RowId id = 0; id < n; ++id) {
        index.Add(id);
    }
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void GroundTruth(const Args &args) {
    const auto out = args.Get("out");
    const Data data(args, 100);
    FlatIndex flat(data.base.dim(), data.metric, &data.base);
    Build(flat, data.base.size());
    Neighbors answers(data.query.size());
    const uint32_t threads = std::min(args.Count("threads", 8), data.query.size());
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (uint32_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            for (RowId i = t; i < data.query.size(); i += threads) {
                const auto hits = flat.Search(data.query.Get(i), data.k, {}, data.all);
                answers[i].reserve(data.k);
                for (const auto &hit : hits) {
                    answers[i].push_back(static_cast<int32_t>(hit.row_id));
                }
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }
    RequireOk(WriteIvecs(out, answers));
}

size_t Matches(std::span<const int32_t> ids, std::span<const int32_t> ref, uint32_t k) {
    const auto expected = ref.first(k);
    return std::count_if(ids.begin(), ids.end(), [&](int32_t id) { return std::find(expected.begin(), expected.end(), id) != expected.end(); });
}

Neighbors Answers(const std::string &path, size_t limit, uint32_t k) {
    auto rows = Unwrap(ReadIvecs(path, limit));
    if (rows.front().size() < k) {
        throw std::invalid_argument("not enough neighbors in " + path);
    }
    return rows;
}

void Check(const Args &args) {
    const auto k = args.Count("k", 10);
    const auto nq = args.Count("nq", UINT32_MAX);
    const auto gt = Answers(args.Get("gt"), nq, k);
    const auto ref = Answers(args.Get("ref"), nq, k);
    if (gt.size() != ref.size()) {
        throw std::invalid_argument("ground truth and reference query counts differ");
    }
    size_t matches = 0;
    for (size_t i = 0; i < gt.size(); ++i) {
        matches += Matches(std::span(gt[i]).first(k), ref[i], k);
    }
    std::cout << "recall=" << std::setprecision(12) << static_cast<double>(matches) / static_cast<double>(gt.size() * k) << '\n';
}

double Median(std::vector<double> &values) {
    std::sort(values.begin(), values.end());
    return (values[values.size() / 2] + values[(values.size() - 1) / 2]) * 0.5;
}

struct Sample {
    double recall;
    double p50_us;
    double p99_us;
    double qps;
};

template <class Search> size_t Warmup(const Search &search, const Neighbors &gt, uint32_t k, RowId first, uint32_t step) {
    // 预热时统计召回，计时区间只跑检索。
    size_t matches = 0;
    std::vector<int32_t> ids;
    ids.reserve(k);
    for (RowId i = first; i < gt.size(); i += step) {
        ids.clear();
        for (const Hit &hit : search(i)) {
            ids.push_back(static_cast<int32_t>(hit.row_id));
        }
        matches += Matches(ids, gt[i], k);
    }
    return matches;
}

Sample Measure(const VectorIndex &index, const Data &data, const Neighbors &gt, SearchParams params, uint32_t repeat) {
    const size_t n = data.query.size();
    const auto search = [&](RowId i) { return index.Search(data.query.Get(i), data.k, params, data.all); };

    const size_t matches = Warmup(search, gt, data.k, 0, 1);

    std::vector<double> times(n);
    std::vector<double> p50(repeat), p99(repeat), qps(repeat);
    for (uint32_t r = 0; r < repeat; ++r) {
        const auto start = Clock::now();
        for (RowId i = 0; i < n; ++i) {
            const auto before = Clock::now();
            const auto hits = search(i);
            times[i] = std::chrono::duration<double, std::micro>(Clock::now() - before).count();
        }
        qps[r] = static_cast<double>(n) / std::chrono::duration<double>(Clock::now() - start).count();
        std::sort(times.begin(), times.end());
        // nearest-rank 为 ceil(n*p/100)，数组下标从 0 起。
        p50[r] = times[(n * 50 - 1) / 100];
        p99[r] = times[(n * 99 - 1) / 100];
    }
    return {static_cast<double>(matches) / static_cast<double>(n * data.k), Median(p50), Median(p99), Median(qps)};
}

struct Throughput {
    double recall;
    double qps;
};

Throughput MeasureParallel(const HnswIndex &graph, const Data &data, const Neighbors &gt, SearchParams params, uint32_t threads, uint32_t repeat) {
    // 每个工作线程先在自己的查询分片上预热，计时不包括线程启动和召回计算。
    std::vector<size_t> matches(threads);
    std::vector<double> qps(repeat);
    std::barrier gate(threads + 1);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (uint32_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            const auto search = [&](RowId i) { return graph.Search(data.query.Get(i), data.k, params, data.all); };
            matches[t] = Warmup(search, gt, data.k, t, threads);
            gate.arrive_and_wait();
            for (uint32_t r = 0; r < repeat; ++r) {
                gate.arrive_and_wait();
                for (RowId i = t; i < data.query.size(); i += threads) {
                    search(i);
                }
                gate.arrive_and_wait();
            }
        });
    }
    gate.arrive_and_wait();
    for (double &rate : qps) {
        const auto start = Clock::now();
        gate.arrive_and_wait();
        gate.arrive_and_wait();
        rate = data.query.size() / std::chrono::duration<double>(Clock::now() - start).count();
    }
    for (auto &worker : workers) {
        worker.join();
    }
    const auto total = std::accumulate(matches.begin(), matches.end(), size_t{0});
    return {static_cast<double>(total) / (static_cast<double>(data.query.size()) * data.k), Median(qps)};
}

void Run(const Args &args, std::string_view command) {
    const bool parallel = command == "parallel";
    const bool quant = command == "quant";
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const Data data(args, 10);
    const auto gt = Answers(args.Get("gt"), data.query.size(), data.k);
    if (gt.size() != data.query.size()) {
        throw std::invalid_argument("ground truth and input query counts differ");
    }
    const auto dataset = args.Get("dataset");
    const auto kernel_name = args.Get("kernel", "neon");
    const auto kernel = ParseKernel(kernel_name);
    const HnswConfig config{args.Count("m", 16), args.Count("ef_construction", 200)};
    if (config.m < 2 || config.m > 128 || config.ef_construction < config.m || config.ef_construction > 4096) {
        throw std::invalid_argument("expected 2 <= m <= 128 and m <= ef_construction <= 4096");
    }
    const auto repeat = args.Count("repeat", 3);
    const auto n = data.base.size();
    const auto dim = data.base.dim();
    const auto path = args.Get("csv");
    std::string header = "dataset,n,dim,metric,kernel,m,ef_construction,";
    if (parallel) {
        header += "threads,";
    } else if (quant) {
        header += "precision,rerank_candidates,";
    }
    header += "ef_search,recall_at_" + std::to_string(data.k);
    if (parallel) {
        header += ",qps,build_s";
    } else {
        header += ",p50_us,p99_us,qps,build_s,inserts_per_s,";
        header += quant ? "index_bytes" : "graph_bytes";
        header += ",raw_bytes,max_rss_bytes,level0_reachable";
    }
    std::ofstream csv(path, std::ios::app | std::ios::ate);
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    if (csv.tellp() == 0) {
        csv << header << '\n';
    } else {
        std::ifstream prior(path);
        std::string previous_header;
        if (!std::getline(prior, previous_header) || previous_header != header) {
            throw std::invalid_argument("incompatible CSV header in " + path + ", expected " + header);
        }
    }
    csv << std::setprecision(12);
    const auto write_config = [&] {
        csv << dataset << ',' << n << ',' << dim << ',' << data.metric_name << ',' << kernel_name << ',' << config.m << ',' << config.ef_construction
            << ',';
    };
    if (parallel) {
        const SearchParams params{args.Count("ef_search", 64)};
        std::vector<RowId> ids(n);
        std::iota(ids.begin(), ids.end(), RowId{0});
        for (uint32_t threads : {1U, 2U, 4U, 8U}) {
            HnswIndex graph(dim, data.metric, config, &data.base, kernel);
            const auto start = Clock::now();
            graph.Build(ids, threads);
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            const auto sample = MeasureParallel(graph, data, gt, params, threads, repeat);
            write_config();
            csv << threads << ',' << params.ef_search << ',' << sample.recall << ',' << sample.qps << ',' << seconds << '\n';
            csv.flush();
        }
        return;
    }
    const auto report = [&](const std::string &width, const Sample &sample, double seconds, size_t graph_bytes, size_t reachable) {
        struct rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        write_config();
        csv << width << ',' << sample.recall << ',' << sample.p50_us << ',' << sample.p99_us << ',' << sample.qps << ',' << seconds << ','
            << n / seconds << ',' << graph_bytes << ',' << sizeof(float) * dim * n << ',' << usage.ru_maxrss << ',' << reachable << '\n';
        csv.flush();
    };

    if (quant) {
        const auto width = args.Count("ef_search", 64);
        // 固定种子与插入顺序。建图只读浮点列，两次构图的邻接表相同。
        for (const bool enabled : {false, true}) {
            HnswIndex graph(dim, data.metric, config, &data.base, kernel, enabled);
            const double seconds = Build(graph, n);
            const auto stats = graph.Stats();
            const auto bytes = graph.MemoryBytes();
            const auto evaluate = [&](const std::string &label, uint32_t count) {
                report(label + "," + std::to_string(width), Measure(graph, data, gt, SearchParams{width, count}, repeat), seconds, bytes,
                       stats.level0_reachable);
            };
            if (enabled) {
                for (const uint32_t count : {data.k, 2 * data.k, 4 * data.k}) {
                    evaluate("int8," + std::to_string(count), count);
                }
                evaluate("int8,auto", 0);
            } else {
                evaluate("fp32,0", 0);
            }
        }
        return;
    }

    {
        HnswIndex graph(dim, data.metric, config, &data.base, kernel);
        const double seconds = Build(graph, n);
        const auto stats = graph.Stats();
        const auto bytes = graph.MemoryBytes();
        std::istringstream widths(args.Get("ef_list", "10,16,32,48,64,96,128,256,512"));
        for (std::string width; std::getline(widths, width, ',');) {
            report(width, Measure(graph, data, gt, SearchParams{Number(width)}, repeat), seconds, bytes, stats.level0_reachable);
        }
    }
    if (args.Get("flat_baseline", "0") == "1") {
        FlatIndex flat(dim, data.metric, &data.base, kernel);
        const double seconds = Build(flat, n);
        report("flat", Measure(flat, data, gt, {}, repeat), seconds, 0, 0);
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view command = argc > 1 ? argv[1] : "";
        const Args args(argc, argv);
        if (command == "synth") {
            Synth(args);
        } else if (command == "gt") {
            GroundTruth(args);
        } else if (command == "run" || command == "parallel" || command == "quant") {
            Run(args, command);
        } else if (command == "check") {
            Check(args);
        } else {
            throw std::invalid_argument("expected synth, gt, run, parallel, quant or check");
        }
    } catch (const std::exception &e) {
        std::cerr << "hector_eval: " << e.what() << '\n';
        return 1;
    }
}
