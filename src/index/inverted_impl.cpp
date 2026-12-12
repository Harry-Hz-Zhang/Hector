module;

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

module hector.index;
import :top_k;
import hector.common;

namespace hector {

InvertedIndex::InvertedIndex(const SparseVectorAccessor *accessor) : accessor_(accessor) {}

void InvertedIndex::Add(RowId row_id) {
    const auto row = accessor_->Get(row_id);
    std::unique_lock lock(mu_);
    for (size_t i = 0; i < row.indices.size(); ++i) {
        auto &list = lists_[row.indices[i]];
        const float weight = row.values[i];
        list.minimum = std::min(list.minimum, weight);
        list.maximum = std::max(list.maximum, weight);
        auto &items = list.items;
        if (items.empty() || items.back().id < row_id) {
            items.push_back({row_id, weight});
        } else {
            auto pos = std::lower_bound(items.begin(), items.end(), row_id, [](const Posting &p, RowId id) { return p.id < id; });
            items.insert(pos, {row_id, weight});
        }
    }
    ++count_;
}

size_t InvertedIndex::Size() const {
    std::shared_lock lock(mu_);
    return count_;
}

size_t InvertedIndex::MemoryBytes() const {
    std::shared_lock lock(mu_);
    size_t bytes = lists_.size() * sizeof(decltype(lists_)::value_type);
    for (const auto &[term, list] : lists_) {
        bytes += list.items.capacity() * sizeof(Posting);
    }
    return bytes;
}

std::vector<Hit> InvertedIndex::Search(SparseVectorView query, uint32_t top_k, const RowFilter &filter, SparseAlgorithm algorithm) const {
    std::shared_lock lock(mu_);
    return algorithm == SparseAlgorithm::kTermAtATime ? TermAtATime(query, top_k, filter) : Wand(query, top_k, filter);
}

std::vector<Hit> InvertedIndex::TermAtATime(SparseVectorView query, uint32_t top_k, const RowFilter &filter) const {
    std::unordered_map<RowId, double> scores;
    for (size_t i = 0; i < query.indices.size(); ++i) {
        auto it = lists_.find(query.indices[i]);
        if (it == lists_.end()) {
            continue;
        }
        const double weight = query.values[i];
        for (const auto &p : it->second.items) {
            scores[p.id] += weight * p.weight;
        }
    }
    TopK top(top_k, scores.size());
    for (const auto &[id, score] : scores) {
        if (filter.Allows(id)) {
            top.Push({id, static_cast<float>(-score)});
        }
    }
    return std::move(top).Take();
}

std::vector<Hit> InvertedIndex::Wand(SparseVectorView query, uint32_t top_k, const RowFilter &filter) const {
    struct Cursor {
        uint32_t term;
        double weight;
        double upper;
        std::span<const Posting> rest;
        RowId Id() const { return rest.front().id; }
    };

    std::vector<Cursor> active;
    for (size_t i = 0; i < query.indices.size(); ++i) {
        const auto term = query.indices[i];
        auto it = lists_.find(term);
        if (it != lists_.end()) {
            const auto &list = it->second;
            const double weight = query.values[i];
            active.push_back({term, weight, weight * (weight < 0 ? list.minimum : list.maximum), list.items});
        }
    }

    TopK top(top_k, count_);
    // 上界按游标顺序求和，实际得分按词序求和。为两次非负上界求和留出舍入误差。
    const double margin = 1.0 + 2.0 * static_cast<double>(active.size()) * std::numeric_limits<double>::epsilon();
    while (!active.empty()) {
        std::sort(active.begin(), active.end(),
                  [](const Cursor &a, const Cursor &b) { return a.Id() == b.Id() ? a.term < b.term : a.Id() < b.Id(); });
        // 找到首个累积上界足以入堆的行。相等时仍可能按行号胜出。
        double upper = 0;
        auto pivot = active.begin();
        for (; pivot != active.end(); ++pivot) {
            upper += pivot->upper;
            if (top.Admits(static_cast<float>(-upper * margin))) {
                break;
            }
        }
        if (pivot == active.end()) {
            break;
        }
        const RowId id = pivot->Id();
        if (active.front().Id() == id) {
            double score = 0;
            for (auto &cursor : active) {
                if (cursor.Id() != id) {
                    break;
                }
                score += cursor.weight * cursor.rest.front().weight;
                cursor.rest = cursor.rest.subspan(1);
            }
            if (filter.Allows(id)) {
                top.Push({id, static_cast<float>(-score)});
            }
        } else {
            // 在 pivot 之前的行即便取得所有可用词的最大贡献也不能入堆。
            for (auto &cursor : active) {
                if (cursor.Id() == id) {
                    break;
                }
                const auto rows = cursor.rest;
                auto next = std::lower_bound(rows.begin(), rows.end(), id, [](const Posting &p, RowId target) { return p.id < target; });
                cursor.rest = {next, rows.end()};
            }
        }
        std::erase_if(active, [](const Cursor &cursor) { return cursor.rest.empty(); });
    }
    return std::move(top).Take();
}

} // namespace hector
