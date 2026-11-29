#ifndef OPTIMIZER_UTILS_LIVENESS_COMPACT_SET_HPP_INCLUDED
#define OPTIMIZER_UTILS_LIVENESS_COMPACT_SET_HPP_INCLUDED

#include <optimizer/programIR/ir_types.hpp>
#include <optimizer/utils/dynamic_bitset.hpp>
#include <optimizer/utils/sparse_set.hpp>
#include <utility/assumptions.hpp>

#include <bit>
#include <memory>
#include <optional>
#include <unordered_map>

namespace optimizer::utils::liveness
{
using Operand = program::OperandIR_raw;
using LiveSet = optimizer::utils::SparseSet<Operand>;

class LiveOperandIndex
{
  public:
    explicit LiveOperandIndex(const LiveSet& operands)
        : operands_{operands.begin(), operands.end()}
    {
        ids_.reserve(operands_.size());
        for (std::size_t id = 0; id < operands_.size(); ++id)
        {
            ids_.emplace(operands_[id], id);
        }
    }

    std::size_t size() const noexcept { return operands_.size(); }
    const Operand& operand(std::size_t id) const { return operands_.at(id); }

    std::optional<std::size_t> find(const Operand& operand) const
    {
        const auto it = ids_.find(operand);
        if (it == ids_.end())
        {
            return {};
        }
        return it->second;
    }

  private:
    std::vector<Operand> operands_;
    std::unordered_map<Operand, std::size_t> ids_;
};

// Solver states and retained metadata share one immutable per-function vocabulary.
// The public sparse query result is expanded only when explicitly requested.
class CompactLiveSet
{
  public:
    CompactLiveSet() = default;
    explicit CompactLiveSet(std::shared_ptr<const LiveOperandIndex> index)
        : index_{std::move(index)}, bits_{index_->size()}
    {}

    bool contains(const Operand& operand) const
    {
        const auto id = index_ ? index_->find(operand) : std::nullopt;
        return id && bits_.test(*id);
    }

    void insert(const Operand& operand)
    {
        ASSUMPTION(index_ != nullptr);
        const auto id = index_->find(operand);
        ASSUMPTION(id.has_value());
        bits_.set(*id);
        expanded_.reset();
    }

    void erase(const Operand& operand)
    {
        const auto id = index_ ? index_->find(operand) : std::nullopt;
        if (id)
        {
            bits_.reset(*id);
            expanded_.reset();
        }
    }

    void union_with(const CompactLiveSet& other)
    {
        ASSUMPTION(index_ == other.index_);
        auto& words = bits_.words();
        for (std::size_t i = 0; i < words.size(); ++i)
        {
            words[i] |= other.bits_.words()[i];
        }
        expanded_.reset();
    }

    void subtract(const CompactLiveSet& other)
    {
        ASSUMPTION(index_ == other.index_);
        bits_.subtract(other.bits_);
        expanded_.reset();
    }

    bool operator==(const CompactLiveSet& other) const
    {
        if (index_ == other.index_)
        {
            return bits_ == other.bits_;
        }
        return materialize() == other.materialize();
    }

    LiveSet materialize() const
    {
        LiveSet result;
        const auto& words = bits_.words();
        for (std::size_t word = 0; word < words.size(); ++word)
        {
            auto remaining = words[word];
            while (remaining != 0)
            {
                const auto id = word * DynamicBitset::BITS_PER_WORD
                    + std::countr_zero(remaining);
                result.insert(index_->operand(id));
                remaining &= remaining - 1;
            }
        }
        return result;
    }

    const LiveSet& values() const
    {
        if (!expanded_)
        {
            expanded_ = materialize();
        }
        return *expanded_;
    }

  private:
    std::shared_ptr<const LiveOperandIndex> index_;
    DynamicBitset bits_;
    mutable std::optional<LiveSet> expanded_;
};

} // namespace optimizer::utils::liveness

#endif
