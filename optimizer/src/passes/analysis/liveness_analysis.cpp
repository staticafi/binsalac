#include <optimizer/passes/analysis/liveness_analysis.hpp>

#include <optimizer/metadata/liveness.hpp>
#include <optimizer/pipeline/pass_names.hpp>
#include <optimizer/programIR/basic_block_ir.hpp>
#include <optimizer/programIR/function_ir.hpp>
#include <optimizer/programIR/instruction_ir.hpp>
#include <optimizer/programIR/program_ir.hpp>
#include <optimizer/query/translation_query.hpp>
#include <optimizer/utils/liveness/import.hpp>
#include <optimizer/utils/view/flattened_cfg_view.hpp>

#include <utility/assumptions.hpp>
#include <utility/log.hpp>
#include <utility/timeprof.hpp>

#include <cstddef>
#include <memory>
#include <queue>
#include <sstream>
#include <utility>
#include <vector>

namespace optimizer::passes
{
namespace
{

std::string me()
{
    std::ostringstream oss;
    oss << pipeline::names::liveness;
    oss << ": ";
    return oss.str();
}

void add_block_uses_before_defs(const utils::LiveSet& uses, utils::CompactLiveSet& block_use,
                                const utils::CompactLiveSet& block_def)
{
    for (const auto& use : uses)
    {
        if (!block_def.contains(use))
        {
            block_use.insert(use);
        }
    }
}

void add_block_defs(const utils::LiveSet& defs, utils::CompactLiveSet& block_def)
{
    for (const auto& def : defs)
    {
        block_def.insert(def);
    }
}

std::size_t pop_worklist(std::queue<std::size_t>& worklist, std::vector<bool>& in_worklist)
{
    const auto block = worklist.front();
    worklist.pop();

    in_worklist[block] = false;

    return block;
}

void update_removable_instruction_set(const program::InstructionIR_sptr&  instruction,
                                      const utils::LiveSet&               memory,
                                      utils::CompactLiveSet&              live,
                                      metadata::liveness::BasicBlockMeta& bb_meta)
{
    ASSUMPTION(instruction != nullptr);

    if (utils::is_instruction_removable(instruction, live))
    {
        bb_meta.removable_instructions.insert(instruction.get());
    }

    utils::CompactLiveSet live_before;
    utils::apply_backward_transfer(instruction, memory, live, live_before);
    live = std::move(live_before);
}

class FunctionContext
{
  public:
    explicit FunctionContext(program::FunctionIR_sptr function)
        : function_{std::move(function)}, cfg_{function_},
          memory_{utils::memory_read_set(*function_)},
          index_{make_operand_index()}
    {
        ASSUMPTION(function_ != nullptr);
    }

    void run()
    {
        LOG(LSL_DEBUG, me() << info() << "Running function context");

        init_data();
        solve();
        materialize();

        LOG(LSL_DEBUG, me() << info() << "Done function context");
    }

  private:
    std::shared_ptr<const utils::LiveOperandIndex> make_operand_index() const
    {
        auto operands = memory_;
        for (std::size_t block = 0; block < cfg_.size(); ++block)
        {
            for (const auto& instruction : cfg_.block(block)->get_instructions())
            {
                for (const auto& operand : instruction->get_operands())
                {
                    if (utils::is_trackable_operand(operand))
                    {
                        operands.insert(operand);
                    }
                }
            }
        }
        return std::make_shared<const utils::LiveOperandIndex>(operands);
    }

    std::string info() const
    {
        const auto program = function_->get_program();
        ASSUMPTION(program != nullptr);

        query::TranslationQuery translation{program};

        auto name = translation.function_name(function_);
        if (name.empty())
        {
            name = "<unnamed>";
        }

        std::ostringstream oss;
        oss << "[" << name << "] ";
        return oss.str();
    }

    void init_data()
    {
        LOG(LSL_DEBUG, me() << info() << "Initializing data");

        init_block_local_sets();
        init_states();

        LOG(LSL_DEBUG, me() << info() << "Initialized data: blocks=" << cfg_.size());
    }

    void init_block_local_sets()
    {
        LOG(LSL_DEBUG, me() << info() << "Initializing block-local sets");

        block_use_.assign(cfg_.size(), utils::CompactLiveSet(index_));
        block_def_.assign(cfg_.size(), utils::CompactLiveSet(index_));

        for (std::size_t block = 0; block < cfg_.size(); ++block)
        {
            init_block_local_sets(block);
        }

        LOG(LSL_DEBUG, me() << info() << "Initialized block-local sets");
    }

    void init_block_local_sets(std::size_t block)
    {
        auto& block_use = block_use_[block];
        auto& block_def = block_def_[block];

        utils::LiveSet uses;
        utils::LiveSet defs;

        for (const auto& instruction : cfg_.block(block)->get_instructions())
        {
            utils::collect_uses_and_defs(instruction, memory_, uses, defs);
            add_block_uses_before_defs(uses, block_use, block_def);
            add_block_defs(defs, block_def);
        }
    }

    void init_states()
    {
        live_in_.assign(cfg_.size(), utils::CompactLiveSet(index_));
        live_out_.assign(cfg_.size(), utils::CompactLiveSet(index_));
    }

    void solve()
    {
        LOG(LSL_DEBUG, me() << info() << "Solving data-flow");

        if (cfg_.empty())
        {
            LOG(LSL_DEBUG, me() << info() << "Skipping solve: empty CFG");
            return;
        }

        std::queue<std::size_t> worklist;
        std::vector<bool>       in_worklist(cfg_.size(), false);

        enqueue_all_blocks(worklist, in_worklist);

        std::size_t iterations = 0;

        while (!worklist.empty())
        {
            ++iterations;
            process_next_block(worklist, in_worklist);
        }

        LOG(LSL_DEBUG, me() << info() << "Solved data-flow: iterations=" << iterations);
    }

    void enqueue_all_blocks(std::queue<std::size_t>& worklist, std::vector<bool>& in_worklist) const
    {
        struct Frame
        {
            std::size_t block;
            std::size_t next_successor;
        };
        std::vector<Frame> stack;
        stack.reserve(cfg_.size());

        const auto visit = [&](std::size_t root)
        {
            if (in_worklist[root])
            {
                return;
            }

            // No blocks are processed during initialization, so this also marks
            // discovered blocks, including ancestors in a cycle.
            in_worklist[root] = true;
            stack.push_back({root, 0});
            while (!stack.empty())
            {
                auto& frame = stack.back();
                const auto& successors = cfg_.successors(frame.block);
                if (frame.next_successor < successors.size())
                {
                    const auto successor = successors[frame.next_successor++];
                    if (!in_worklist[successor])
                    {
                        in_worklist[successor] = true;
                        stack.push_back({successor, 0});
                    }
                }
                else
                {
                    worklist.push(frame.block);
                    stack.pop_back();
                }
            }
        };

        visit(cfg_.entry());
        // Disconnected components and closed unreachable SCCs need the same
        // fixed point and instruction metadata as entry-reachable blocks.
        for (std::size_t block = 0; block < cfg_.size(); ++block)
        {
            visit(block);
        }
    }

    void process_next_block(std::queue<std::size_t>& worklist, std::vector<bool>& in_worklist)
    {
        const auto block = pop_worklist(worklist, in_worklist);

        auto new_out = compute_live_out(block);
        auto new_in  = compute_live_in(block, new_out);

        update_state_if_changed(block, std::move(new_in), std::move(new_out), worklist,
                                in_worklist);
    }

    utils::CompactLiveSet compute_live_out(std::size_t block) const
    {
        utils::CompactLiveSet live_out(index_);

        for (const auto succ : cfg_.successors(block))
        {
            add_successor_live_in(succ, live_out);
        }

        return live_out;
    }

    void add_successor_live_in(std::size_t succ, utils::CompactLiveSet& live_out) const
    {
        live_out.union_with(live_in_[succ]);
    }

    utils::CompactLiveSet compute_live_in(std::size_t block,
                                          const utils::CompactLiveSet& live_out) const
    {
        auto live_in = live_out;

        remove_block_defs(block, live_in);
        add_block_uses(block, live_in);

        return live_in;
    }

    void remove_block_defs(std::size_t block, utils::CompactLiveSet& live_in) const
    {
        live_in.subtract(block_def_[block]);
    }

    void add_block_uses(std::size_t block, utils::CompactLiveSet& live_in) const
    {
        live_in.union_with(block_use_[block]);
    }

    void update_state_if_changed(std::size_t block, utils::CompactLiveSet new_in,
                                 utils::CompactLiveSet new_out,
                                 std::queue<std::size_t>& worklist, std::vector<bool>& in_worklist)
    {
        if (new_out == live_out_[block] && new_in == live_in_[block])
        {
            return;
        }

        live_out_[block] = std::move(new_out);
        live_in_[block]  = std::move(new_in);

        enqueue_predecessors(block, worklist, in_worklist);
    }

    void enqueue_predecessors(std::size_t block, std::queue<std::size_t>& worklist,
                              std::vector<bool>& in_worklist) const
    {
        for (const auto pred : cfg_.predecessors(block))
        {
            if (in_worklist[pred])
            {
                continue;
            }

            worklist.push(pred);
            in_worklist[pred] = true;
        }
    }

    void materialize()
    {
        LOG(LSL_DEBUG, me() << info() << "Materializing metadata");

        for (std::size_t block = 0; block < cfg_.size(); ++block)
        {
            materialize_block(block);
        }

        LOG(LSL_DEBUG, me() << info() << "Materialized metadata");
    }

    void materialize_block(std::size_t block)
    {
        auto bb_meta      = std::make_unique<metadata::liveness::BasicBlockMeta>();
        bb_meta->live_out = live_out_[block];
        bb_meta->removable_instructions.clear();

        compute_removable_instructions(block, *bb_meta);

        cfg_.block(block)->get_metadata().set(std::move(bb_meta));
    }

    void compute_removable_instructions(std::size_t                         block,
                                        metadata::liveness::BasicBlockMeta& bb_meta) const
    {
        utils::CompactLiveSet live = bb_meta.live_out;

        const auto& instructions = cfg_.block(block)->get_instructions();

        for (auto it = instructions.rbegin(); it != instructions.rend(); ++it)
        {
            update_removable_instruction_set(*it, memory_, live, bb_meta);
        }
    }

  private:
    program::FunctionIR_sptr      function_;
    utils::view::FlattenedCFGView cfg_;
    utils::LiveSet                memory_;

    std::shared_ptr<const utils::LiveOperandIndex> index_;

    std::vector<utils::CompactLiveSet> block_use_;
    std::vector<utils::CompactLiveSet> block_def_;
    std::vector<utils::CompactLiveSet> live_in_;
    std::vector<utils::CompactLiveSet> live_out_;
};

class Impl
{
  public:
    explicit Impl(program::ProgramIR_sptr sala_ir) : sala_ir_{std::move(sala_ir)}
    {
        ASSUMPTION(sala_ir_ != nullptr);
        run();
    }

  private:
    void run()
    {
        LOG(LSL_DEBUG, me() << "Running function contexts");

        for (const auto& function : sala_ir_->get_functions())
        {
            ASSUMPTION(function != nullptr);
            FunctionContext(function).run();
        }

        LOG(LSL_DEBUG, me() << "Done function contexts");
    }

  private:
    program::ProgramIR_sptr sala_ir_;
};

} // namespace

void LivenessAnalysis::run(program::ProgramIR_sptr sala_ir)
{
    LOG(LSL_INFO, me() << "Running");
    {
        TMPROF_BLOCK()
        const auto trigger = Impl(std::move(sala_ir));
    }
    LOG(LSL_INFO, me() << "Done");
}

} // namespace optimizer::passes
