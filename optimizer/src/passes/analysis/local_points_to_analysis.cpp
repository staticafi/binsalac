#include <optimizer/passes/analysis/local_points_to_analysis.hpp>

#include <optimizer/metadata/points_to.hpp>
#include <optimizer/metadata/translation.hpp>
#include <optimizer/pipeline/pass_names.hpp>
#include <optimizer/programIR/basic_block_ir.hpp>
#include <optimizer/programIR/constant_ir.hpp>
#include <optimizer/programIR/function_ir.hpp>
#include <optimizer/programIR/instruction_ir.hpp>
#include <optimizer/programIR/program_ir.hpp>
#include <optimizer/programIR/variable_ir.hpp>
#include <optimizer/query/translation_query.hpp>
#include <optimizer/utils/points_to/import.hpp>
#include <optimizer/utils/view/flattened_cfg_view.hpp>

#include <utility/assumptions.hpp>
#include <utility/log.hpp>
#include <utility/timeprof.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <queue>
#include <sstream>
#include <vector>

namespace optimizer::passes
{
namespace abstract_nodes = utils::abstract_nodes;
using utils::MayAnalysisState;
using utils::MayState;
using utils::Object;
using utils::objectId;

namespace
{
// Free functions

std::string me()
{
    std::ostringstream oss;
    oss << pipeline::names::local_points_to;
    oss << ": ";
    return oss.str();
}

void merge_optional_function_export(std::optional<MayAnalysisState>& target,
                                    MayAnalysisState                 source)
{
    if (!target.has_value())
    {
        target = std::move(source);
        return;
    }

    utils::state_join_cfg(target.value(), source);
}

bool update_global_state_if_needed(MayAnalysisState&               current_global_state,
                                   std::optional<MayAnalysisState> next_global_state)
{
    if (!next_global_state.has_value())
    {
        return true;
    }

    MayAnalysisState joined = current_global_state;
    utils::state_join_cfg(joined, next_global_state.value());
    const bool fixpoint_reached = joined == current_global_state;

    if (!fixpoint_reached)
    {
        current_global_state = std::move(joined);
    }

    return fixpoint_reached;
}

// Class definitions

class FunctionContext
{
  public:
    FunctionContext(std::size_t function_id, program::FunctionIR_sptr function, objectId id_start)
        : function_id_{function_id}, function_{std::move(function)}, cfg_{function_},
          id_start_{id_start}
    {
        ASSUMPTION(function_ != nullptr);
        ASSUMPTION(!function_->get_initializer_flag());
        init_data();
    }

    void run(MayAnalysisState global_may_seed)
    {
        LOG(LSL_DEBUG, me() << info() << "Running function context");

        global_may_seed_ = std::move(global_may_seed);
        solve();

        LOG(LSL_DEBUG, me() << info() << "Done function context");
    }

    void materialize()
    {
        LOG(LSL_DEBUG, me() << info() << "Materializing metadata");

        metadata_states_ = std::make_shared<utils::BasicBlockMayStateStore>();

        for (std::size_t block = 0; block < cfg_.size(); ++block)
        {
            MayAnalysisState may_in{};
            build_in_state(block, may_in);
            attach_block_points_to_metadata(block, std::move(may_in));
        }

        attach_function_points_to_metadata();

        LOG(LSL_DEBUG, me() << info() << "Materialized metadata");
    }

    std::optional<MayAnalysisState> get_after_global_states() const
    {
        std::optional<MayAnalysisState> result;

        for (const auto exit_block : cfg_.exit_blocks())
        {
            if (!is_solved_reachable_block(exit_block))
            {
                continue;
            }

            auto exported_exit = export_exit_block_to_global_state(exit_block);
            merge_optional_exit_export(result, std::move(exported_exit));
        }

        return result;
    }

  private:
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

        load_global_data();
        init_states();
        init_local_objects();

        LOG(LSL_DEBUG, me() << info() << "Initialized data: blocks=" << cfg_.size()
                            << ", local_objects=" << local_objects_.size()
                            << ", assumed_ptr_params=" << assumed_ptr_params_.size());
    }

    void load_global_data()
    {
        auto& program_metadata =
                function_->get_program()->get_metadata().get<metadata::points_to::ProgramMeta>();

        global_objects_ = &program_metadata.global_objects;
    }

    void init_states()
    {
        out_may_.resize(cfg_.size());
        in_may_scratch_.clear();
    }

    void init_local_objects()
    {
        objectId id = id_start_;

        for (const auto& parameter : function_->get_parameters())
        {
            register_local_object(parameter, id, utils::RegionTag::Parameter);
            assumed_ptr_params_.insert(assumed_ptr_params_.end(), id);
            ++id;
        }

        for (const auto& local : function_->get_local_variables())
        {
            register_local_object(local, id, utils::RegionTag::Local);
            ++id;
        }

        last_local_id_ = id - 1;
    }

    void register_local_object(const program::VariableIR_sptr& variable, objectId id,
                               utils::RegionTag region)
    {
        local_objects_.emplace_hint(local_objects_.end(), id, Object{id, region});

        auto points_to_meta = std::make_unique<metadata::points_to::VariableMeta>();
        points_to_meta->id  = id;
        variable->get_metadata().set(std::move(points_to_meta));
    }

    bool is_solved_reachable_block(std::size_t block) const
    {
        return cfg_.reachable(block) && out_may_[block] != nullptr;
    }

    void solve()
    {
        LOG(LSL_DEBUG, me() << info() << "Solving data-flow");

        TMPROF_BLOCK()
        if (cfg_.empty())
        {
            LOG(LSL_DEBUG, me() << info() << "Skipping solve: empty CFG");
            return;
        }

        reset_solver_state();

        std::queue<std::size_t> worklist;
        std::vector<bool>       in_worklist(cfg_.size(), false);
        enqueue_entry(worklist, in_worklist);

        std::size_t iterations = 0;

        while (!worklist.empty())
        {
            ++iterations;
            const auto block = pop_worklist(worklist, in_worklist);
            solve_block(block, worklist, in_worklist);
        }

        LOG(LSL_DEBUG, me() << info() << "Solved data-flow: iterations=" << iterations);
    }

    void reset_solver_state() { std::fill(out_may_.begin(), out_may_.end(), nullptr); }

    void enqueue_entry(std::queue<std::size_t>& worklist, std::vector<bool>& in_worklist) const
    {
        worklist.push(cfg_.entry());
        in_worklist[cfg_.entry()] = true;
    }

    std::size_t pop_worklist(std::queue<std::size_t>& worklist,
                             std::vector<bool>&       in_worklist) const
    {
        const auto block = worklist.front();
        worklist.pop();
        in_worklist[block] = false;
        return block;
    }

    void solve_block(std::size_t block, std::queue<std::size_t>& worklist,
                     std::vector<bool>& in_worklist)
    {
        auto& may = in_may_scratch_;
        build_in_state(block, may);
        apply_block_transfers(block, may);

        if (block_out_changed(block, may))
        {
            commit_block_out_state(block, may);
            enqueue_successors(block, worklist, in_worklist);
        }
    }

    bool block_out_changed(std::size_t block, const MayAnalysisState& may) const
    {
        const auto& snapshot = out_may_[block];
        return !snapshot || *snapshot != may;
    }

    void build_in_state(std::size_t block, MayAnalysisState& may_in) const
    {
        bool initialized = false;
        initialize_entry_seed_if_needed(block, may_in, initialized);
        merge_available_predecessors(block, may_in, initialized);

        if (!initialized)
        {
            may_in.clear();
        }
    }

    void initialize_entry_seed_if_needed(std::size_t block, MayAnalysisState& may_in,
                                         bool& initialized) const
    {
        if (block != cfg_.entry())
        {
            return;
        }

        build_entry_seed_state(may_in);
        initialized = true;
    }

    void build_entry_seed_state(MayAnalysisState& may_in) const
    {
        may_in = global_may_seed_;
        if (may_in.poisoned)
        {
            return;
        }

        for (const auto param : assumed_ptr_params_)
        {
            may_in.may.insert_or_assign(
                    param, utils::make_singleton(abstract_nodes::OUT_OF_LOCAL_SCOPE, false));
            may_in.unique.erase(param);
        }
    }

    void merge_available_predecessors(std::size_t block, MayAnalysisState& may_in,
                                      bool& initialized) const
    {
        for (const auto pred : cfg_.predecessors(block))
        {
            if (const auto& snapshot = out_may_[pred])
            {
                merge_state(may_in, *snapshot, initialized);
            }
        }
    }

    void apply_block_transfers(std::size_t block, MayAnalysisState& may)
    {
        std::size_t instruction_id = 0;

        for (const auto& instruction : cfg_.block(block)->get_instructions())
        {
            apply_instruction_transfer(block, instruction_id, instruction, may);
            ++instruction_id;

            if (may.poisoned)
            {
                return;
            }
        }
    }

    void apply_instruction_transfer(std::size_t block, std::size_t instruction_id,
                                    const program::InstructionIR_sptr& instruction,
                                    MayAnalysisState&                  may)
    {
        const auto relevant_ops_size = fill_operands_id(instruction);
        ASSUMPTION(operands_id_scratch_.size() >= relevant_ops_size);

        utils::MayTransferContextBundle context{
                .pp             = {.function = function_id_, .bb = block, .instr = instruction_id},
                .opcode         = instruction->get_opcode(),
                .state          = may,
                .global_objects = *global_objects_,
                .local_objects  = local_objects_,
                .operands_id    = operands_id_scratch_,
                .operands_count = relevant_ops_size,
                .last_local_id  = last_local_id_,
        };

        utils::apply_transfer_may(context);
    }

    void commit_block_out_state(std::size_t block, MayAnalysisState& may)
    {
        // A successor keeps its snapshot even if the predecessor is solved again.
        for (const auto pred : cfg_.predecessors(block))
        {
            const auto& snapshot = out_may_[pred];
            if (snapshot && *snapshot == may)
            {
                out_may_[block] = snapshot;
                return;
            }
        }

        out_may_[block] = std::make_shared<const MayAnalysisState>(std::move(may));
    }

    void enqueue_successors(std::size_t block, std::queue<std::size_t>& worklist,
                            std::vector<bool>& in_worklist) const
    {
        for (const auto succ : cfg_.successors(block))
        {
            if (in_worklist[succ])
            {
                continue;
            }

            worklist.push(succ);
            in_worklist[succ] = true;
        }
    }

    void attach_block_points_to_metadata(std::size_t block, MayAnalysisState may_in)
    {
        auto bb_points_to_meta       = std::make_unique<metadata::points_to::BasicBlockMeta>();
        bb_points_to_meta->may_in_id = metadata_states_->intern(std::move(may_in));
        cfg_.block(block)->get_metadata().set(std::move(bb_points_to_meta));
    }

    void attach_function_points_to_metadata()
    {
        auto function_meta                = std::make_unique<metadata::points_to::FunctionMeta>();
        function_meta->local_objects      = std::move(local_objects_);
        function_meta->bb_may_state_store = metadata_states_;
        function_->get_metadata().set(std::move(function_meta));
    }

    MayAnalysisState export_exit_block_to_global_state(std::size_t exit_block) const
    {
        MayAnalysisState exported{};
        const auto& out_may = *out_may_[exit_block];

        if (out_may.poisoned)
        {
            utils::poison_may_state(exported);
            return exported;
        }

        for (const auto& [object_id, _] : *global_objects_)
        {
            export_global_object_state_cell(object_id, out_may, exported);
            if (exported.poisoned)
            {
                return exported;
            }
        }

        export_global_object_state_cell(abstract_nodes::HEAP, out_may, exported);
        return exported;
    }

    void export_global_object_state_cell(objectId object_id, const MayAnalysisState& local_out_may,
                                         MayAnalysisState& exported_may) const
    {
        if (local_out_may.poisoned)
        {
            utils::poison_may_state(exported_may);
            return;
        }

        const auto object_iter = local_out_may.may.find(object_id);
        if (object_iter != local_out_may.may.end())
        {
            auto projected = project_may_value_to_global_scope(object_iter->second);
            if (!projected.empty())
            {
                exported_may.may.insert_or_assign(object_id, std::move(projected));
            }
        }

        const auto unique_iter = local_out_may.unique.find(object_id);
        if (unique_iter != local_out_may.unique.end())
        {
            if (auto projected_unique = project_unique_value_to_global_scope(unique_iter->second);
                projected_unique.has_value())
            {
                exported_may.unique.insert_or_assign(object_id, projected_unique.value());
            }
        }
    }

    utils::MayValue project_may_value_to_global_scope(const utils::MayValue& value) const
    {
        if (value.is_top)
        {
            return utils::MayValue::top();
        }

        utils::MayValue projected{};

        for (const auto& target : value)
        {
            if (is_globally_visible_target(*global_objects_, target.id))
            {
                projected.insert(target);
            }
            else
            {
                projected.insert(utils::Target{abstract_nodes::OUT_OF_GLOBAL_SCOPE, false});
            }
        }

        return projected;
    }

    std::optional<utils::Target>
    project_unique_value_to_global_scope(const utils::Target& target) const
    {
        if (!target.offset_flag && global_objects_->contains(target.id))
        {
            return target;
        }

        return std::nullopt;
    }

    static void merge_optional_exit_export(std::optional<MayAnalysisState>& target,
                                           MayAnalysisState                 source)
    {
        if (!target.has_value())
        {
            target = std::move(source);
            return;
        }

        utils::state_join_cfg(target.value(), source);
    }

    std::size_t fill_operands_id(const program::InstructionIR_sptr& instruction)
    {
        const auto relevant_ops_count = utils::get_relevant_operands_count(*instruction);
        operands_id_scratch_.clear();
        operands_id_scratch_.reserve(relevant_ops_count);

        for (std::size_t index = 0; index < relevant_ops_count; ++index)
        {
            operands_id_scratch_.push_back(get_operand_id(instruction, index));
        }

        return relevant_ops_count;
    }

    objectId get_operand_id(const program::InstructionIR_sptr& instruction,
                            std::size_t                        position) const
    {
        const auto operand_raw = instruction->get_operands().at(position);
        if (std::holds_alternative<program::FunctionIR_raw>(operand_raw))
        {
            return abstract_nodes::FUNCTION;
        }

        if (const auto variable_raw = std::get_if<program::VariableIR_raw>(&operand_raw))
        {
            return (*variable_raw)->get_metadata().get<metadata::points_to::VariableMeta>().id;
        }

        if (const auto constant_raw = std::get_if<program::ConstantIR_raw>(&operand_raw))
        {
            return (*constant_raw)->get_metadata().get<metadata::points_to::ConstantMeta>().id;
        }

        ASSUMPTION(false);
    }

  private:
    objectId last_local_id_{0};

    std::size_t                   function_id_{0};
    program::FunctionIR_sptr      function_;
    utils::view::FlattenedCFGView cfg_;
    objectId                      id_start_{0};

    MayAnalysisState global_may_seed_;

    utils::ObjectPool* global_objects_{};
    utils::ObjectPool  local_objects_;

    utils::SparseSet<objectId> assumed_ptr_params_;

    // Null means the block has not yet been solved with the current global seed.
    std::vector<std::shared_ptr<const MayAnalysisState>> out_may_;
    std::shared_ptr<utils::BasicBlockMayStateStore>      metadata_states_;

    MayAnalysisState      in_may_scratch_;
    std::vector<objectId> operands_id_scratch_;
};

class Impl
{
  public:
    explicit Impl(program::ProgramIR_sptr sala_ir) : sala_ir_{std::move(sala_ir)}
    {
        init_function_contexts();
        run_function_contexts();
        materialize();
    }

  private:
    void init_function_contexts()
    {
        LOG(LSL_DEBUG, me() << "Initializing function contexts");

        contexts_.reserve(sala_ir_->get_functions().size());

        const auto& program_meta = sala_ir_->get_metadata().get<metadata::points_to::ProgramMeta>();
        const auto  local_id_start = static_cast<objectId>(program_meta.global_objects.size());

        std::size_t function_id = 0;
        for (const auto& function : sala_ir_->get_functions())
        {
            if (function->get_initializer_flag())
            {
                continue;
            }

            contexts_.emplace_back(function_id++, function, local_id_start);
        }

        LOG(LSL_DEBUG, me() << "Initialized function contexts: count=" << contexts_.size());
    }

    void run_function_contexts()
    {
        LOG(LSL_DEBUG, me() << "Running function contexts");

        TMPROF_BLOCK()
        if (contexts_.empty())
        {
            LOG(LSL_DEBUG, me() << "Skipping function contexts: empty context list");
            return;
        }

        auto& program_meta = sala_ir_->get_metadata().get<metadata::points_to::ProgramMeta>();

        bool        fixpoint_reached = false;
        std::size_t iterations       = 0;

        do
        {
            ++iterations;
            LOG(LSL_DEBUG, me() << "Running global fixpoint iteration " << iterations);

            auto next_global_state = compute_next_global_state(program_meta.may_out);
            fixpoint_reached       = update_global_state_if_needed(program_meta.may_out,
                                                                   std::move(next_global_state));
        } while (!fixpoint_reached);

        LOG(LSL_DEBUG, me() << "Function contexts reached fixpoint: iterations=" << iterations);
    }

    std::optional<MayAnalysisState>
    compute_next_global_state(const MayAnalysisState& current_global_state)
    {
        run_all_contexts(current_global_state);
        return merge_all_context_exports();
    }

    void run_all_contexts(const MayAnalysisState& current_global_state)
    {
        for (auto& context : contexts_)
        {
            context.run(current_global_state);
        }
    }

    std::optional<MayAnalysisState> merge_all_context_exports()
    {
        std::optional<MayAnalysisState> next_global_state;

        for (auto& context : contexts_)
        {
            auto exported = context.get_after_global_states();
            if (!exported.has_value())
            {
                continue;
            }

            merge_optional_function_export(next_global_state, std::move(exported.value()));
        }

        return next_global_state;
    }

    void materialize()
    {
        LOG(LSL_DEBUG, me() << "Materializing function contexts");

        while (!contexts_.empty())
        {
            contexts_.back().materialize();
            contexts_.pop_back();
        }

        LOG(LSL_DEBUG, me() << "Materialized function contexts");
    }

  private:
    program::ProgramIR_sptr      sala_ir_;
    std::vector<FunctionContext> contexts_;
};

} // namespace

void LocalPointsToAnalysis::run(program::ProgramIR_sptr sala_ir)
{
    LOG(LSL_INFO, me() << "Running");
    {
        TMPROF_BLOCK()
        const auto trigger = Impl(std::move(sala_ir));
    }
    LOG(LSL_INFO, me() << "Done");
}

} // namespace optimizer::passes
