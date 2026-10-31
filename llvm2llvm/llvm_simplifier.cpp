#include <llvm2llvm/llvm_simplifier.hpp>
#include <llvmutl/llvm_utils.hpp>
#include <utility/timeprof.hpp>
#include <utility/assumptions.hpp>
#include <utility/invariants.hpp>
#include <utility/development.hpp>
#include <utility/config.hpp>
#if COMPILER() == COMPILER_VC()
#    pragma warning(push)
#    pragma warning(disable : 4624 4996 4146 4800 4996 4005 4355 4244 4267)
#endif
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Value.h>
#include <llvm/IR/GlobalValue.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/ReplaceConstant.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/PassPlugin.h>
#include <llvm/Pass.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/Alignment.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_os_ostream.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Transforms/Utils.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/DebugInfo/DIContext.h>
#if COMPILER() == COMPILER_VC()
#    pragma warning(pop)
#endif
#include <vector>
#include <memory>
#include <iostream>
#include <fstream>


struct InstructionAndConstantExpr
{
    llvm::Instruction* instruction;
    llvm::ConstantExpr* constant_expr;
};


static InstructionAndConstantExpr get_first_constant_expr(llvm::Instruction* const llvm_instruction)
{
    for (unsigned int i = 0; i < llvm_instruction->getNumOperands(); ++i)
        if (auto const constant_expr = llvm::dyn_cast<llvm::ConstantExpr>(llvm_instruction->getOperand(i)))
            return { llvm_instruction, constant_expr };
    return { llvm_instruction, nullptr };
}


static llvm::Instruction* eliminate_phi_node_constant_expr(llvm::PHINode* const phi_node, llvm::ConstantExpr* const expression)
{
    unsigned int i;
    for (i = 0; phi_node->getIncomingValue(i) != expression; )
    {
        ++i;
        ASSUMPTION(i < phi_node->getNumIncomingValues());
    }
    auto const basic_block = phi_node->getIncomingBlock(i);

    auto const new_instruction = llvm_constant_expr_to_instruction(expression, basic_block->getTerminator());
    for ( ; i < phi_node->getNumIncomingValues(); ++i)
        if (phi_node->getIncomingBlock(i) == basic_block)
            phi_node->setIncomingValue(i, new_instruction);

    return new_instruction;
}


static void eliminate_const_expressions(llvm::Module* const llvm_module)
{
    for (auto it_function = llvm_module->begin(); it_function != llvm_module->end(); ++it_function)
    {
        std::vector<InstructionAndConstantExpr> constant_expressions;
        for (auto it_block = it_function->begin(); it_block != it_function->end(); ++it_block)
            for (auto it_instruction = it_block->begin(); it_instruction != it_block->end(); ++it_instruction)
            {
                auto const constant_expr = get_first_constant_expr(&*it_instruction);
                if (constant_expr.constant_expr != nullptr)
                    constant_expressions.push_back(constant_expr);
            }
        while (!constant_expressions.empty())
        {
            auto expression = constant_expressions.back();
            constant_expressions.pop_back();

            llvm::Instruction* new_llvm_instruction;
            if (auto const phi_node = llvm::dyn_cast<llvm::PHINode>(expression.instruction))
                new_llvm_instruction = eliminate_phi_node_constant_expr(phi_node, expression.constant_expr);
            else
            {
                new_llvm_instruction = llvm_constant_expr_to_instruction(expression.constant_expr, expression.instruction);
                expression.instruction->replaceUsesOfWith(expression.constant_expr, new_llvm_instruction);
            }

            expression = get_first_constant_expr(expression.instruction);
            if (expression.constant_expr != nullptr)
                constant_expressions.push_back(expression);

            expression = get_first_constant_expr(new_llvm_instruction);
            if (expression.constant_expr != nullptr)
                constant_expressions.push_back(expression);
        }
    }
}


static void eliminate_switch_instructions(llvm::Module* const llvm_module)
{
    auto manager = std::make_unique<llvm::legacy::FunctionPassManager>(llvm_module);
    manager->add(llvm::createLowerSwitchPass());
    for (auto it_function = llvm_module->begin(); it_function != llvm_module->end(); ++it_function)
        if (!it_function->isDeclaration())
            manager->run(*it_function);
}


static void eliminate_select_instruction(llvm::SelectInst* const llvm_select_instr)
{
    llvm::BasicBlock* const original_block = llvm_select_instr->getParent();
    llvm::BasicBlock* const end_block = original_block->splitBasicBlock(llvm_select_instr);

    llvm::BasicBlock* const true_block = llvm::BasicBlock::Create(
        original_block->getParent()->getContext(),
        "",
        original_block->getParent(),
        end_block
        );
    llvm::BasicBlock* const false_block = llvm::BasicBlock::Create(
        original_block->getParent()->getContext(),
        "",
        original_block->getParent(),
        end_block
        );

    if (original_block->hasName())
    {
        end_block->setName(original_block->getName() + ".SelectEnd");
        true_block->setName(original_block->getName() + ".SelectTrue");
        false_block->setName(original_block->getName() + ".SelectEnd");
    }

    original_block->getTerminator()->eraseFromParent();
    llvm::BranchInst::Create(
        true_block,
        false_block,
        llvm_select_instr->getCondition(),
        original_block
        )->setDebugLoc(llvm_select_instr->getDebugLoc());

    llvm::BranchInst::Create(end_block, true_block)->setDebugLoc(llvm_select_instr->getDebugLoc());
    llvm::BranchInst::Create(end_block, false_block)->setDebugLoc(llvm_select_instr->getDebugLoc());

    llvm::PHINode* const phi = llvm::PHINode::Create(
        llvm_select_instr->getOperand(1)->getType(),
        llvm_select_instr->getNumOperands(),
        "",
        llvm_select_instr
        );
    phi->addIncoming(llvm_select_instr->getOperand(1), true_block);
    phi->addIncoming(llvm_select_instr->getOperand(2), false_block);
    if (llvm_select_instr->hasName())
        phi->setName(llvm_select_instr->getName() + ".PHINode");
    phi->setDebugLoc(llvm_select_instr->getDebugLoc());

    llvm_select_instr->replaceAllUsesWith(phi);
    llvm_select_instr->eraseFromParent();
}


static void eliminate_select_instructions(llvm::Module* const llvm_module)
{
    for (auto it_function = llvm_module->begin(); it_function != llvm_module->end(); ++it_function)
    {
        std::vector<llvm::SelectInst*> selects;
        for (auto it_block = it_function->begin(); it_block != it_function->end(); ++it_block)
            for (auto it_instruction = it_block->begin(); it_instruction != it_block->end(); ++it_instruction)
                if (auto const select_instr = llvm::dyn_cast<llvm::SelectInst>(&*it_instruction))
                    selects.push_back(select_instr);
        for (auto select_instr : selects)
            eliminate_select_instruction(select_instr);
    }
}


static bool is_native_integer_width(unsigned const width)
{
    return width == 8 || width == 16 || width == 32 || width == 64;
}


// Rebuild only the small, single-use expression emitted for a bitfield assignment.
// In particular, do not introduce Sala conversions from i40/i48 to native integers.
static bool can_widen_bitfield_value(
    llvm::Value* const value, std::vector<llvm::Instruction*>& dead_casts, unsigned const depth = 0)
{
    unsigned const width = value->getType()->getIntegerBitWidth();
    if (is_native_integer_width(width) || llvm::isa<llvm::ConstantInt>(value))
        return true;
    auto const instruction = llvm::dyn_cast<llvm::Instruction>(value);
    if (depth == 8 || instruction == nullptr ||
        instruction->hasPoisonGeneratingFlagsOrMetadata())
        return false;
    if (!instruction->hasOneUse())
    {
        unsigned live_uses = 0;
        for (auto const user : instruction->users())
        {
            auto const cast = llvm::dyn_cast<llvm::CastInst>(user);
            // Clang leaves an unused assignment-result cast even in void setters.
            if (cast != nullptr && llvm::isInstructionTriviallyDead(cast))
                dead_casts.push_back(cast);
            else
                ++live_uses;
        }
        if (live_uses != 1)
            return false;
    }
    switch (instruction->getOpcode())
    {
    case llvm::Instruction::Trunc:
    case llvm::Instruction::ZExt:
        return is_native_integer_width(instruction->getOperand(0)->getType()->getIntegerBitWidth());
    case llvm::Instruction::And:
        return can_widen_bitfield_value(instruction->getOperand(0), dead_casts, depth + 1) &&
               can_widen_bitfield_value(instruction->getOperand(1), dead_casts, depth + 1);
    case llvm::Instruction::Shl:
    {
        auto const shift = llvm::dyn_cast<llvm::ConstantInt>(instruction->getOperand(1));
        return shift != nullptr && shift->getValue().ult(width) &&
               can_widen_bitfield_value(instruction->getOperand(0), dead_casts, depth + 1);
    }
    default:
        return false;
    }
}


static llvm::Value* widen_bitfield_value(
    llvm::Value* const value, llvm::IntegerType* const type, llvm::IRBuilder<>& builder)
{
    if (auto const constant = llvm::dyn_cast<llvm::ConstantInt>(value))
        return llvm::ConstantInt::get(type, constant->getValue().zextOrTrunc(type->getBitWidth()));
    unsigned const width = value->getType()->getIntegerBitWidth();
    if (is_native_integer_width(width))
        return builder.CreateZExtOrTrunc(value, type);
    auto const instruction = llvm::cast<llvm::Instruction>(value);
    auto const left = widen_bitfield_value(instruction->getOperand(0), type, builder);
    llvm::Value* result = left;
    switch (instruction->getOpcode())
    {
    case llvm::Instruction::ZExt:
        return left;
    case llvm::Instruction::And:
        return builder.CreateAnd(left, widen_bitfield_value(instruction->getOperand(1), type, builder));
    case llvm::Instruction::Shl:
        result = builder.CreateShl(left, widen_bitfield_value(instruction->getOperand(1), type, builder));
        break;
    default:
        break; // The checked truncation needs only the mask below.
    }
    return builder.CreateAnd(result, llvm::APInt::getLowBitsSet(type->getBitWidth(), width));
}


static bool narrow_masked_store(llvm::StoreInst* const store, llvm::DataLayout const& layout)
{
    if (!store->isSimple())
        return false;
    auto const merge = llvm::dyn_cast<llvm::BinaryOperator>(store->getValueOperand());
    if (merge == nullptr || merge->getOpcode() != llvm::Instruction::Or ||
        !merge->hasOneUse() || !merge->getType()->isIntegerTy())
        return false;
    unsigned const width = merge->getType()->getIntegerBitWidth();
    if (width > 64 || width % 8 != 0 || layout.getTypeStoreSize(merge->getType()) != width / 8)
        return false;

    for (unsigned side = 0; side != 2; ++side)
    {
        auto const preserved = llvm::dyn_cast<llvm::BinaryOperator>(merge->getOperand(side));
        if (preserved == nullptr || preserved->getOpcode() != llvm::Instruction::And ||
            !preserved->hasOneUse())
            continue;
        auto load = llvm::dyn_cast<llvm::LoadInst>(preserved->getOperand(0));
        auto mask = llvm::dyn_cast<llvm::ConstantInt>(preserved->getOperand(1));
        if (load == nullptr || mask == nullptr)
        {
            load = llvm::dyn_cast<llvm::LoadInst>(preserved->getOperand(1));
            mask = llvm::dyn_cast<llvm::ConstantInt>(preserved->getOperand(0));
        }
        if (load == nullptr || mask == nullptr || !load->isSimple() || !load->hasOneUse() ||
            load->getPointerOperand() != store->getPointerOperand() ||
            load->getParent() != store->getParent())
            continue;

        unsigned first_bit, bit_count;
        if (mask->isZero() || !(~mask->getValue()).isShiftedMask(first_bit, bit_count) ||
            first_bit % 8 != 0 || bit_count % 8 != 0)
            continue;
        auto const inserted = merge->getOperand(1 - side);
        std::vector<llvm::Instruction*> dead_casts;
        if (!can_widen_bitfield_value(inserted, dead_casts) ||
            (llvm::computeKnownBits(inserted, layout).Zero & mask->getValue()) != mask->getValue())
            continue;

        // No alias analysis is needed: reject every intervening memory access,
        // call or observable effect, even one that might in fact be independent.
        auto next = load->getNextNode();
        for (; next != nullptr && next != store; next = next->getNextNode())
        {
            if (llvm::isa<llvm::DbgInfoIntrinsic>(next))
                continue;
            if (next->mayReadOrWriteMemory() || next->mayHaveSideEffects() || llvm::isa<llvm::CallBase>(next))
                break;
        }
        if (next != store)
            continue;
        for (auto const cast : dead_casts)
            cast->eraseFromParent();

        unsigned native_width = 8;
        while (native_width < width)
            native_width *= 2;
        llvm::IRBuilder<> builder(store);
        builder.SetCurrentDebugLocation(store->getDebugLoc());
        auto const native_type = builder.getIntNTy(native_width);
        auto const value = widen_bitfield_value(inserted, native_type, builder);
        unsigned const byte_count = bit_count / 8;
        unsigned const first_byte = layout.isLittleEndian()
            ? first_bit / 8 : (width - first_bit - bit_count) / 8;
        // Use only native 1/2/4/8-byte stores; a five-byte owner is a 4+1 split.
        for (unsigned done = 0; done != byte_count;)
        {
            unsigned chunk = 8;
            while (chunk > byte_count - done)
                chunk /= 2;
            unsigned const shift = layout.isLittleEndian()
                ? first_bit + done * 8 : first_bit + (byte_count - done - chunk) * 8;
            auto const part = builder.CreateTrunc(
                shift == 0 ? value : builder.CreateLShr(value, shift), builder.getIntNTy(chunk * 8));
            unsigned const offset = first_byte + done;
            auto const address = offset == 0 ? store->getPointerOperand() : builder.CreateGEP(
                builder.getInt8Ty(), store->getPointerOperand(),
                llvm::ConstantInt::get(layout.getIndexType(store->getPointerOperand()->getType()), offset));
            builder.CreateAlignedStore(part, address, llvm::commonAlignment(store->getAlign(), offset));
            done += chunk;
        }
        store->eraseFromParent();
        llvm::RecursivelyDeleteTriviallyDeadInstructions(merge);
        return true;
    }
    return false;
}


static void eliminate_byte_aligned_bitfield_loads(llvm::Module* const llvm_module)
{
    for (auto& function : *llvm_module)
    {
        std::vector<llvm::StoreInst*> stores;
        for (auto& block : function)
            for (auto& instruction : block)
                if (auto const store = llvm::dyn_cast<llvm::StoreInst>(&instruction))
                    stores.push_back(store);
        for (auto const store : stores)
            narrow_masked_store(store, llvm_module->getDataLayout());
    }
}


static void discard_unused_function_results(llvm::Module* const llvm_module)
{
    for (auto& function : *llvm_module)
    {
        if (function.isDeclaration() || function.getReturnType()->isVoidTy() || function.use_empty())
            continue;

        bool all_callers_discard_result = true;
        for (auto const* user : function.users())
        {
            auto const* call = llvm::dyn_cast<llvm::CallInst>(user);
            if (call == nullptr || call->getCalledFunction() != &function || !call->use_empty())
            {
                all_callers_discard_result = false;
                break;
            }
        }

        if (!all_callers_discard_result)
            continue;

        for (auto& block : function)
        {
            auto* ret = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator());
            if (ret == nullptr || ret->getReturnValue() == nullptr)
                continue;

            auto* value = ret->getReturnValue();
            ret->setOperand(0, llvm::UndefValue::get(value->getType()));
            llvm::RecursivelyDeleteTriviallyDeadInstructions(value);
        }
    }
}

void simplify_llvm_file(std::filesystem::path const& src_llvm_file_pathname, std::filesystem::path const& dst_llvm_file_pathname)
{
    TMPROF_BLOCK();

    llvm::SMDiagnostic D;
    llvm::LLVMContext C;
    std::unique_ptr<llvm::Module> llvm_module;
    {

        llvm_module = llvm::parseIRFile(src_llvm_file_pathname.string(), D, C);
        if (llvm_module == nullptr)
        {
            llvm::raw_os_ostream ros(std::cout);
            D.print(src_llvm_file_pathname.filename().string().c_str(), ros, false);
            ros.flush();
            return;
        }
    }

    eliminate_switch_instructions(llvm_module.get());
    eliminate_const_expressions(llvm_module.get());
    eliminate_select_instructions(llvm_module.get());
    eliminate_byte_aligned_bitfield_loads(llvm_module.get());
    discard_unused_function_results(llvm_module.get());

    {
        std::ofstream ostr(dst_llvm_file_pathname.string().c_str(), std::ios::binary);
        llvm::raw_os_ostream ros(ostr);
        llvm_module->print(ros, 0);
        ros.flush();
    }
}
