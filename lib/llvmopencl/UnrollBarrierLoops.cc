// UnrollBarrierLoops fully unrolls short or requested loops with barriers.
//
// Copyright (c) 2026 PoCL developers
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
// sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.

#include "CompilerWarnings.h"
IGNORE_COMPILER_WARNING("-Wmaybe-uninitialized")
#include <llvm/ADT/Twine.h>
POP_COMPILER_DIAGS
IGNORE_COMPILER_WARNING("-Wunused-parameter")
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/AssumptionCache.h>
#include <llvm/Analysis/CodeMetrics.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/OptimizationRemarkEmitter.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/Analysis/TargetTransformInfo.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/Transforms/Utils/LoopUtils.h>
#include <llvm/Transforms/Utils/UnrollLoop.h>

#include <optional>

#include "Barrier.h"
#include "LLVMUtils.h"
#include "UnrollBarrierLoops.h"
#include "WorkitemHandlerChooser.h"
#include "pocl_llvm_api.h"
POP_COMPILER_DIAGS

#define PASS_NAME "unroll-barrier-loops"
#define PASS_CLASS pocl::UnrollBarrierLoops
#define PASS_DESC "Fully unroll short or requested loops with barriers"

namespace pocl {

using namespace llvm;
using namespace llvm::PatternMatch;

// A loop with a barrier (a b-loop) can't stay inside one work-item loop: its
// body is split into parallel regions that each run for all work-items in
// every iteration. That costs more than the user's barriers. loop-barriers
// adds barriers around the loop control, which then forms regions of its own,
// and phistoallocas turns the loop's phis (the induction variable, a stride or
// a mask) into allocas that are privatized per work-item even though they are
// uniform. Each region then reloads them from a context array, which also
// hides the access pattern from the vectorizer.
//
// Fully unrolling such a loop leaves straight-line regions separated only by
// the user's barriers, with the per-iteration values constant in each copy.
// LLVM's unroller can't do this, as pocl.barrier is noduplicate, and often the
// trip count only became a constant when the stage 1 optimizations folded the
// local or sub-group size. This pass fully unrolls loops that have a constant
// trip count and either carry an unroll request ('#pragma unroll',
// opencl_unroll_hint, or SPIR-V's Unroll loop control) or would be fully
// unrolled by LLVM if not for the barrier and their copies' stack use fits a
// budget. '#pragma nounroll' is honored. A partial request leaves the per-
// iteration values variable, so it is left to LLVM's unroller in stage 2, which
// applies it once the barriers are gone. Loops are only considered when
// innermost to begin with, so an outer loop isn't unrolled after its inner
// loops were.

// LLVM's default -pragma-unroll-threshold
static constexpr unsigned MaxUnrolledSize = 16 * 1024;

static bool isaWorkgroupAlloca(const Value *V) {
  auto *Call = dyn_cast<CallInst>(V);
  if (!Call || !Call->getCalledFunction())
    return false;
  StringRef Name = Call->getCalledFunction()->getName();
  return Name == "__pocl_work_group_alloca" ||
         Name == "__pocl_local_mem_alloca";
}

// Whether each unrolled copy of L recomputes V rather than saving it in a
// context array: the header phis that fold to a constant per copy (a constant
// start and update, like i + 1 or m << 1), and what WorkitemLoops
// rematerializes, the work-item functions and simple index arithmetic on
// them, with its limit on the visited instructions (Nodes).
static bool isRecomputed(const Loop &L, const Value *V, unsigned &Nodes) {
  if (isa<Constant>(V) || isa<Argument>(V))
    return true;
  if (auto *PN = dyn_cast<PHINode>(V))
    return PN->getParent() == L.getHeader() &&
           isa<Constant>(PN->getIncomingValueForBlock(L.getLoopPreheader())) &&
           match(PN->getIncomingValueForBlock(L.getLoopLatch()),
                 m_c_BinOp(m_Specific(PN), m_Constant()));
  if (++Nodes > 10)
    return false;
  if (auto *Call = dyn_cast<CallInst>(V))
    return isCompilerExpandableWIFunctionCall(*Call);
  if (!(isa<GetElementPtrInst>(V) || isa<CastInst>(V) ||
        (isa<BinaryOperator>(V) && V->getType()->isIntegerTy())))
    return false;
  return all_of(cast<Instruction>(V)->operands(),
                [&](const Value *Op) { return isRecomputed(L, Op, Nodes); });
}

// Whether the stack each unrolled copy of L adds for a work-group of WGSize
// work-items stays within Budget. A b-loop shares one set of context arrays
// for the values live across its barriers and one scratch allocation per call
// across the iterations; each copy gets its own.
//
// The estimate is conservative: a value used in another block of the loop
// counts as live across a barrier, as does a header phi whose value from the
// latch is defined outside the latch block or before a barrier in it. It
// assumes that WorkitemLoops rematerializes what isRecomputed accepts.
static bool fitsCopyBudget(const Loop &L,
                           const SmallPtrSetImpl<const Value *> &EphValues,
                           uint64_t WGSize, uint64_t Budget) {
  const DataLayout &DL = L.getHeader()->getModule()->getDataLayout();
  uint64_t Bytes = 0;
  for (BasicBlock *BB : L.blocks()) {
    for (Instruction &I : *BB) {
      // private arrays are privatized too, and their size may be dynamic
      if (isa<AllocaInst>(I))
        return false;
      if (isaWorkgroupAlloca(&I)) {
        // only the work-group scratch has a size per work-item and an extra
        // size
        bool WGAlloca = cast<CallInst>(I).getCalledFunction()->getName() ==
                        "__pocl_work_group_alloca";
        auto *Size = dyn_cast<ConstantInt>(I.getOperand(0));
        auto *Extra =
            WGAlloca ? dyn_cast<ConstantInt>(I.getOperand(2)) : nullptr;
        if (Size == nullptr || (WGAlloca && Extra == nullptr))
          return false;
        Bytes = SaturatingAdd(
            Bytes, WGAlloca
                       ? SaturatingMultiplyAdd(Size->getZExtValue(), WGSize,
                                               Extra->getZExtValue())
                       : Size->getZExtValue());
        continue;
      }
      unsigned Nodes = 0;
      if (I.getType()->isVoidTy() || EphValues.contains(&I) ||
          isRecomputed(L, &I, Nodes))
        continue;
      // phistoallocas demotes the other phis to allocas, which get context
      // arrays. In the copies, a header phi is the previous copy's value from
      // the latch, which may be live across that copy's barriers.
      bool Carried = isa<PHINode>(I) && BB != L.getHeader();
      if (auto *PN = dyn_cast<PHINode>(&I); PN && BB == L.getHeader()) {
        auto *Next = dyn_cast<Instruction>(
            PN->getIncomingValueForBlock(L.getLoopLatch()));
        Instruction *LatchEnd = L.getLoopLatch()->getTerminator();
        Carried = Next != nullptr && L.contains(Next) &&
                  (Next->getParent() != LatchEnd->getParent() ||
                   Barrier::hasBarrierBetween(Next, LatchEnd));
      }
      for (Use &U : I.uses()) {
        auto *UI = cast<Instruction>(U.getUser());
        // the uses after the loop, LCSSA phis included, only need the value
        // of the last copy, and the header phis are counted themselves
        if (!L.contains(UI) ||
            (UI->getParent() == L.getHeader() && isa<PHINode>(UI)))
          continue;
        if (auto *PN = dyn_cast<PHINode>(UI))
          UI = PN->getIncomingBlock(U)->getTerminator();
        if (UI->getParent() != BB || Barrier::hasBarrierBetween(&I, UI)) {
          Carried = true;
          break;
        }
      }
      if (!Carried)
        continue;
      Type *T = I.getType();
      if (!T->isSized() || DL.getTypeAllocSize(T).isScalable())
        return false;
      Bytes = SaturatingMultiplyAdd(
          uint64_t(DL.getTypeAllocSize(T).getFixedValue()), WGSize, Bytes);
    }
  }
  return Bytes <= Budget;
}

// Returns the trip count of L if it should be fully unrolled, or 0.
static unsigned getUnrollCount(Loop &L, ScalarEvolution &SE,
                               const TargetTransformInfo &TTI,
                               AssumptionCache &AC,
                               OptimizationRemarkEmitter &ORE) {
  if (!L.isInnermost() || !L.isLoopSimplifyForm() ||
      L.getExitingBlock() == nullptr || !Barrier::isLoopWithBarrier(L))
    return 0;

  TransformationMode Mode = hasUnrollTransformation(&L);
  if (Mode & TM_Disable)
    return 0;
  bool Forced = Mode == TM_ForcedByUser;

  unsigned TripCount = SE.getSmallConstantTripCount(&L);
  if (TripCount == 0)
    return 0;

  std::optional<int> Count =
      getOptionalIntLoopAttribute(&L, "llvm.loop.unroll.count");
  if (Count && *Count > 0 && unsigned(*Count) < TripCount)
    return 0;

  SmallPtrSet<const Value *, 32> EphValues;
  if (!Forced)
    CodeMetrics::collectEphemeralValues(&L, &AC, EphValues);

  unsigned Size = 0;
  for (BasicBlock *BB : L.blocks()) {
    for (Instruction &I : *BB) {
      // other noduplicate calls aren't ours to duplicate
      if (auto *Call = dyn_cast<CallBase>(&I))
        if (Call->cannotDuplicate() && !isa<Barrier>(Call))
          return 0;
      if (!I.isDebugOrPseudoInst())
        ++Size;
      // UnrollCostEstimator can't size a loop with an invalid cost
      if (!Forced && !EphValues.contains(&I) &&
          !TTI.getInstructionCost(&I, TargetTransformInfo::TCK_CodeSize)
               .isValid())
        return 0;
    }
  }

  // a single copy adds neither code nor stack
  if (TripCount == 1)
    return TripCount;

  if (Forced)
    return uint64_t(Size) * TripCount > MaxUnrolledSize ? 0 : TripCount;

  // The static full unroll size check of LoopUnrollPass (shouldFullUnroll),
  // without the bonus for the simplifications of the unrolled body. OptLevel
  // 3 because the pass runs in stage 2's O3 pipeline. UCE.canUnroll() would
  // reject the loop for its noduplicate barrier.
  TargetTransformInfo::UnrollingPreferences UP = gatherUnrollingPreferences(
      &L, SE, TTI, /*BFI=*/nullptr, /*PSI=*/nullptr, ORE, /*OptLevel=*/3,
      std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt);
  UnrollCostEstimator UCE(&L, TTI, EphValues, UP.BEInsns);
  if (TripCount > UP.FullUnrollMaxCount ||
      UCE.getUnrolledLoopSize(UP, TripCount) >= UP.Threshold)
    return 0;

  // the driver's limits; generic code may run with the maximum local size
  const Module &M = *L.getHeader()->getModule();
  unsigned long MaxStackGrowth = 0, MaxWGSize = 0;
  getModuleIntMetadata(M, "device_max_unrolled_stack_growth", MaxStackGrowth);
  getModuleIntMetadata(M, "device_max_work_group_size", MaxWGSize);
  WGSpecialization WGS = getWGSpecialization(M);
  uint64_t WGSize = WGS.DynamicLocalSize ? MaxWGSize
                                         : WGS.LocalSize[0] * WGS.LocalSize[1] *
                                               WGS.LocalSize[2];
  uint64_t Budget = MaxStackGrowth / (TripCount - 1);
  if (!fitsCopyBudget(L, EphValues, WGSize, Budget))
    return 0;

  return TripCount;
}

using LoopsToUnroll = SmallVector<std::pair<Loop *, unsigned>, 4>;

static LoopsToUnroll findLoopsToUnroll(Function &F,
                                       FunctionAnalysisManager &FAM) {
  LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
  ScalarEvolution &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
  AssumptionCache &AC = FAM.getResult<AssumptionAnalysis>(F);
  TargetTransformInfo &TTI = FAM.getResult<TargetIRAnalysis>(F);
  OptimizationRemarkEmitter ORE(&F);

  LoopsToUnroll Loops;
  for (Loop *L : LI.getLoopsInPreorder())
    if (unsigned Count = getUnrollCount(*L, SE, TTI, AC, ORE))
      Loops.push_back({L, Count});
  return Loops;
}

static bool unrollLoops(Function &F, const LoopsToUnroll &Loops,
                        FunctionAnalysisManager &FAM) {
  LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
  ScalarEvolution &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
  DominatorTree &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  AssumptionCache &AC = FAM.getResult<AssumptionAnalysis>(F);
  TargetTransformInfo &TTI = FAM.getResult<TargetIRAnalysis>(F);
  OptimizationRemarkEmitter ORE(&F);

  bool Changed = false;
  for (auto [L, Count] : Loops) {
    // UnrollLoop only redirects the uses outside the loop to the last
    // iteration through LCSSA phis, and expects the enclosing loops in LCSSA
    // as well.
    Changed |= formLCSSARecursively(*L->getOutermostLoop(), DT, &LI, &SE);

    UnrollLoopOptions ULO{};
    ULO.Count = Count;
    ULO.Force = false;
    ULO.Runtime = false;
    ULO.AllowExpensiveTripCount = false;
    ULO.UnrollRemainder = false;
    ULO.ForgetAllSCEV = false;
    Changed |=
        UnrollLoop(L, ULO, &LI, &SE, &DT, &AC, &TTI, &ORE,
                   /*PreserveLCSSA=*/true) != LoopUnrollResult::Unmodified;
  }
  return Changed;
}

// A module pass, as it modifies the barrier declaration.
llvm::PreservedAnalyses
UnrollBarrierLoops::run(llvm::Module &M, llvm::ModuleAnalysisManager &AM) {
  Function *BarrierF = M.getFunction(BARRIER_FUNCTION_NAME);
  if (BarrierF == nullptr)
    return PreservedAnalyses::all();

  FunctionAnalysisManager &FAM =
      AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

  SmallSetVector<Function *, 4> Callers;
  for (User *U : BarrierF->users())
    if (auto *Call = dyn_cast<CallInst>(U))
      if (isKernelToProcess(*Call->getFunction()))
        Callers.insert(Call->getFunction());

  SmallVector<std::pair<Function *, LoopsToUnroll>, 4> Kernels;
  for (Function *F : Callers) {
    LoopsToUnroll Loops = findLoopsToUnroll(*F, FAM);
    if (!Loops.empty())
      Kernels.push_back({F, std::move(Loops)});
  }
  if (Kernels.empty())
    return PreservedAnalyses::all();

  // pocl.barrier is noduplicate as a workaround for #2127, to keep the
  // optimizations from moving barriers where only some work-items reach them
  // (which it doesn't guarantee). Fully unrolling a loop with a constant trip
  // count keeps every work-item on the same sequence of barriers, so lift the
  // attribute while doing only that. Calls with the attribute in a kernel
  // get it back on all barriers in it, which includes the copies.
  bool DeclNoDup = BarrierF->hasFnAttribute(Attribute::NoDuplicate);
  BarrierF->removeFnAttr(Attribute::NoDuplicate);
  SmallPtrSet<Function *, 4> KernelSet;
  for (auto &KL : Kernels)
    KernelSet.insert(KL.first);
  SmallPtrSet<Function *, 4> CallNoDup;
  for (User *U : BarrierF->users()) {
    auto *Call = dyn_cast<CallInst>(U);
    if (Call == nullptr || !KernelSet.contains(Call->getFunction()) ||
        !Call->hasFnAttr(Attribute::NoDuplicate))
      continue;
    CallNoDup.insert(Call->getFunction());
    Call->removeFnAttr(Attribute::NoDuplicate);
  }

  bool Changed = false;
  for (auto &[F, Loops] : Kernels) {
    if (!unrollLoops(*F, Loops, FAM))
      continue;
    Changed = true;
    PreservedAnalyses PA = PreservedAnalyses::none();
    PA.preserve<WorkitemHandlerChooser>();
    FAM.invalidate(*F, PA);
  }

  if (DeclNoDup)
    BarrierF->addFnAttr(Attribute::NoDuplicate);
  for (User *U : BarrierF->users())
    if (auto *Call = dyn_cast<CallInst>(U))
      if (CallNoDup.contains(Call->getFunction()))
        Call->addFnAttr(Attribute::NoDuplicate);

  if (!Changed)
    return PreservedAnalyses::all();

  // the function analyses were invalidated above
  PreservedAnalyses PA = PreservedAnalyses::none();
  PA.preserveSet<AllAnalysesOn<Function>>();
  PA.preserve<FunctionAnalysisManagerModuleProxy>();
  return PA;
}

REGISTER_NEW_MPASS(PASS_NAME, PASS_CLASS, PASS_DESC);

} // namespace pocl
