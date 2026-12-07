// LLVM function pass to create loops that run all the work items
// in a work group while respecting barrier synchronization points.
//
// Copyright (c) 2012-2019 Pekka Jääskeläinen / Tampere University
//               2022-2025 Pekka Jääskeläinen / Intel Finland Oy
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "CompilerWarnings.h"
#include "llvm/Support/FileSystem.h"
#include <deque>
#include <cstdint>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Intrinsics.h>
#include <unordered_map>
#include <unordered_set>
IGNORE_COMPILER_WARNING("-Wmaybe-uninitialized")
#include <llvm/ADT/Twine.h>
POP_COMPILER_DIAGS
IGNORE_COMPILER_WARNING("-Wunused-parameter")
#include <llvm/ADT/Statistic.h>
#include <llvm/Analysis/CFG.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/PostDominators.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DebugInfoMetadata.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/MDBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/NoFolder.h>
#include <llvm/IR/ValueSymbolTable.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/IR/InstIterator.h>

#include "WholeFunctionVectorization.h"
#include "common.h"
#include "Kernel.h"
#include "KernelCompilerUtils.h"
#include "LLVMUtils.h"
#include "VariableUniformityAnalysis.h"
#include "VariableUniformityAnalysisResult.hh"
#include "WorkitemHandlerChooser.h"

POP_COMPILER_DIAGS

#include <array>
#include <cassert>
#include <map>
#include <optional>
#include <vector>

#define DEBUG_TYPE "WIL"

#define PASS_NAME "whole-function-vectorization"
#define PASS_CLASS pocl::WholeFunctionVectorization
#define PASS_DESC                                                              \
  "Forces vectorization through a simple walk over the data flow graph"

// #define DEBUG_WORK_ITEM_LOOPS
// #define POCL_KERNEL_COMPILER_DUMP_CFGS

#define HAS_VALUE_OUTPUT(x) (x.valueOutput != nullptr)
#define HAS_ARRAY_OUTPUT(x) (!x.arrayOutput.empty())

namespace pocl {

using namespace llvm;

static int modulesPrinted = 0;
static void printModule(llvm::Module &Mod, const std::string &filename) {
  for (Function &F : Mod) {
    if (F.isDeclaration()) {
      continue;
    }

    std::error_code EC;
    std::string Filename = filename + std::to_string(modulesPrinted++) + ".dot";

    llvm::errs() << "Writing " << Filename << "\n";
    raw_fd_ostream File(Filename, EC, sys::fs::OF_Text);
    if (EC) {
      errs() << "Failed to open " << Filename << ": "
             << EC.message() << "\n";
      return;
    }
    Mod.print(File, nullptr);
    return;
  }
}

class WholeFunctionVectorizationImpl : public pocl::WorkitemHandler {
public:
  WholeFunctionVectorizationImpl(llvm::DominatorTree &DT, llvm::LoopInfo &LI,
                           llvm::PostDominatorTree &PDT,
                           VariableUniformityAnalysisResult &VUA)
      : WorkitemHandler(), DT(DT), LI(LI), PDT(PDT), VUA(VUA) {}
  virtual bool runOnFunction(llvm::Function &F);

private:
  struct VectorizationAnalysis {
    std::vector<Instruction *> LocalIdLoads;
    std::vector<Instruction *> GlobalIdLoads;
    SmallPtrSet<Instruction *, 32> DependentInstructions;
    SmallVector<Instruction *> RewriteOrder;
    // Known signed differences between adjacent lanes, in bytes for pointers.
    DenseMap<Instruction *, int64_t> Strides;
    SmallPtrSet<BasicBlock *, 32> ControlDependentBlocks;
    DenseMap<BranchInst *, BasicBlock *> BranchMerges;

    // Missing/new blocks conservatively need masks.
    std::map<BasicBlock *, bool> RequiresMask;
    std::set<Loop *> UnmaskedLoops;
  };

  struct InstructionOutputs {
    Instruction *valueOutput = nullptr;
    std::vector<Instruction *> arrayOutput;
  };

  llvm::DominatorTree &DT;
  llvm::LoopInfo &LI;
  llvm::PostDominatorTree &PDT;
  VariableUniformityAnalysisResult &VUA;
  llvm::Module *M;
  llvm::Function *F;

  llvm::GlobalVariable *VectorizedGlobalIdVar;
  llvm::GlobalVariable *VectorizedLocalIdVar;
  int VectorizationDim;
  llvm::Type *VectorST;
  llvm::Constant *SequentialVec;

  std::array<llvm::GlobalVariable *, 3> GlobalIdIterators;
  std::array<llvm::GlobalVariable *, 3> LocalIdIterators;
  VectorizationAnalysis Analysis;
  std::map<Instruction *, InstructionOutputs> Outputs;

  void analyzeVectorization();
  void orderDependentInstructions();
  void analyzeStrides();
  std::optional<int64_t> getStride(Value *V) const;
  std::optional<int64_t> computeStride(Instruction *I) const;
  void analyzeMaskRequirements();
  bool requiresMask(BasicBlock *BB) const {
    auto It = Analysis.RequiresMask.find(BB);
    return It == Analysis.RequiresMask.end() || It->second;
  }

  // Associates a basic block with its execution mask
  std::map<llvm::BasicBlock *, llvm::Value *> BlockMasks;

  // associates each loop with the mask before the loop began (since the mask
  // needs to reset to that value afterwards)
  std::map<llvm::Loop *, llvm::Value *> LoopMasks;

  // Store all created calls that require a mask.
  std::map<llvm::CallInst *, int> maskedCalls;

  SmallVector<BranchInst *> BranchesToLinearize;
  DenseMap<Instruction *, unsigned> GuardedLanes;

  // set of blocks with loop exiting branches
  std::set<llvm::BasicBlock *> loopBranches;

  void applyVectorization();
  bool lowerIdCalls();

  bool normalizeLoopExits(Loop *L);

  Value *createVectorScalarAdd(IRBuilder<> &builder, Value *Vec, Value *Scalar);

  void vectorizeInstruction(llvm::Instruction *I);
  void vectorizeAlloca(AllocaInst *Slot);
  void branchReplace(llvm::BranchInst *I);
  void vectorizedReplace(llvm::Instruction *I);
  void unvectorizedReplace(llvm::Instruction *I);
  bool isVectorizableInstruction(Instruction *I);
  Constant *makeSequentialVector();

  void initializeIds();
  void initializeBlockMasks();
  void rewriteInstructions();
  void generateMasks();
  void transformControlFlow();
  void applyMasks();
  void findLoadsOfGlobal(GlobalVariable *GV, std::vector<Instruction *> &Loads);

  bool privatizeContext();
};

// Repeated inlining must not expand recursive call cycles indefinitely.
static bool isRecursiveCallee(Function &Callee) {
  SmallVector<Function *, 16> Worklist;
  SmallPtrSet<Function *, 32> Visited;
  Worklist.push_back(&Callee);
  while (!Worklist.empty()) {
    Function *Current = Worklist.pop_back_val();
    if (!Visited.insert(Current).second)
      continue;
    for (Instruction &I : instructions(Current)) {
      auto *CB = dyn_cast<CallBase>(&I);
      Function *Target = CB ? CB->getCalledFunction() : nullptr;
      if (Target == &Callee)
        return true;
      if (Target && !Target->isDeclaration())
        Worklist.push_back(Target);
    }
  }
  return false;
}

static bool forceInlineAllCalls(Function &F) {
  bool Changed = false;
  bool Progress;
  do {
    Progress = false;
    for (Instruction &I : instructions(F)) {
      auto *CI = dyn_cast<CallInst>(&I);
      Function *Callee = CI ? CI->getCalledFunction() : nullptr;
      if (!Callee || Callee->isDeclaration() || Callee == &F)
        continue;

      // TODO: the pass only handles branches and returns, so we are gonna avoid inlining everything
      // else for now, which is obviously pretty hacky.
      bool Supported = true;
      for (BasicBlock &BB : *Callee) {
        Instruction *Term = BB.getTerminator();
        if (!isa<BranchInst>(Term) && !isa<ReturnInst>(Term)) {
          Supported = false;
          break;
        }
      }
      if (!Supported || isRecursiveCallee(*Callee))
        continue;

      InlineFunctionInfo IFI;
      if (InlineFunction(*CI, IFI).isSuccess()) {
        Changed = Progress = true;
        break; // Inlining invalidates the iterator; rescan newly added calls.
      }
    }
  } while (Progress);
  return Changed;
}

bool WholeFunctionVectorizationImpl::lowerIdCalls() {
  bool Changed = false;
  for (BasicBlock &BB : *F) {
    for (Instruction &I : make_early_inc_range(BB)) {
      auto *Call = dyn_cast<CallInst>(&I);
      Function *Callee = Call ? Call->getCalledFunction() : nullptr;
      if (!Callee)
        continue;

      const StringRef Name = Callee->getName();
      const std::array<Value *, 3> *Ids = nullptr;
      if (Name == GID_BUILTIN_NAME)
        Ids = &GlobalIdGlobals;
      else if (Name == LID_BUILTIN_NAME)
        Ids = &LocalIdGlobals;
      else if (Name == GROUP_ID_BUILTIN_NAME)
        Ids = &GroupIdGlobals;
      else if (Name == NGROUPS_BUILTIN_NAME)
        Ids = &NumGroupsGlobals;
      else if (Name == LS_BUILTIN_NAME)
        Ids = &LocalSizeGlobals;
      else if (Name != GS_BUILTIN_NAME)
        continue;

      IRBuilder<> Builder(Call);
      Value *Dim = Call->getArgOperand(0);
      auto GetValue = [&](unsigned Index) -> Value * {
        return Ids ? Builder.CreateLoad(ST, (*Ids)[Index])
                   : getGlobalSize(Index);
      };
      const bool IsSize = Name == LS_BUILTIN_NAME || Name == GS_BUILTIN_NAME ||
                          Name == NGROUPS_BUILTIN_NAME;
      Value *Id = ConstantInt::get(ST, IsSize ? 1 : 0);
      if (auto *ConstantDim = dyn_cast<ConstantInt>(Dim)) {
        uint64_t Index = ConstantDim->getZExtValue();
        if (Index < 3)
          Id = GetValue(Index);
      } else {
        for (unsigned Index = 0; Index < 3; ++Index) {
          Value *Matches =
              Builder.CreateICmpEQ(Dim, ConstantInt::get(Dim->getType(), Index));
          Id = Builder.CreateSelect(Matches, GetValue(Index), Id);
        }
      }
      Call->replaceAllUsesWith(Id);
      Call->eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}

bool WholeFunctionVectorizationImpl::runOnFunction(Function &Func) {
  M = Func.getParent();
  F = &Func;
  Initialize(cast<Kernel>(&Func));

  assert(!WGDynamicLocalSize &&
         "WholeFunctionVectorization requires a fixed work-group size");
  assert(WGLocalSizeX == static_cast<unsigned long>(POCL_WFV_GANG_SIZE) &&
         WGLocalSizeY == 1 && WGLocalSizeZ == 1 &&
         "WholeFunctionVectorization requires a work-group size of POCL_WFV_GANG_SIZE x 1 x 1");

  bool Changed = lowerIdCalls();

  VectorizationDim = 0;

  VectorST = VectorType::get(ST, POCL_WFV_GANG_SIZE, false);

  SequentialVec = makeSequentialVector();
  GlobalIdIterators = {M->getGlobalVariable(GID_G_NAME(0), ST),
                       M->getGlobalVariable(GID_G_NAME(1), ST),
                       M->getGlobalVariable(GID_G_NAME(2), ST)};

  LocalIdIterators = {M->getGlobalVariable(LID_G_NAME(0), ST),
                      M->getGlobalVariable(LID_G_NAME(1), ST),
                      M->getGlobalVariable(LID_G_NAME(2), ST)};

  VectorizedGlobalIdVar = cast<GlobalVariable>(
      M->getOrInsertGlobal(GID_G_NAME_VECTORIZED, VectorST));
  VectorizedLocalIdVar = cast<GlobalVariable>(
      M->getOrInsertGlobal(LID_G_NAME_VECTORIZED, VectorST));

  if (forceInlineAllCalls(Func)) {
    Changed = true;
    DT.recalculate(Func);
    PDT.recalculate(Func);
    LI.releaseMemory();
    LI.analyze(DT);
    VUA.runOnFunction(Func, LI, PDT);
  }

  for (Loop *L : LI.getLoopsInPreorder())
    Changed |= normalizeLoopExits(L);

  if (Changed) {
    DT.recalculate(Func);
    PDT.recalculate(Func);
  }

  analyzeVectorization();
  analyzeMaskRequirements();

  applyVectorization();
  handleLocalMemAllocas();
  DT.recalculate(Func);
  fixUndominatedVariableUses(DT, Func);
  privatizeContext();
  return true;
}

// Starting from the vectorized ID loads, follow SSA users and mark blocks
// reached through dependent branches up to their merges. Instructions in those
// blocks provide new roots, so repeat until no new dependencies are found.
void WholeFunctionVectorizationImpl::analyzeVectorization() {
  findLoadsOfGlobal(LocalIdIterators[VectorizationDim], Analysis.LocalIdLoads);
  findLoadsOfGlobal(GlobalIdIterators[VectorizationDim], Analysis.GlobalIdLoads);

  SmallVector<Instruction *> Worklist(Analysis.LocalIdLoads.begin(),
                                     Analysis.LocalIdLoads.end());
  Worklist.append(Analysis.GlobalIdLoads.begin(), Analysis.GlobalIdLoads.end());
  while (!Worklist.empty()) {
    Instruction *I = Worklist.pop_back_val();
    auto *Branch = dyn_cast<BranchInst>(I);
    if (Branch) {
      if (!Branch->isConditional() ||
          Branch->getSuccessor(0) == Branch->getSuccessor(1) ||
          !DT.isReachableFromEntry(Branch->getParent()))
        continue;
      auto *Condition = dyn_cast<Instruction>(Branch->getCondition());
      // A condition discovered later will enqueue its branch through SSA uses.
      if (!Condition || !Analysis.DependentInstructions.count(Condition))
        continue;
    } else if (I->isTerminator() || isa<DbgInfoIntrinsic>(I)) {
      continue;
    }

    if (!Analysis.DependentInstructions.insert(I).second)
      continue;

    if (auto *Store = dyn_cast<StoreInst>(I)) {
      // A dependent store marks its private slots. Visiting a slot adds its
      // loads and other address users, including stores that initialize it.
      SmallVector<const Value *, 4> Objects;
      getUnderlyingObjects(Store->getPointerOperand(), Objects);
      for (const Value *Object : Objects)
        if (auto *Slot = dyn_cast<AllocaInst>(Object))
          Worklist.push_back(const_cast<AllocaInst *>(Slot));
      continue;
    }

    for (User *U : I->users())
      if (auto *UserInst = dyn_cast<Instruction>(U))
        Worklist.push_back(UserInst);

    if (!Branch)
      continue;

    BasicBlock *Merge = PDT.findNearestCommonDominator(
        Branch->getSuccessor(0), Branch->getSuccessor(1));
    Analysis.BranchMerges[Branch] = Merge;
    SmallVector<BasicBlock *> Blocks{Branch->getSuccessor(0),
                                     Branch->getSuccessor(1)};
    SmallPtrSet<BasicBlock *, 16> Visited;
    while (!Blocks.empty()) {
      BasicBlock *BB = Blocks.pop_back_val();
      if (BB == Merge || !Visited.insert(BB).second)
        continue;
      if (Analysis.ControlDependentBlocks.insert(BB).second)
        for (Instruction &Op : *BB)
          Worklist.push_back(&Op);
      for (BasicBlock *Succ : successors(BB))
        Blocks.push_back(Succ);
    }
  }

  orderDependentInstructions();
  analyzeStrides();
}

void WholeFunctionVectorizationImpl::orderDependentInstructions() {
  DenseMap<Instruction *, unsigned> InDegree;
  SmallVector<Instruction *> Worklist;
  for (Instruction &I : instructions(F)) {
    if (!Analysis.DependentInstructions.count(&I))
      continue;
    unsigned &Degree = InDegree[&I];
    for (Value *Operand : I.operands())
      if (auto *Def = dyn_cast<Instruction>(Operand))
        Degree += Analysis.DependentInstructions.count(Def);
    if (Degree == 0)
      Worklist.push_back(&I);
  }

  while (!Worklist.empty()) {
    Instruction *I = Worklist.pop_back_val();
    Analysis.RewriteOrder.push_back(I);
    for (User *U : I->users())
      if (auto *UserInst = dyn_cast<Instruction>(U)) {
        auto It = InDegree.find(UserInst);
        if (It != InDegree.end() && --It->second == 0)
          Worklist.push_back(UserInst);
      }
  }
}

// A loop can reuse its incoming mask without proving that all lanes of that
// mask are active.
void WholeFunctionVectorizationImpl::analyzeMaskRequirements() {
  auto &RequiresMask = Analysis.RequiresMask;
  auto &UnmaskedLoops = Analysis.UnmaskedLoops;
  for (BasicBlock &BB : *F)
    RequiresMask[&BB] = true;

  for (Loop *L : LI.getLoopsInPreorder()) {
    bool HasMemory = false;
    bool VaryingExit = false;
    for (BasicBlock *BB : L->getBlocks()) {
      for (Instruction &I : *BB)
        HasMemory |= I.mayReadOrWriteMemory() || I.mayHaveSideEffects();
      if (L->isLoopExiting(BB)) {
        auto *Br = dyn_cast<BranchInst>(BB->getTerminator());
        VaryingExit |= !Br || Analysis.BranchMerges.count(Br);
      }
    }
    if (!HasMemory || !VaryingExit)
      UnmaskedLoops.insert(L);
  }

  for (BasicBlock &BB : *F) {
    Loop *L = LI.getLoopFor(&BB);
    if (!DT.isReachableFromEntry(&BB))
      continue;
    // A divergent enclosing loop may leave only part of the gang active.
    bool NeedsMask = false;
    for (Loop *Parent = L; Parent;
         Parent = Parent->getParentLoop())
      NeedsMask |= !UnmaskedLoops.count(Parent);
    if (!NeedsMask)
      RequiresMask[&BB] = false;
  }

  for (BasicBlock *BB : Analysis.ControlDependentBlocks)
    RequiresMask[BB] = true;
}

bool WholeFunctionVectorizationImpl::normalizeLoopExits(Loop *L) {
  bool changed = false;
  SmallVector<BasicBlock *, 4> exitingBlocks;
  L->getExitingBlocks(exitingBlocks);

  for (BasicBlock *BB : exitingBlocks) {
    BranchInst *br = dyn_cast<BranchInst>(BB->getTerminator());
    assert(br && br->isConditional());
    Value *cond = br->getCondition();

    bool trueContinuesLoop = L->contains(br->getSuccessor(0));
    if (!trueContinuesLoop) {
      IRBuilder<> Builder(br->getParent());
      Builder.SetInsertPoint(br);
      Value *condInv = Builder.CreateNot(cond);

      BasicBlock *tmp = br->getSuccessor(0);
      br->setSuccessor(0, br->getSuccessor(1));
      br->setSuccessor(1, tmp);
      br->setCondition(condInv);
      changed = true;
    }
    loopBranches.insert(br->getParent());
  }
  return changed;
}

Constant *WholeFunctionVectorizationImpl::makeSequentialVector() {
  std::vector<Constant *> Elements;
  Elements.reserve(POCL_WFV_GANG_SIZE);
  for (unsigned i = 0; i < POCL_WFV_GANG_SIZE; i++) {
    Elements.push_back(ConstantInt::get(ST, i));
  }
  return ConstantVector::get(Elements);
}

void WholeFunctionVectorizationImpl::analyzeStrides() {
  for (Instruction *Load : Analysis.LocalIdLoads)
    Analysis.Strides[Load] = 1;
  for (Instruction *Load : Analysis.GlobalIdLoads)
    Analysis.Strides[Load] = 1;

  for (Instruction *I : Analysis.RewriteOrder) {
    if (Analysis.Strides.count(I))
      continue;
    if (auto Stride = computeStride(I))
      Analysis.Strides[I] = *Stride;
  }
}

// Values outside the dependency graph are splatted by vectorizedReplace.
std::optional<int64_t> WholeFunctionVectorizationImpl::getStride(Value *V) const {
  if (auto *I = dyn_cast<Instruction>(V)) {
    auto It = Analysis.Strides.find(I);
    if (It != Analysis.Strides.end())
      return It->second;
    if (Analysis.DependentInstructions.count(I))
      return std::nullopt;
  }
  if (V->getType()->isIntegerTy())
    return 0;
  if (V->getType()->isPointerTy())
    return 0;
  return std::nullopt;
}

std::optional<int64_t>
WholeFunctionVectorizationImpl::computeStride(Instruction *I) const {
  if (auto *Slot = dyn_cast<AllocaInst>(I)) {
    Type *Element = Slot->getAllocatedType();
    if (Slot->isArrayAllocation() || Slot->isUsedWithInAlloca() ||
        Slot->isSwiftError() || !VectorType::isValidElementType(Element))
      return std::nullopt;

    const DataLayout &DL = M->getDataLayout();
    const uint64_t Bits = DL.getTypeSizeInBits(Element).getFixedValue();
    const uint64_t Bytes = DL.getTypeAllocSize(Element).getFixedValue();
    // The scalar and vector layouts must agree on the spacing between lanes.
    if (Bits % 8 != 0 || Bits / 8 != Bytes)
      return std::nullopt;

    // Restrict packing to whole-slot accesses with alignment that every lane
    // can satisfy. Escaping pointers still need separate lane allocations.
    auto *PackedType = FixedVectorType::get(Element, POCL_WFV_GANG_SIZE);
    const Align BaseAlign =
        std::max(Slot->getAlign(), DL.getPrefTypeAlign(PackedType));
    const Align LaneAlign = commonAlignment(BaseAlign, Bytes);
    for (User *U : Slot->users()) {
      if (auto *Load = dyn_cast<LoadInst>(U)) {
        if (Load->getType() != Element || Load->getAlign() > LaneAlign)
          return std::nullopt;
      } else if (auto *Store = dyn_cast<StoreInst>(U)) {
        if (Store->getPointerOperand() != Slot ||
            Store->getValueOperand()->getType() != Element ||
            Store->getAlign() > LaneAlign)
          return std::nullopt;
      } else if (auto *Inst = dyn_cast<Instruction>(U);
                 !Inst || !Inst->isLifetimeStartOrEnd()) {
        return std::nullopt;
      }
    }
    return Bytes;
  }

  if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
    auto Stride = getStride(GEP->getPointerOperand());
    if (!Stride)
      return std::nullopt;
    for (auto Index = gep_type_begin(GEP), End = gep_type_end(GEP);
         Index != End; ++Index) {
      // Structure indices are constant and contribute no lane difference.
      if (Index.isStruct())
        continue;
      auto IndexStride = getStride(Index.getOperand());
      if (!IndexStride)
        return std::nullopt;
      if (*IndexStride == 0)
        continue;
      TypeSize ElementSize =
          M->getDataLayout().getTypeAllocSize(Index.getIndexedType());
      if (ElementSize.isScalable() || ElementSize.getFixedValue() > INT64_MAX)
        return std::nullopt;
      int64_t Offset;
      if (MulOverflow(*IndexStride,
                      static_cast<int64_t>(ElementSize.getFixedValue()), Offset) ||
          AddOverflow(*Stride, Offset, *Stride))
        return std::nullopt;
    }
    return Stride;
  }

  if (!I->getType()->isIntegerTy())
    return std::nullopt;

  if (auto *Cast = dyn_cast<CastInst>(I)) {
    auto Stride = getStride(Cast->getOperand(0));
    if (!Stride)
      return std::nullopt;
    // Casts might change strides at the bounds. Only propagate definitely unchanged values.
    if (*Stride == 0 && (Cast->getOpcode() == Instruction::Trunc ||
                         Cast->getOpcode() == Instruction::SExt ||
                         Cast->getOpcode() == Instruction::ZExt))
      return 0;
    return std::nullopt;
  }

  auto *Binary = dyn_cast<BinaryOperator>(I);
  if (!Binary)
    return std::nullopt;
  auto L = getStride(Binary->getOperand(0));
  auto R = getStride(Binary->getOperand(1));
  if (!L || !R)
    return std::nullopt;
  int64_t Result;
  auto Scale = [&](int64_t Stride, ConstantInt *C) -> std::optional<int64_t> {
    // LLVM constants may be wider than our signed stride representation.
    if (!C->getValue().isSignedIntN(64) ||
        MulOverflow(Stride, C->getSExtValue(), Result))
      return std::nullopt;
    return Result;
  };
  switch (Binary->getOpcode()) {
  case Instruction::Add:
    if (!AddOverflow(*L, *R, Result))
      return Result;
    break;
  case Instruction::Sub:
    if (!SubOverflow(*L, *R, Result))
      return Result;
    break;
  case Instruction::Mul:
    if (auto *C = dyn_cast<ConstantInt>(Binary->getOperand(1)))
      return Scale(*L, C);
    if (auto *C = dyn_cast<ConstantInt>(Binary->getOperand(0)))
      return Scale(*R, C);
    break;
  case Instruction::Shl:
    if (auto *C = dyn_cast<ConstantInt>(Binary->getOperand(1)))
      if (C->getValue().isIntN(64)) {
        uint64_t Shift = C->getZExtValue();
        if (Shift < 63 && Shift < I->getType()->getIntegerBitWidth() &&
            !MulOverflow(*L, int64_t(1) << Shift, Result))
          return Result;
      }
    break;
  case Instruction::LShr:
  case Instruction::AShr:
    if (auto *C = dyn_cast<ConstantInt>(Binary->getOperand(1)))
      if (C->getValue().isIntN(64)) {
        uint64_t Shift = C->getZExtValue();
        if (Shift < 63 && Shift < I->getType()->getIntegerBitWidth()) {
          int64_t Divisor = int64_t(1) << Shift;
          // Exact division preserves the lane difference independently of
          // discarded low bits. In particular, shl 32 followed by shr 32
          // restores the original stride. As with other integer arithmetic,
          // this describes lanes that do not cross a wrapping boundary.
          if (*L % Divisor == 0)
            return *L / Divisor;
        }
      }
    break;
  default:
    break;
  }
  return std::nullopt;
}

void WholeFunctionVectorizationImpl::vectorizeInstruction(llvm::Instruction *I) {
  if (auto *Branch = dyn_cast<BranchInst>(I)) {
    branchReplace(Branch);
  } else if (auto *Slot = dyn_cast<AllocaInst>(I);
             Slot && Analysis.Strides.count(Slot)) {
    vectorizeAlloca(Slot);
  } else if (isVectorizableInstruction(I)) {
    vectorizedReplace(I);
  } else if (I->isLifetimeStartOrEnd()) {
    Outputs.try_emplace(I);
  } else {
    unvectorizedReplace(I);
  }
}

void WholeFunctionVectorizationImpl::vectorizeAlloca(AllocaInst *Slot) {
  IRBuilder<> Builder(Slot);
  Type *Element = Slot->getAllocatedType();
  auto *PackedType = FixedVectorType::get(Element, POCL_WFV_GANG_SIZE);
  auto *Packed = Builder.CreateAlloca(PackedType, Slot->getAddressSpace(),
                                     nullptr, Slot->getName() + ".wfv");
  Packed->setAlignment(std::max(Packed->getAlign(), Slot->getAlign()));

  // Represent the packed allocation as one pointer per lane for its users.
  Outputs[Slot].valueOutput = cast<Instruction>(
      Builder.CreateInBoundsGEP(Element, Packed, SequentialVec,
                                Slot->getName() + ".lanes"));
}

void WholeFunctionVectorizationImpl::branchReplace(llvm::BranchInst *br) {
  auto *Condition = cast<Instruction>(br->getCondition());
  auto &ConditionOutputs = Outputs.at(Condition);
  IRBuilder<> Builder(br);
  if (!HAS_VALUE_OUTPUT(ConditionOutputs)) {
    auto &Lanes = ConditionOutputs.arrayOutput;
    Builder.SetInsertPoint(Lanes.back()->getNextNode());
    auto *Type = FixedVectorType::get(Builder.getInt1Ty(), POCL_WFV_GANG_SIZE);
    Value *Vector = PoisonValue::get(Type);
    for (unsigned Lane = 0; Lane < Lanes.size(); ++Lane)
      Vector = Builder.CreateInsertElement(Vector, Lanes[Lane], Lane);
    ConditionOutputs.valueOutput = cast<Instruction>(Vector);
    Builder.SetInsertPoint(br);
  }

  BasicBlock *BB = br->getParent();
  Value *Predicate = ConditionOutputs.valueOutput;
  Value *Inactive = Constant::getNullValue(Predicate->getType());
  Value *TrueMask = Builder.CreateSelect(BlockMasks[BB], Predicate, Inactive);
  if (loopBranches.count(BB)) {
    if (!Analysis.UnmaskedLoops.count(LI.getLoopFor(BB)))
      cast<PHINode>(BlockMasks[br->getSuccessor(0)])->addIncoming(TrueMask, BB);
    br->setCondition(Builder.CreateOrReduce(TrueMask));
    return;
  }

  Value *FalseMask =
      Builder.CreateSelect(BlockMasks[BB], Builder.CreateNot(Predicate), Inactive);
  cast<PHINode>(BlockMasks[br->getSuccessor(0)])->addIncoming(TrueMask, BB);
  cast<PHINode>(BlockMasks[br->getSuccessor(1)])->addIncoming(FalseMask, BB);
  BranchesToLinearize.push_back(br);
}


// Assumes the opcode is vectorizable and that operands are either vectors
// or can be vectorized. Creates and records the vectorized replacement.
void WholeFunctionVectorizationImpl::vectorizedReplace(llvm::Instruction *I) {
  std::vector<Value *> newOperands;
  newOperands.reserve(I->getNumOperands());

  Instruction *insertPoint = I->getNextNode();
  IRBuilder<NoFolder> Builder(insertPoint);

  // Convert operands to their vectorized value outputs when necessary.
  for (unsigned i = 0; i < I->getNumOperands(); ++i) {
    Value *operand = I->getOperand(i);

    if (auto *operandInst = dyn_cast<Instruction>(operand);
        operandInst && Analysis.DependentInstructions.count(operandInst)) {
      auto &operandOutputs = Outputs[operandInst];

      // Convert arrayOutput -> valueOutput.
      if (!HAS_VALUE_OUTPUT(operandOutputs)) {
        auto &oldValOutputs = operandOutputs.arrayOutput;

        Type *elementType = oldValOutputs.front()->getType();
        VectorType *vectorType =
            VectorType::get(elementType, POCL_WFV_GANG_SIZE, false);

        Value *vector = UndefValue::get(vectorType);

        Builder.SetInsertPoint(oldValOutputs.back()->getNextNode());

        for (unsigned lane = 0; lane < POCL_WFV_GANG_SIZE; ++lane) {
          vector = Builder.CreateInsertElement(
              vector, oldValOutputs[lane], Builder.getInt32(lane));
        }

        operandOutputs.valueOutput = cast<Instruction>(vector);
        Builder.SetInsertPoint(insertPoint);
      }

      newOperands.push_back(operandOutputs.valueOutput);
    } else {
      newOperands.push_back(operand);
    }
  }

  // Convert an operand to a vector by splatting it when necessary.
  auto splat = [&](unsigned index) -> Value * {
    Value *&operand = newOperands[index];
    if (!operand->getType()->isVectorTy()) {
      operand = Builder.CreateVectorSplat(POCL_WFV_GANG_SIZE, operand);
    }
    return operand;
  };

  auto vectorizedType = [&]() -> VectorType * {
    return VectorType::get(I->getType(), POCL_WFV_GANG_SIZE, false);
  };

  Instruction *newInst = nullptr;

  if (I->getOpcode() == Instruction::Call) {
    auto *intrinsic = dyn_cast<IntrinsicInst>(I);

    if (intrinsic) {
      for (int i = 0; i < newOperands.size()-1; i++) {
        splat(i);
      }

      newInst = cast<Instruction>(Builder.CreateIntrinsic(
          intrinsic->getIntrinsicID(),
          vectorizedType(),
          llvm::ArrayRef<llvm::Value *>(newOperands).drop_back()));
    }
  } else if (I->getOpcode() == Instruction::GetElementPtr) {
    auto *GEP = cast<GetElementPtrInst>(I);

    splat(0);

    SmallVector<Value *> indices(
        newOperands.begin() + 1, newOperands.end());

    newInst = cast<Instruction>(Builder.CreateGEP(
        GEP->getSourceElementType(),
        newOperands[0],
        indices,
        "",
        GEP->isInBounds()));
  } else if (I->getOpcode() == Instruction::Load) {
    splat(0);

    auto *load = cast<LoadInst>(I);
    const DataLayout &DL = M->getDataLayout();
    auto PointerStride = getStride(load->getPointerOperand());
    TypeSize ElementBytes = DL.getTypeStoreSize(load->getType());
    TypeSize ElementBits = DL.getTypeSizeInBits(load->getType());
    // Vector elements must have the same spacing as the scalar accesses.
    // Exclude sub-byte types (e.g. i1), whose vector layout packs elements.
    bool Contiguous = load->isSimple() && PointerStride &&
                      !ElementBytes.isScalable() && !ElementBits.isScalable() &&
                      ElementBits.getFixedValue() % 8 == 0 &&
                      ElementBytes.getFixedValue() <= INT64_MAX &&
                      *PointerStride ==
                          static_cast<int64_t>(ElementBytes.getFixedValue());

    CallInst *newLoad;
    if (Contiguous) {
      Value *Base = Builder.CreateExtractElement(
          newOperands[0], Builder.getInt32(0), "wide.load.base");
      // applyMasks supplies the final block mask after control-flow changes.
      Value *Mask = Constant::getAllOnesValue(
          VectorType::get(Builder.getInt1Ty(), POCL_WFV_GANG_SIZE, false));
      if (!requiresMask(I->getParent())) {
        newInst = Builder.CreateAlignedLoad(
            vectorizedType(), Base, load->getAlign());
        Outputs[I].valueOutput = newInst;
        return;
      }
      newLoad = Builder.CreateMaskedLoad(
          vectorizedType(), Base, load->getAlign(), Mask,
          PoisonValue::get(vectorizedType()));
    } else {
      newLoad = Builder.CreateMaskedGather(
          vectorizedType(), newOperands[0], load->getAlign(), nullptr,
          PoisonValue::get(vectorizedType()));
    }

    if (requiresMask(I->getParent()))
      maskedCalls[newLoad] = 2;
    newInst = newLoad;
  } else if (I->getOpcode() == Instruction::Store) {
    splat(0);
    splat(1);

    auto *store = cast<StoreInst>(I);

    const DataLayout &DL = M->getDataLayout();
    auto PointerStride = getStride(store->getPointerOperand());
    Type *ElementType = store->getValueOperand()->getType();
    TypeSize ElementBytes = DL.getTypeStoreSize(ElementType);
    TypeSize ElementBits = DL.getTypeSizeInBits(ElementType);
    // Match the scalar spacing to the vector layout, as for wide loads.
    bool Contiguous = store->isSimple() && PointerStride &&
                      !ElementBytes.isScalable() && !ElementBits.isScalable() &&
                      ElementBits.getFixedValue() % 8 == 0 &&
                      ElementBytes.getFixedValue() <= INT64_MAX &&
                      *PointerStride ==
                          static_cast<int64_t>(ElementBytes.getFixedValue());

    CallInst *newStore;
    if (Contiguous) {
      Value *Base = Builder.CreateExtractElement(
          newOperands[1], Builder.getInt32(0), "wide.store.base");
      // applyMasks supplies the final block mask after control-flow changes.
      Value *Mask = Constant::getAllOnesValue(
          VectorType::get(Builder.getInt1Ty(), POCL_WFV_GANG_SIZE, false));
      if (!requiresMask(I->getParent())) {
        newInst = Builder.CreateAlignedStore(
            newOperands[0], Base, store->getAlign());
        Outputs[I].valueOutput = newInst;
        return;
      }
      newStore = Builder.CreateMaskedStore(
          newOperands[0], Base, store->getAlign(), Mask);
    } else {
      newStore = Builder.CreateMaskedScatter(
          newOperands[0], newOperands[1], store->getAlign(), nullptr);
    }

    if (requiresMask(I->getParent()))
      maskedCalls[newStore] = 3;
    newInst = newStore;
  } else if (I->getOpcode() == Instruction::Select) {
    splat(0);
    splat(1);
    splat(2);

    newInst = cast<Instruction>(Builder.CreateSelect(
        newOperands[0],
        newOperands[1],
        newOperands[2]));
  } else if (auto *cmp = dyn_cast<CmpInst>(I)) {
    splat(0);
    splat(1);

    newInst = cast<Instruction>(Builder.CreateCmp(
        cmp->getPredicate(),
        newOperands[0],
        newOperands[1]));
  } else if (Instruction::isBinaryOp(I->getOpcode())) {
    splat(0);
    splat(1);

    newInst = cast<Instruction>(Builder.CreateBinOp(
        static_cast<Instruction::BinaryOps>(I->getOpcode()),
        newOperands[0],
        newOperands[1]));
  } else if (Instruction::isUnaryOp(I->getOpcode())) {
    splat(0);

    newInst = cast<Instruction>(Builder.CreateUnOp(
        static_cast<Instruction::UnaryOps>(I->getOpcode()),
        newOperands[0]));
  } else if (Instruction::isCast(I->getOpcode())) {
    splat(0);

    newInst = cast<Instruction>(Builder.CreateCast(
        static_cast<Instruction::CastOps>(I->getOpcode()),
        newOperands[0],
        vectorizedType()));
  } else {
    llvm_unreachable("Unsupported opcode in vectorizedReplace");
  }

  Outputs[I].valueOutput = newInst;
}

void WholeFunctionVectorizationImpl::unvectorizedReplace(llvm::Instruction *I) {
  Instruction *insertPoint = I->getNextNode();
  IRBuilder<> Builder(insertPoint);

  std::unordered_map<int, std::vector<Instruction *>> changedOperands;

  for (unsigned i = 0; i < I->getNumOperands(); ++i) {
    Instruction *operandInst = dyn_cast<Instruction>(I->getOperand(i));
    if (operandInst && Analysis.DependentInstructions.count(operandInst) > 0) {
      // convert valueOutput to vectorOutput
      std::vector<Instruction *> unpackedOperand;
      if (!HAS_ARRAY_OUTPUT(Outputs[operandInst])) {
        Builder.SetInsertPoint(
            Outputs[operandInst].valueOutput->getNextNode());
        for (unsigned i = 0; i < POCL_WFV_GANG_SIZE; ++i) {
          Instruction *ExtractedElem =
              cast<Instruction>(Builder.CreateExtractElement(
                  Outputs[operandInst].valueOutput, i));
          unpackedOperand.push_back(ExtractedElem);
        }
        Outputs[operandInst].arrayOutput = unpackedOperand;
        Builder.SetInsertPoint(insertPoint);
      }

      changedOperands[i] = Outputs[operandInst].arrayOutput;
    }
  }

  const bool Guard = requiresMask(I->getParent()) && !isa<AllocaInst>(I) &&
                     !isSafeToSpeculativelyExecute(I);
  for (unsigned i = 0; i < POCL_WFV_GANG_SIZE; ++i) {
    Instruction *newInst = I->clone();
    for (auto &[j, changedOperandArr] : changedOperands) {
      newInst->setOperand(j, changedOperandArr[i]);
    }
    if (Guard)
      GuardedLanes[newInst] = i;
    Outputs[I].arrayOutput.push_back(newInst);
    Builder.Insert(newInst);
  }
}

bool WholeFunctionVectorizationImpl::isVectorizableInstruction(Instruction *I) {
  if (auto *Load = dyn_cast<LoadInst>(I))
    if (!Load->isSimple())
      return false;
  if (auto *Store = dyn_cast<StoreInst>(I))
    if (!Store->isSimple())
      return false;

  if (!I->getType()->isVoidTy() &&
      !VectorType::isValidElementType(I->getType()))
    return false;

  switch (I->getOpcode()) {
  case Instruction::UDiv:
  case Instruction::SDiv:
    if (requiresMask(I->getParent()) && !isSafeToSpeculativelyExecute(I))
      return false;
    break;
  case Instruction::Add:
  case Instruction::FAdd:
  case Instruction::Sub:
  case Instruction::FSub:
  case Instruction::Mul:
  case Instruction::FMul:
  case Instruction::FDiv:
  case Instruction::And:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::Shl:
  case Instruction::AShr:
  case Instruction::LShr:
  case Instruction::ICmp:
  case Instruction::FCmp:
  case Instruction::Load:
  case Instruction::Store:
  case Instruction::Trunc:
  case Instruction::Select:
  case Instruction::FNeg:
  case Instruction::GetElementPtr:
  case Instruction::SExt:
  case Instruction::ZExt:
    break;
  case Instruction::Call:
    if (auto *II = dyn_cast<IntrinsicInst>(I)) {
      if (II->getIntrinsicID() == Intrinsic::fmuladd ||
          II->getIntrinsicID() == Intrinsic::sqrt) {
        break;
      }
    }
  default:
    return false;
  }

  for (Value *Op : I->operands()) {
    Type *OpType = Op->getType();
    if (!OpType->isIntegerTy() && !OpType->isFloatingPointTy() && !OpType->isPointerTy()) {
      return false;
    }
  }
  return true;
}

Value *WholeFunctionVectorizationImpl::createVectorScalarAdd(IRBuilder<> &builder,
                                                       Value *Vec,
                                                       Value *Scalar) {
  auto *VecTy = cast<VectorType>(Vec->getType());
  unsigned NumElems = VecTy->getElementCount().getFixedValue();

  Value *Splat = builder.CreateVectorSplat(NumElems, Scalar);
  return builder.CreateAdd(Vec, Splat);
}

void WholeFunctionVectorizationImpl::initializeIds() {
  for (unsigned Dim = 0; Dim < GlobalIdGlobals.size(); ++Dim)
    getGlobalIdOrigin(Dim);

  Instruction *Origin = GlobalIdOrigins[VectorizationDim];
  IRBuilder<> Builder(Origin->getNextNode());
  Builder.CreateStore(SequentialVec, VectorizedLocalIdVar);
  Builder.CreateStore(createVectorScalarAdd(Builder, SequentialVec, Origin),
                      VectorizedGlobalIdVar);
  for (unsigned Dim = 0; Dim < LocalIdGlobals.size(); ++Dim)
    if (Dim != static_cast<unsigned>(VectorizationDim))
      Builder.CreateStore(ConstantInt::get(ST, 0), LocalIdGlobals[Dim]);

  K->addLocalSizeInitCode(WGLocalSizeX, WGLocalSizeY, WGLocalSizeZ);
}

void WholeFunctionVectorizationImpl::findLoadsOfGlobal(
    GlobalVariable *GV, std::vector<Instruction *> &Loads) {
  for (User *U : GV->users())
    if (auto *Load = dyn_cast<LoadInst>(U))
      if (Load->getFunction() == F)
        Loads.push_back(Load);
}

void WholeFunctionVectorizationImpl::initializeBlockMasks() {
  IRBuilder<> Builder(M->getContext());
  auto *MaskTy = FixedVectorType::get(Builder.getInt1Ty(), POCL_WFV_GANG_SIZE);
  for (BasicBlock &BB : *F) {
    Builder.SetInsertPoint(BB.getFirstInsertionPt());
    unsigned numPreds = std::distance(pred_begin(&BB), pred_end(&BB));
    if (numPreds == 0)
      BlockMasks[&BB] = Constant::getAllOnesValue(MaskTy);
    else
      BlockMasks[&BB] = Builder.CreatePHI(MaskTy, numPreds);
  }
}

void WholeFunctionVectorizationImpl::rewriteInstructions() {
  auto RewriteIdLoads = [&](ArrayRef<Instruction *> Loads,
                            GlobalVariable *VectorId) {
    for (Instruction *Load : Loads) {
      IRBuilder<> Builder(Load);
      Outputs[Load].valueOutput = Builder.CreateLoad(VectorST, VectorId);
    }
  };
  RewriteIdLoads(Analysis.LocalIdLoads, VectorizedLocalIdVar);
  RewriteIdLoads(Analysis.GlobalIdLoads, VectorizedGlobalIdVar);

  for (Instruction *I : Analysis.RewriteOrder)
    if (!Outputs.count(I))
      vectorizeInstruction(I);
}

void WholeFunctionVectorizationImpl::generateMasks() {
  IRBuilder<> Builder(M->getContext());

  // This is the second stage, which traverses the blocks in approximate order,
  // and fills out the masking. Generally, just use a phi node set to inherit
  // the right mask from the predecessor. In the case of loops, the
  // preprocessing in the first stage should avoid dependency cycles.
  auto updatePHI = [](PHINode *Phi, BasicBlock *BB, Value *V) -> bool {
    int idx = Phi->getBasicBlockIndex(BB);
    if (!V) {
      V = PoisonValue::get(Phi->getType());
    }

    if (idx < 0) {
      Phi->addIncoming(V, BB);
      return V != PoisonValue::get(Phi->getType());
    }
    if (Phi->getIncomingValue(idx) == V)
      return false;

    Phi->setIncomingValue(idx, V);
    return true;
  };

  Builder.SetInsertPoint(F->getEntryBlock().begin());

  std::deque<BasicBlock *> Worklist;
  for (BasicBlock *BB : successors(&F->getEntryBlock())) {
    Worklist.push_back(BB);
  }
  std::unordered_set<BasicBlock *> Visited;

  while (!Worklist.empty()) {
    BasicBlock *BB = Worklist.front();
    Worklist.pop_front();
    bool changed = false;

    IRBuilder<> Builder(&*BB->begin());
    PHINode *phi = dyn_cast<PHINode>(BlockMasks[BB]);
    if (!phi) {
      continue;
    }

    // For each predecessor, if it is loop exiting, then override the
    // inherited mask value to be the mask of the loop header (i.e. reset the
    // mask to the start of the loop) Otherwise, simply inherit the last
    // block's mask if not already set.

    for (BasicBlock *Pred : predecessors(BB)) {
      Value *Incoming = nullptr;
      for (Loop *L = LI.getLoopFor(Pred); L; L = L->getParentLoop()) {
        if (L->isLoopExiting(Pred) && !L->contains(BB) &&
            LoopMasks.count(L)) {
          Incoming = LoopMasks[L];
          break;
        }
      }
      if (Incoming) {
        changed |= updatePHI(phi, Pred, Incoming);
      }

      if (phi->getBasicBlockIndex(Pred) >= 0) {
        continue;
      }
      changed |= updatePHI(phi, Pred, BlockMasks[Pred]);
    }

    // Handle loop mask. At the exit of the loop, the mask should reset to the
    // mask value before the loop, requiring this additional work to maintain
    // that value
    for (Loop *L = LI.getLoopFor(BB); L; L = L->getParentLoop()) {
      // Assumes that each loop header only has one direct predecessor. If this
      // assumption breaks, change this to regenerate the phi clone if changed
      // == true instead.
      if (!Analysis.UnmaskedLoops.count(L) && LoopMasks.count(L) == 0 &&
          L->getHeader() == BB) {
        PHINode *phiClone = cast<PHINode>(phi->clone());
        for (BasicBlock *Pred : predecessors(BB)) {
          if (L->contains(Pred)) {
            phiClone->setIncomingValueForBlock(Pred, phiClone);
          }
        }
        LoopMasks[L] = phiClone;
        Builder.Insert(phiClone);
        changed = true;
        for (BasicBlock *LoopBB : L->getBlocks()) {
          Worklist.push_back(LoopBB);
        }
      }
    }
    // BlockMasks[BB] = phi;
    if (changed || Visited.count(BB) == 0) {
      for (BasicBlock *succ : successors(BB)) {
        Worklist.push_back(succ);
      }
    }
    Visited.insert(BB);
  }
}

void WholeFunctionVectorizationImpl::transformControlFlow() {
  IRBuilder<> Builder(M->getContext());

  // After setting up all the masks with the phi, we need to merge branches into
  // a single straight line path.

  // Rewrite nested forks before enclosing forks that may share their merge.
  llvm::stable_sort(BranchesToLinearize, [&](BranchInst *L, BranchInst *R) {
    return DT.getNode(L->getParent())->getLevel() >
           DT.getNode(R->getParent())->getLevel();
  });
  for (BranchInst *br : BranchesToLinearize) {
    BasicBlock *trueBB = br->getSuccessor(0);
    BasicBlock *falseBB = br->getSuccessor(1);

    BasicBlock *mergeBB = Analysis.BranchMerges.lookup(br);

    // In the case of divergent control flow conditioned on something that is dependent on a vectorized value,
    // we just take the value of the last loop (which is what pocl was already doing).
    if (!mergeBB) {
      Instruction *condInst = dyn_cast<Instruction>(br->getCondition());
      assert(condInst && Analysis.DependentInstructions.count(condInst) > 0 && "Condition must be an instruction in the graph");
      Builder.SetInsertPoint(br);

      Value *cond = Outputs[condInst].valueOutput;

      auto *VecTy = cast<FixedVectorType>(cond->getType());
      unsigned N = POCL_WFV_GANG_SIZE;

      // Convert the mask to an integer bitmask.
      Type *IntTy = Builder.getIntNTy(N);
      Value *Bits = Builder.CreateBitCast(BlockMasks[br->getParent()], IntTy);

      // Find the highest set bit.
      Value *LeadingZeros = Builder.CreateBinaryIntrinsic(
          Intrinsic::ctlz, Bits, Builder.getFalse());

      Value *LastIdx = Builder.CreateSub(
          ConstantInt::get(IntTy, N - 1),
          LeadingZeros);

      // Extract the boolean at that index.
      Value *newCond = Builder.CreateExtractElement(cond, LastIdx);
      br->setCondition(newCond);
      continue;
    }

    std::unordered_set<BasicBlock *> trueBBMergePreds;
    std::unordered_set<BasicBlock *> falseBBMergePreds;
    // find all immediate predecessors to the merge point that are on the path
    // from each branch
    for (BasicBlock *Pred : predecessors(mergeBB)) {
      if (Pred == mergeBB)
        continue;

      SmallPtrSet<BasicBlock *, 1> exclusionSet({mergeBB});
      // TODO: isPotentiallyReachable is not strict, which can lead to cases where a predecessor is believed to be reachable from both branches.
      // when it isn't. Note that in the case of a true positive, that a merge block predecessor is actually reachable from both branches, the
      // entire masking system is fundamentally incapable of handling it.
      if (isPotentiallyReachable(trueBB, Pred, &exclusionSet)) {
        trueBBMergePreds.insert(Pred);
      }
      if (isPotentiallyReachable(falseBB, Pred, &exclusionSet)) {
        falseBBMergePreds.insert(Pred);
      }
    }

    // For the false branch, we need to change the mask to the false predicate
    // mask.
    PHINode *falsePhiNode = cast<PHINode>(BlockMasks[falseBB]);
    Value *falseMask = falsePhiNode->getIncomingValueForBlock(br->getParent());
    falsePhiNode->removeIncomingValue(br->getParent(), false);

    // Then, we set up the true branch by rerouting the merge block predecessor
    // terminators to the beginning of the false branch. Then, we set the masks
    // for the false branch.

    // If the true branch has no blocks, then the branch block should point directly to the falsePhiNodes instead
    if (trueBBMergePreds.empty()) {
      trueBBMergePreds.insert(br->getParent());
      trueBB = falseBB;
    }
    PHINode *MergeMask = cast<PHINode>(BlockMasks[mergeBB]);

    for (BasicBlock *trueBBMergePred : trueBBMergePreds){
      BranchInst *mergePredBr =
          cast<BranchInst>(trueBBMergePred->getTerminator());
      for (int i = 0; i < mergePredBr->getNumSuccessors(); i++) {
        if (mergePredBr->getSuccessor(i) == mergeBB) {
          mergePredBr->setSuccessor(i, falseBB);
        }
      }
      MergeMask->removeIncomingValue(trueBBMergePred, false);
      falsePhiNode->addIncoming(falseMask, trueBBMergePred);
    }

    // Finally, for the mask for the merge block, we need to set them to the
    // correct values (that is, the mask before the predicate). If the false
    // branch has no blocks (i.e. points directly to the merge block), we set
    // the mask differently
    if (falseBBMergePreds.size() == 0) {
      for (BasicBlock *trueBBMergePred : trueBBMergePreds) {
        MergeMask->setIncomingValueForBlock(trueBBMergePred,
                                            BlockMasks[br->getParent()]);
      }
    } else {
      for (BasicBlock *falseBBMergePred : falseBBMergePreds) {
        MergeMask->setIncomingValueForBlock(falseBBMergePred,
                                            BlockMasks[br->getParent()]);
      }
    }

    Builder.SetInsertPoint(br);
    Builder.CreateBr(trueBB);
    br->eraseFromParent();
  }


}

void WholeFunctionVectorizationImpl::applyMasks() {
  // Guard scalarized operations that cannot run speculatively.
  SmallVector<Instruction *> Operations;
  for (Instruction &I : instructions(F))
    if (isa<StoreInst>(I) || GuardedLanes.count(&I))
      Operations.push_back(&I);

  for (Instruction *I : Operations) {
    BasicBlock *BB = I->getParent();
    if (!requiresMask(BB))
      continue;
    IRBuilder<> Builder(I);
    Value *Mask;
    auto Lane = GuardedLanes.find(I);
    if (Lane != GuardedLanes.end()) {
      Mask = Builder.CreateExtractElement(BlockMasks[BB], Lane->second);
    } else {
      Mask = Builder.CreateOrReduce(BlockMasks[BB]);
    }
    Instruction *ThenTerm = SplitBlockAndInsertIfThen(Mask, I, false);
    BasicBlock *ThenBB = ThenTerm->getParent();
    BasicBlock *TailBB = I->getParent();
    I->moveBefore(ThenTerm);
    if (!I->use_empty()) {
      Builder.SetInsertPoint(&TailBB->front());
      PHINode *Result = Builder.CreatePHI(I->getType(), 2);
      I->replaceAllUsesWith(Result);
      Result->addIncoming(I, ThenBB);
      Result->addIncoming(PoisonValue::get(I->getType()), BB);
    }
    BlockMasks[ThenBB] = BlockMasks[BB];
    BlockMasks[TailBB] = BlockMasks[BB];
  }

  for (auto &[maskedCall, maskIdx] : maskedCalls) {
    maskedCall->setArgOperand(maskIdx, BlockMasks[maskedCall->getParent()]);
  }
}

bool WholeFunctionVectorizationImpl::privatizeContext() {
  CreateBuilder(Builder, F->getEntryBlock());
  if (VectorizedGlobalIdVar != nullptr) {
    AllocaInst *VectorizedGlobalIdAlloca =
        Builder.CreateAlloca(VectorST, 0, GID_G_NAME_VECTORIZED);
    for (Function::iterator i = F->begin(), e = F->end(); i != e; ++i) {
      for (BasicBlock::iterator ii = i->begin(), ee = i->end(); ii != ee;
           ++ii) {
        ii->replaceUsesOfWith(VectorizedGlobalIdVar, VectorizedGlobalIdAlloca);
      }
    }
  }

  if (VectorizedLocalIdVar != nullptr) {
    AllocaInst *VectorizedLocalIdAlloca =
        Builder.CreateAlloca(VectorST, 0, LID_G_NAME_VECTORIZED);
    for (Function::iterator i = F->begin(), e = F->end(); i != e; ++i) {
      for (BasicBlock::iterator ii = i->begin(), ee = i->end(); ii != ee;
           ++ii) {
        ii->replaceUsesOfWith(VectorizedLocalIdVar, VectorizedLocalIdAlloca);
      }
    }
  }
  M->eraseGlobalVariable(VectorizedGlobalIdVar);
  M->eraseGlobalVariable(VectorizedLocalIdVar);

  return true;
}

static void eraseUsersRecursively(Value *V, Function &F) {
  SmallPtrSet<Instruction *, 32> ToErase;

  SmallVector<Value *, 32> Worklist{V};
  SmallPtrSet<Value *, 32> Visited;

  while (!Worklist.empty()) {
    Value *Cur = Worklist.pop_back_val();

    if (!Visited.insert(Cur).second)
      continue;

    for (User *U : Cur->users()) {
      auto *I = dyn_cast<Instruction>(U);
      if (I && I->getFunction() == &F) {
        Worklist.push_back(I);
        ToErase.insert(I);
      }
    }
  }

  for (Instruction *I : ToErase) {
    if (!I->use_empty())
      I->replaceAllUsesWith(PoisonValue::get(I->getType()));

    I->eraseFromParent();
  }
}

void WholeFunctionVectorizationImpl::applyVectorization() {
  initializeIds();
  initializeBlockMasks();
  rewriteInstructions();
  generateMasks();
  transformControlFlow();

  for (const auto &Entry : Outputs) {
    Instruction *Original = Entry.first;
    if (!Original->use_empty())
      Original->replaceAllUsesWith(PoisonValue::get(Original->getType()));
  }
  for (const auto &Entry : Outputs)
    Entry.first->eraseFromParent();

  eraseUsersRecursively(GlobalIdIterators[VectorizationDim], *F);
  eraseUsersRecursively(LocalIdIterators[VectorizationDim], *F);

  applyMasks();
}

llvm::PreservedAnalyses
WholeFunctionVectorization::run(llvm::Function &F,
                          llvm::FunctionAnalysisManager &AM) {
  if (!isKernelToProcess(F))
    return llvm::PreservedAnalyses::all();

  WorkitemHandlerType WIH = AM.getResult<WorkitemHandlerChooser>(F).WIH;
  if (WIH != WorkitemHandlerType::LOOPS)
    return llvm::PreservedAnalyses::all();

  auto &DT = AM.getResult<llvm::DominatorTreeAnalysis>(F);
  auto &PDT = AM.getResult<llvm::PostDominatorTreeAnalysis>(F);
  auto &LI = AM.getResult<llvm::LoopAnalysis>(F);
  auto &VUA = AM.getResult<VariableUniformityAnalysis>(F);

  llvm::PreservedAnalyses PAChanged = PreservedAnalyses::none();
  PAChanged.preserve<VariableUniformityAnalysis>();
  PAChanged.preserve<WorkitemHandlerChooser>();

  WholeFunctionVectorizationImpl WIL(DT, LI, PDT, VUA);
  // llvm::verifyFunction(F);

  return WIL.runOnFunction(F) ? PAChanged : PreservedAnalyses::all();
}

REGISTER_NEW_FPASS(PASS_NAME, PASS_CLASS, PASS_DESC);

} // namespace pocl
