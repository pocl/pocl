// Link-time generation of SPIR -> target builtin wrappers.
//
// Copyright (c) 2026 pocl developers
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

// Overview
// --------
//
// A program coming from SPIR-V (or SPIR) calls OpenCL builtins using
// SPIR-mangled names (Itanium mangling, SPIR address space numbers,
// e.g. _Z5frexpfPU3AS3i) and the SPIR calling convention, with plain
// (non-ABI-lowered) argument types. PoCL's kernel library implements the
// builtins as "_cl_"-prefixed functions, compiled by Clang for the target,
// i.e. mangled with the target's C++ ABI (Itanium or Microsoft, with
// OpenCL address space names) and with arguments lowered according to the
// target's calling convention (byval / sret / coerced to other types).
//
// For each such SPIR builtin, this generates a wrapper which:
//
// 1) finds the library function: both names are demangled into a
//    mangling-independent key (base name + OpenCL parameter types), see
//    getOpenCLBuiltinKey(). The library is indexed by base name first,
//    so only the overloads of the needed builtins are demangled.
//    The "_cl_"-prefixed builtins are preferred; library functions defined
//    under the unprefixed OpenCL name (e.g. get_global_id with Microsoft
//    mangling) are used if there's no prefixed one.
//
// 2) adapts the arguments and return value, purely by comparing the SPIR
//    declaration's LLVM signature with the library function's LLVM
//    signature and parameter attributes:
//      - same type:                          passed as is
//      - pointer vs pointer:                 addrspacecast
//      - library takes a pointer (byval or
//        indirect), SPIR passes a value:     spill to an alloca, pass it
//      - integers of different width:        zext / trunc
//      - other types of the same size:       bitcast
//      - other types of different size:      coerce through memory
//      - library has an sret parameter:      alloca, pass, load
//    No target ABI knowledge is needed: whatever Clang did when compiling
//    the library is visible in the library function's signature.
//
// The wrappers are "alwaysinline", so after inlining and SROA the
// temporaries disappear.

#include "SPIRWrappers.h"

#include "CompilerWarnings.h"
IGNORE_COMPILER_WARNING("-Wunused-parameter")
IGNORE_COMPILER_WARNING("-Wmaybe-uninitialized")

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/Demangle/ItaniumDemangle.h>
#include <llvm/Demangle/MicrosoftDemangle.h>
#include <llvm/Demangle/MicrosoftDemangleNodes.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/Allocator.h>
#include <llvm/TargetParser/Triple.h>

POP_COMPILER_DIAGS
POP_COMPILER_DIAGS

#include <string>
#include <utility>

using namespace llvm;

namespace pocl {

static constexpr StringRef LibPrefix = "_cl_";

/******************************************************************
 * Mangling-independent builtin keys
 *
 * Key grammar:
 *   key   := name "(" [type ("," type)*] ")"
 *   type  := scalar | "vec" N "<" scalar ">" | "ptr<" AS ">(" quals type ")"
 *            | other-name (images, samplers, events, enums...)
 *   quals := ["const "] ["volatile "] ["atomic "]
 *   AS    := private | global | constant | local | generic
 *            or, for targets whose Clang mangles target address space
 *            numbers (NVPTX, AMDGPU), the target address space number
 ******************************************************************/

namespace {

struct PointeeQuals {
  std::string AS;
  bool Const = false;
  bool Volatile = false;
  bool Atomic = false;

  std::string ptrKey(const std::string &Pointee) const {
    std::string R = "ptr<";
    R += AS;
    R += ">(";
    if (Const)
      R += "const ";
    if (Volatile)
      R += "volatile ";
    if (Atomic)
      R += "atomic ";
    R += Pointee;
    R += ")";
    return R;
  }
};

// Maps a builtin type name as printed by either demangler to the OpenCL
// type name. Clang mangles the 64-bit OpenCL (u)long as C++ (unsigned) long
// in both manglings, but accept (unsigned) long long / __int64 as well.
StringRef canonicalScalarName(StringRef Name) {
  return StringSwitch<StringRef>(Name)
      .Case("signed char", "char")
      .Case("unsigned char", "uchar")
      .Case("unsigned short", "ushort")
      .Case("unsigned int", "uint")
      .Case("long long", "long")
      .Case("unsigned long", "ulong")
      .Case("unsigned long long", "ulong")
      .Case("_Float16", "half")
      .Default(Name);
}

// Maps an OpenCL address space qualifier, as it appears in the mangled
// names, to the OpenCL address space name.
//   SPIR (Itanium):      AS1, AS2, AS3, AS4 (none = private)
//   Clang, target:       CLglobal, CLconstant, CLlocal, CLprivate, CLgeneric
std::string canonicalAddrSpace(StringRef AS) {
  if (AS.consume_front("CL"))
    return AS.str();
  return StringSwitch<std::string>(AS)
      .Case("AS0", "private")
      .Case("AS1", "global")
      .Case("AS2", "constant")
      .Case("AS3", "local")
      .Case("AS4", "generic")
      .Default("");
}

enum OpenCLAddrSpace { ASPrivate, ASGlobal, ASConstant, ASLocal, ASGeneric };

// Maps an OpenCL address space qualifier, as mangled with OpenCL address
// space names (Clang, CPU targets) or SPIR address space numbers, to
// the OpenCL address space. Returns -1 if unknown.
int openCLAddrSpace(StringRef Qual) {
  std::string Name = canonicalAddrSpace(Qual);
  return StringSwitch<int>(Name)
      .Case("private", ASPrivate)
      .Case("global", ASGlobal)
      .Case("constant", ASConstant)
      .Case("local", ASLocal)
      .Case("generic", ASGeneric)
      .Default(-1);
}

// The address space mangling of the kernel library's target.
// Clang mangles OpenCL address spaces as names ("U8CLglobal") on targets
// where all OpenCL address spaces map to the same target address space
// (CPUs), and as target address space numbers ("U3AS1") on targets with
// a real address space map. For the latter, the key uses the target address
// space number, so that OpenCL address spaces which the target maps to
// the same address space (e.g. private and generic on NVPTX) are matched
// to the same library function.
struct TargetAddrSpaces {
  bool Numbered = false;
  // the target address space of private, global, constant, local, generic
  unsigned Number[5] = {0, 1, 2, 3, 4};
};

TargetAddrSpaces getTargetAddrSpaces(const Triple &T) {
  TargetAddrSpaces R;
  if (T.isNVPTX()) {
    R.Numbered = true;
    R.Number[ASPrivate] = 0;
    R.Number[ASGlobal] = 1;
    R.Number[ASConstant] = 4;
    R.Number[ASLocal] = 3;
    R.Number[ASGeneric] = 0;
  } else if (T.isAMDGPU()) {
    R.Numbered = true;
    R.Number[ASPrivate] = 5;
    R.Number[ASGlobal] = 1;
    R.Number[ASConstant] = 4;
    R.Number[ASLocal] = 3;
    R.Number[ASGeneric] = 0;
  }
  return R;
}

// How to interpret the address spaces of one mangled name.
struct KeyContext {
  TargetAddrSpaces Target;
  // The name comes from the library (mangled for Target), rather than
  // from a SPIR program (SPIR address space numbers).
  bool LibraryName;

  // Returns the key token for an address space qualifier
  // (empty = no qualifier printed), or "" if unknown.
  std::string addrSpaceToken(StringRef Qual) const {
    if (LibraryName && Target.Numbered) {
      if (Qual.empty())
        return "0";
      if (Qual.consume_front("AS")) {
        unsigned N;
        return Qual.getAsInteger(10, N) ? "" : std::to_string(N);
      }
    }
    int AS = Qual.empty() ? ASPrivate : openCLAddrSpace(Qual);
    if (AS < 0)
      return "";
    if (Target.Numbered)
      return std::to_string(Target.Number[AS]);
    return canonicalAddrSpace(Qual.empty() ? "CLprivate" : Qual);
  }
};

/******************************************************************
 * Itanium
 ******************************************************************/

namespace itd = llvm::itanium_demangle;

class ItaniumNodeAllocator {
  BumpPtrAllocator Alloc;

public:
  template <typename T, typename... Args> T *makeNode(Args &&...A) {
    return new (Alloc.Allocate(sizeof(T), alignof(T)))
        T(std::forward<Args>(A)...);
  }
  void *allocateNodeArray(size_t Sz) {
    return Alloc.Allocate(sizeof(itd::Node *) * Sz, alignof(itd::Node *));
  }
};

// Clang's Itanium mangler quirk: a pointer to an unqualified type in the
// private address space has a pointee type "__private T" which is mangled
// as just "T" when the private AS is not printed (e.g. SPIR), but Clang still
// adds the invisible qualified type as a substitution candidate.
// E.g. SPIR "...PU3AS1VU7_AtomicdPdd12memory_orderS4_": S4_ is memory_order
// only if "Pd" adds two candidates. The SPIR-V translator does the same.
// LLVM's demangler doesn't know this and fails on (or misinterprets) later
// substitutions, so add the extra candidate here. If any qualifier is
// printed (CV or vendor, e.g. "PU9CLprivatef" or "PKf"), it is part of
// the same qualified type and there's no extra candidate.
struct ItaniumParser
    : itd::AbstractManglingParser<ItaniumParser, ItaniumNodeAllocator> {
  using Base = itd::AbstractManglingParser<ItaniumParser, ItaniumNodeAllocator>;
  using Base::Base;

  itd::Node *parseType() {
    char Next = look(1);
    if (look() == 'P' && Next != 'U' && Next != 'K' && Next != 'V' &&
        Next != 'r') {
      ++First;
      itd::Node *Pointee = Base::parseType();
      if (Pointee == nullptr)
        return nullptr;
      Subs.push_back(Pointee);
      itd::Node *Ptr = make<itd::PointerType>(Pointee);
      if (Ptr != nullptr)
        Subs.push_back(Ptr);
      return Ptr;
    }
    return Base::parseType();
  }
};

StringRef toRef(std::string_view S) { return StringRef(S.data(), S.size()); }

std::string itaniumTypeKey(const itd::Node *N, const KeyContext &C);

// Strips the qualifiers (CV, vendor = address space / _Atomic) of a pointee,
// recording them into Q. Returns the unqualified type, or null on error.
const itd::Node *stripItaniumQuals(const itd::Node *N, PointeeQuals &Q,
                                   const KeyContext &C) {
  while (N) {
    if (N->getKind() == itd::Node::KQualType) {
      const auto *QT = static_cast<const itd::QualType *>(N);
      Q.Const |= (QT->getQuals() & itd::QualConst) != 0;
      Q.Volatile |= (QT->getQuals() & itd::QualVolatile) != 0;
      N = QT->getChild();
    } else if (N->getKind() == itd::Node::KVendorExtQualType) {
      const auto *VQ = static_cast<const itd::VendorExtQualType *>(N);
      StringRef Ext = toRef(VQ->getExt());
      if (Ext == "_Atomic") {
        Q.Atomic = true;
      } else {
        std::string AS = C.addrSpaceToken(Ext);
        if (AS.empty() || !Q.AS.empty())
          return nullptr;
        Q.AS = AS;
      }
      N = VQ->getTy();
    } else {
      return N;
    }
  }
  return nullptr;
}

std::string itaniumTypeKey(const itd::Node *N, const KeyContext &C) {
  if (N == nullptr)
    return "";
  switch (N->getKind()) {
  case itd::Node::KNameType:
    return canonicalScalarName(
               toRef(static_cast<const itd::NameType *>(N)->getName()))
        .str();
  case itd::Node::KVectorType: {
    const auto *VT = static_cast<const itd::VectorType *>(N);
    const itd::Node *Dim = VT->getDimension();
    if (Dim == nullptr || Dim->getKind() != itd::Node::KNameType)
      return "";
    std::string Elt = itaniumTypeKey(VT->getBaseType(), C);
    if (Elt.empty())
      return "";
    return "vec" +
           std::string(static_cast<const itd::NameType *>(Dim)->getName()) +
           "<" + Elt + ">";
  }
  case itd::Node::KPointerType: {
    PointeeQuals Q;
    const itd::Node *Pointee = stripItaniumQuals(
        static_cast<const itd::PointerType *>(N)->getPointee(), Q, C);
    std::string PK = itaniumTypeKey(Pointee, C);
    if (PK.empty())
      return "";
    if (Q.AS.empty())
      Q.AS = C.addrSpaceToken("");
    return Q.ptrKey(PK);
  }
  default:
    return "";
  }
}

// Returns "name(params)" for a plain (non-nested, non-template) function.
std::string itaniumFunctionKey(StringRef Mangled, const KeyContext &C) {
  ItaniumParser P(Mangled.begin(), Mangled.end());
  const itd::Node *AST = P.parse();
  if (AST == nullptr || AST->getKind() != itd::Node::KFunctionEncoding)
    return "";
  const auto *FE = static_cast<const itd::FunctionEncoding *>(AST);
  const itd::Node *Name = FE->getName();
  if (Name == nullptr || Name->getKind() != itd::Node::KNameType)
    return "";
  StringRef Base = toRef(static_cast<const itd::NameType *>(Name)->getName());
  Base.consume_front(LibPrefix);

  std::string Key = Base.str() + "(";
  bool First = true;
  for (const itd::Node *Param : FE->getParams()) {
    std::string PK = itaniumTypeKey(Param, C);
    if (PK.empty())
      return "";
    if (!First)
      Key += ",";
    Key += PK;
    First = false;
  }
  Key += ")";
  return Key;
}

/******************************************************************
 * Microsoft
 ******************************************************************/

namespace msd = llvm::ms_demangle;

// Returns the last identifier of a qualified name, or null.
const msd::IdentifierNode *lastIdentifier(const msd::QualifiedNameNode *QN) {
  if (QN == nullptr || QN->Components == nullptr ||
      QN->Components->Count == 0)
    return nullptr;
  const msd::Node *Last = QN->Components->Nodes[QN->Components->Count - 1];
  if (Last->kind() != msd::NodeKind::NamedIdentifier)
    return nullptr;
  return static_cast<const msd::IdentifierNode *>(Last);
}

StringRef identifierName(const msd::IdentifierNode *Id) {
  return toRef(static_cast<const msd::NamedIdentifierNode *>(Id)->Name);
}

// The I-th template argument of a tag type such as __clang::__vector<T, N>.
const msd::Node *templateArg(const msd::IdentifierNode *Id, size_t I) {
  if (Id->TemplateParams == nullptr || Id->TemplateParams->Count <= I)
    return nullptr;
  return Id->TemplateParams->Nodes[I];
}

// Returns true for the (TypeNode-derived) node kinds that can appear in
// OpenCL builtin signatures. Note: NodeKind::TypeStart/TypeEnd only exist
// since LLVM 21, so check the kinds explicitly.
bool isMSType(const msd::Node *N) {
  if (N == nullptr)
    return false;
  switch (N->kind()) {
  case msd::NodeKind::PrimitiveType:
  case msd::NodeKind::PointerType:
  case msd::NodeKind::TagType:
    return true;
  default:
    return false;
  }
}

std::string msTypeKey(const msd::Node *N, const KeyContext &C);

// Key of a type rendered as a string by the demangler. When a template
// instance name (e.g. "__vector<float, 2>") is repeated in a mangled name,
// it's encoded as a back-reference, and LLVM's Microsoft demangler then
// only keeps the rendered name, not the template argument nodes, e.g.
//   "union __clang::__vector<int, 2>"
//   "struct __clang::_ASCLglobal<struct __clang::_Atomic<long> volatile>"
// Q receives the pointee qualifiers if this is a pointee type
// (_AS<name> and _Atomic templates, const/volatile).
std::string renderedTypeKey(StringRef S, PointeeQuals *Q,
                            const KeyContext &C) {
  PointeeQuals Ignored;
  if (Q == nullptr)
    Q = &Ignored;
  S = S.trim();
  while (true) {
    if (S.consume_back(" const") || S.consume_front("const "))
      Q->Const = true;
    else if (S.consume_back(" volatile") || S.consume_front("volatile "))
      Q->Volatile = true;
    else
      break;
    S = S.trim();
  }
  for (StringRef Tag : {"struct ", "union ", "class ", "enum "})
    if (S.consume_front(Tag))
      break;
  S.consume_front("__clang::");

  size_t Lt = S.find('<');
  if (Lt == StringRef::npos) {
    StringRef Name = StringSwitch<StringRef>(S)
                         .Case("__int64", "long")
                         .Case("unsigned __int64", "ulong")
                         .Case("_Half", "half")
                         .Default(canonicalScalarName(S));
    return Name.str();
  }
  StringRef Name = S.substr(0, Lt);
  StringRef Args = S.substr(Lt + 1);
  if (!Args.consume_back(">"))
    return "";
  if (Name == "__vector") {
    size_t Comma = Args.rfind(',');
    if (Comma == StringRef::npos)
      return "";
    std::string EK = renderedTypeKey(Args.substr(0, Comma), nullptr, C);
    if (EK.empty())
      return "";
    return "vec" + Args.substr(Comma + 1).trim().str() + "<" + EK + ">";
  }
  if (Q == &Ignored)
    return "";
  if (Name == "_Atomic") {
    Q->Atomic = true;
    return renderedTypeKey(Args, Q, C);
  }
  if (Name.consume_front("_AS")) {
    std::string AS = C.addrSpaceToken(Name);
    if (AS.empty() || !Q->AS.empty())
      return "";
    Q->AS = AS;
    return renderedTypeKey(Args, Q, C);
  }
  return "";
}

// Returns the key of a pointee type, recording its qualifiers into Q:
// CV qualifiers and Clang's __clang::_AS<name><T> and __clang::_Atomic<T>
// wrapper templates.
std::string msPointeeKey(const msd::Node *N, PointeeQuals &Q,
                         const KeyContext &C) {
  while (isMSType(N)) {
    const auto *T = static_cast<const msd::TypeNode *>(N);
    Q.Const |= (T->Quals & msd::Q_Const) != 0;
    Q.Volatile |= (T->Quals & msd::Q_Volatile) != 0;
    if (N->kind() != msd::NodeKind::TagType)
      return msTypeKey(N, C);
    const msd::IdentifierNode *Id =
        lastIdentifier(static_cast<const msd::TagTypeNode *>(N)->QualifiedName);
    if (Id == nullptr)
      return "";
    StringRef Name = identifierName(Id);
    if (Name.contains('<'))
      return renderedTypeKey(Name, &Q, C);
    if (Name == "_Atomic") {
      Q.Atomic = true;
    } else if (Name.consume_front("_AS")) {
      std::string AS = C.addrSpaceToken(Name);
      if (AS.empty() || !Q.AS.empty())
        return "";
      Q.AS = AS;
    } else {
      return msTypeKey(N, C);
    }
    N = templateArg(Id, 0);
  }
  return "";
}

std::string msTypeKey(const msd::Node *N, const KeyContext &C) {
  if (!isMSType(N))
    return "";
  switch (N->kind()) {
  case msd::NodeKind::PrimitiveType: {
    switch (static_cast<const msd::PrimitiveTypeNode *>(N)->PrimKind) {
    case msd::PrimitiveKind::Void:
      return "void";
    case msd::PrimitiveKind::Bool:
      return "bool";
    case msd::PrimitiveKind::Char:
    case msd::PrimitiveKind::Schar:
      return "char";
    case msd::PrimitiveKind::Uchar:
      return "uchar";
    case msd::PrimitiveKind::Short:
      return "short";
    case msd::PrimitiveKind::Ushort:
      return "ushort";
    case msd::PrimitiveKind::Int:
      return "int";
    case msd::PrimitiveKind::Uint:
      return "uint";
    case msd::PrimitiveKind::Long:
    case msd::PrimitiveKind::Int64:
      return "long";
    case msd::PrimitiveKind::Ulong:
    case msd::PrimitiveKind::Uint64:
      return "ulong";
    case msd::PrimitiveKind::Float:
      return "float";
    case msd::PrimitiveKind::Double:
      return "double";
    default:
      return "";
    }
  }
  case msd::NodeKind::TagType: {
    const msd::IdentifierNode *Id =
        lastIdentifier(static_cast<const msd::TagTypeNode *>(N)->QualifiedName);
    if (Id == nullptr)
      return "";
    StringRef Name = identifierName(Id);
    if (Name.contains('<'))
      return renderedTypeKey(Name, nullptr, C);
    if (Name == "_Half")
      return "half";
    if (Name == "__vector") {
      const msd::Node *Elt = templateArg(Id, 0);
      const msd::Node *Dim = templateArg(Id, 1);
      if (Dim == nullptr || Dim->kind() != msd::NodeKind::IntegerLiteral)
        return "";
      std::string EK = msTypeKey(Elt, C);
      if (EK.empty())
        return "";
      return "vec" +
             std::to_string(
                 static_cast<const msd::IntegerLiteralNode *>(Dim)->Value) +
             "<" + EK + ">";
    }
    if (Id->TemplateParams != nullptr)
      return "";
    // Images, samplers, events, enums (memory_order...) etc.
    return Name.str();
  }
  case msd::NodeKind::PointerType: {
    const msd::Node *Pointee =
        static_cast<const msd::PointerTypeNode *>(N)->Pointee;
    // OpenCL opaque types (images, samplers, events...) are mangled as
    // pointers to structs in the Microsoft ABI; Itanium has no pointer.
    if (Pointee && Pointee->kind() == msd::NodeKind::TagType) {
      const msd::IdentifierNode *Id = lastIdentifier(
          static_cast<const msd::TagTypeNode *>(Pointee)->QualifiedName);
      if (Id && identifierName(Id).starts_with("ocl_"))
        return identifierName(Id).str();
    }
    PointeeQuals Q;
    std::string PK = msPointeeKey(Pointee, Q, C);
    if (PK.empty())
      return "";
    if (Q.AS.empty())
      Q.AS = C.addrSpaceToken("");
    return Q.ptrKey(PK);
  }
  default:
    return "";
  }
}

std::string msFunctionKey(StringRef Mangled, const KeyContext &C) {
  msd::Demangler D;
  std::string_view SV(Mangled.data(), Mangled.size());
  msd::SymbolNode *S = D.parse(SV);
  if (D.Error || S == nullptr || S->kind() != msd::NodeKind::FunctionSymbol)
    return "";
  const auto *FS = static_cast<const msd::FunctionSymbolNode *>(S);
  if (FS->Name == nullptr || FS->Name->Components == nullptr ||
      FS->Name->Components->Count != 1)
    return "";
  const msd::IdentifierNode *Id = lastIdentifier(FS->Name);
  if (Id == nullptr || FS->Signature == nullptr)
    return "";
  StringRef Base = identifierName(Id);
  Base.consume_front(LibPrefix);

  std::string Key = Base.str() + "(";
  const msd::NodeArrayNode *Params = FS->Signature->Params;
  for (size_t I = 0; Params != nullptr && I < Params->Count; ++I) {
    std::string PK = msTypeKey(Params->Nodes[I], C);
    if (PK.empty())
      return "";
    // "f(void)" is mangled with a single void parameter
    if (PK == "void" && Params->Count == 1)
      break;
    if (I)
      Key += ",";
    Key += PK;
  }
  Key += ")";
  return Key;
}

/******************************************************************
 * Cheap base name extraction, used for indexing the library
 ******************************************************************/

// Returns the (unqualified) function name of an Itanium or Microsoft mangled
// name, or an empty string if it's not a plain global function.
StringRef mangledBaseName(StringRef Mangled) {
  if (Mangled.consume_front("_Z")) {
    unsigned Len = 0;
    if (Mangled.consumeInteger(10, Len) || Len == 0 || Len > Mangled.size())
      return "";
    return Mangled.substr(0, Len);
  }
  if (Mangled.consume_front("?")) {
    size_t End = Mangled.find("@@");
    if (End == StringRef::npos || Mangled.substr(0, End).contains('@'))
      return "";
    return Mangled.substr(0, End);
  }
  return "";
}

/******************************************************************
 * Library index
 ******************************************************************/

std::string builtinKey(StringRef MangledName, const KeyContext &C) {
  if (MangledName.starts_with("_Z"))
    return itaniumFunctionKey(MangledName, C);
  if (MangledName.starts_with("?"))
    return msFunctionKey(MangledName, C);
  return "";
}

// Indexes the library functions by base name. Both the "_cl_"-prefixed
// builtins and the unprefixed functions are indexed: some builtins
// (work-item functions, barrier, work_group_* collectives...) are defined
// without the prefix, under their OpenCL name mangled for the target. With
// Itanium mangling such a function already has the SPIR name, but e.g. with
// Microsoft mangling it needs a wrapper too.
class LibraryIndex {
  // base name (without _cl_) -> (rank, library function) sorted by rank
  StringMap<SmallVector<std::pair<unsigned, const Function *>, 4>> ByName;
  DenseMap<const Function *, std::string> Keys;
  KeyContext LibCtx;

public:
  LibraryIndex(const Module &Lib, const TargetAddrSpaces &T)
      : LibCtx{T, /*LibraryName=*/true} {
    for (const Function &F : Lib) {
      StringRef Base = mangledBaseName(F.getName());
      if (Base.empty())
        continue;
      bool Prefixed = Base.consume_front(LibPrefix);
      // Prefer definitions, then the prefixed functions.
      unsigned Rank = (F.isDeclaration() ? 2 : 0) + (Prefixed ? 0 : 1);
      auto &Vec = ByName[Base];
      auto It = llvm::find_if(
          Vec, [Rank](const auto &E) { return E.first > Rank; });
      Vec.insert(It, {Rank, &F});
    }
  }

  const Function *lookup(StringRef BaseName, const std::string &Key) {
    auto It = ByName.find(BaseName);
    if (It == ByName.end())
      return nullptr;
    for (const auto &[Rank, F] : It->second) {
      auto KI = Keys.find(F);
      if (KI == Keys.end())
        KI = Keys.try_emplace(F, builtinKey(F->getName(), LibCtx)).first;
      if (KI->second == Key)
        return F;
    }
    return nullptr;
  }
};

/******************************************************************
 * Wrapper body generation
 ******************************************************************/

class WrapperBuilder {
  Function *Wrapper;
  const Function *LibF;
  const DataLayout &DL;
  IRBuilder<> B;
  IRBuilder<> AllocaB;
  std::string &Log;

  Value *createTemp(Type *Ty, MaybeAlign MinAlign = std::nullopt) {
    AllocaInst *A = AllocaB.CreateAlloca(Ty, DL.getAllocaAddrSpace());
    Align Al = DL.getPrefTypeAlign(Ty);
    if (MinAlign && *MinAlign > Al)
      Al = *MinAlign;
    A->setAlignment(Al);
    return A;
  }

  // Converts V to DstTy, where both types represent the same OpenCL type.
  // Returns null if that's not possible (e.g. unsized types).
  Value *coerce(Value *V, Type *DstTy) {
    if (V == nullptr)
      return nullptr;
    Type *SrcTy = V->getType();
    if (SrcTy == DstTy)
      return V;
    if (SrcTy->isPointerTy() && DstTy->isPointerTy())
      return B.CreateAddrSpaceCast(V, DstTy);
    if (SrcTy->isPointerTy() || DstTy->isPointerTy() || !SrcTy->isSized() ||
        !DstTy->isSized())
      return nullptr;
    if (SrcTy->isIntegerTy() && DstTy->isIntegerTy())
      return B.CreateZExtOrTrunc(V, DstTy);
    if (!SrcTy->isAggregateType() && !DstTy->isAggregateType() &&
        DL.getTypeSizeInBits(SrcTy) == DL.getTypeSizeInBits(DstTy))
      return B.CreateBitCast(V, DstTy);
    // Coerce through memory, like Clang does for e.g. <3 x i8> <-> i32.
    Type *TmpTy = DL.getTypeAllocSize(SrcTy) >= DL.getTypeAllocSize(DstTy)
                      ? SrcTy
                      : DstTy;
    Value *Tmp = createTemp(TmpTy, DL.getPrefTypeAlign(SrcTy) >
                                           DL.getPrefTypeAlign(DstTy)
                                       ? DL.getPrefTypeAlign(SrcTy)
                                       : DL.getPrefTypeAlign(DstTy));
    B.CreateStore(V, Tmp);
    return B.CreateLoad(DstTy, Tmp);
  }

  // Passes V in memory (byval or indirectly) as a pointer of PtrTy.
  Value *passInMemory(Value *V, Type *MemTy, MaybeAlign Al, Type *PtrTy) {
    if (V == nullptr || !MemTy->isSized())
      return nullptr;
    Value *Tmp = createTemp(MemTy, Al);
    B.CreateStore(V, Tmp);
    return coerce(Tmp, PtrTy);
  }

  bool fail(const Twine &Msg) {
    Log.append(("SPIR wrapper for " + Wrapper->getName() + ": " + Msg + "\n")
                   .str());
    return false;
  }

public:
  WrapperBuilder(Function *W, const Function *L, std::string &Log)
      : Wrapper(W), LibF(L), DL(W->getParent()->getDataLayout()),
        B(W->getContext()), AllocaB(W->getContext()), Log(Log) {}

  bool build() {
    Module &M = *Wrapper->getParent();
    LLVMContext &C = M.getContext();
    FunctionType *LibTy = LibF->getFunctionType();
    FunctionType *SpirTy = Wrapper->getFunctionType();

    // A declaration of the library function, which the linker then fills.
    Function *Callee = M.getFunction(LibF->getName());
    if (Callee == nullptr) {
      Callee = Function::Create(LibTy, GlobalValue::ExternalLinkage,
                                LibF->getName(), M);
      Callee->copyAttributesFrom(LibF);
    } else if (Callee->getFunctionType() != LibTy) {
      return fail("type mismatch of an existing " + LibF->getName());
    }

    BasicBlock *Entry = BasicBlock::Create(C, "entry", Wrapper);
    AllocaB.SetInsertPoint(Entry);
    BasicBlock *Body = BasicBlock::Create(C, "body", Wrapper);
    B.SetInsertPoint(Body);

    AttributeList LibAttrs = LibF->getAttributes();
    SmallVector<Value *, 8> Args;
    SmallVector<AttributeSet, 8> ArgAttrs;
    Value *SRetTmp = nullptr;
    Type *SRetTy = nullptr;
    unsigned SpirArg = 0;

    for (unsigned I = 0; I < LibTy->getNumParams(); ++I) {
      Type *LibParamTy = LibTy->getParamType(I);
      // Drop noundef: coerced values may contain undefined padding bits.
      AttrBuilder AB(C, LibAttrs.getParamAttrs(I));
      AB.removeAttribute(Attribute::NoUndef);
      ArgAttrs.push_back(AttributeSet::get(C, AB));

      if (LibF->hasParamAttribute(I, Attribute::StructRet)) {
        if (SRetTmp != nullptr)
          return fail("multiple sret parameters");
        SRetTy = LibF->getParamStructRetType(I);
        SRetTmp = createTemp(SRetTy, LibF->getParamAlign(I));
        Args.push_back(coerce(SRetTmp, LibParamTy));
        continue;
      }

      if (SpirArg >= SpirTy->getNumParams())
        return fail("library function " + LibF->getName() +
                    " has more parameters");
      Value *A = Wrapper->getArg(SpirArg++);
      Type *ATy = A->getType();

      Value *Arg;
      if (Type *ByValTy = LibF->getParamByValType(I)) {
        Arg = passInMemory(coerce(A, ByValTy), ByValTy,
                           LibF->getParamAlign(I), LibParamTy);
      } else if (LibParamTy->isPointerTy() && !ATy->isPointerTy()) {
        // passed indirectly, without byval (e.g. AArch64 large vectors)
        Arg = passInMemory(A, ATy, std::nullopt, LibParamTy);
      } else {
        Arg = coerce(A, LibParamTy);
      }
      if (Arg == nullptr)
        return fail("can't convert argument " + Twine(SpirArg - 1) +
                    " for " + LibF->getName());
      Args.push_back(Arg);
    }
    if (SpirArg != SpirTy->getNumParams())
      return fail("library function " + LibF->getName() +
                  " has fewer parameters");

    AttrBuilder RetAB(C, LibAttrs.getRetAttrs());
    RetAB.removeAttribute(Attribute::NoUndef);

    CallInst *Call = B.CreateCall(Callee, Args);
    Call->setCallingConv(LibF->getCallingConv());
    Call->setAttributes(AttributeList::get(C, AttributeSet(),
                                           AttributeSet::get(C, RetAB),
                                           ArgAttrs));

    Type *RetTy = SpirTy->getReturnType();
    if (RetTy->isVoidTy()) {
      B.CreateRetVoid();
    } else if (Call->getType()->isVoidTy() && SRetTmp == nullptr) {
      return fail("library function " + LibF->getName() + " returns void");
    } else {
      Value *Ret = SRetTmp ? coerce(B.CreateLoad(SRetTy, SRetTmp), RetTy)
                           : coerce(Call, RetTy);
      if (Ret == nullptr)
        return fail("can't convert the return value of " + LibF->getName());
      B.CreateRet(Ret);
    }

    AllocaB.CreateBr(Body);

    Wrapper->removeFnAttr(Attribute::NoInline);
    Wrapper->removeFnAttr(Attribute::OptimizeNone);
    Wrapper->addFnAttr(Attribute::AlwaysInline);
    Wrapper->addFnAttr(Attribute::NoUnwind);
    // e.g. barrier: the wrapper must not be moved / duplicated either
    if (LibF->hasFnAttribute(Attribute::Convergent))
      Wrapper->addFnAttr(Attribute::Convergent);
    if (LibF->hasFnAttribute(Attribute::NoDuplicate))
      Wrapper->addFnAttr(Attribute::NoDuplicate);
    return true;
  }
};

} // anonymous namespace

std::string getOpenCLBuiltinKey(StringRef MangledName, StringRef LibTriple,
                                bool LibraryName) {
  KeyContext C{getTargetAddrSpaces(Triple(LibTriple)), LibraryName};
  return builtinKey(MangledName, C);
}

int generateSPIRWrappers(Module &Program, const Module &Lib,
                         StringSet<> &DeclaredFunctions, std::string &Log) {
  SmallVector<Function *, 64> Candidates;
  for (const auto &Entry : DeclaredFunctions) {
    StringRef Name = Entry.getKey();
    if (!Name.starts_with("_Z"))
      continue;
    Function *F = Program.getFunction(Name);
    if (F == nullptr || !F->isDeclaration())
      continue;
    const Function *LibF = Lib.getFunction(Name);
    if (LibF != nullptr && !LibF->isDeclaration())
      continue;
    Candidates.push_back(F);
  }
  if (Candidates.empty())
    return 0;

  TargetAddrSpaces Target = getTargetAddrSpaces(Triple(Lib.getTargetTriple()));
  KeyContext SPIRCtx{Target, /*LibraryName=*/false};
  LibraryIndex Index(Lib, Target);
  int Generated = 0;
  for (Function *F : Candidates) {
    StringRef Base = mangledBaseName(F->getName());
    if (Base.empty())
      continue;
    std::string Key = builtinKey(F->getName(), SPIRCtx);
    if (Key.empty())
      continue;
    const Function *LibF = Index.lookup(Base, Key);
    if (LibF == nullptr)
      continue; // reported as an unresolved symbol by the linker

    // On failure, leave F undefined; the linker reports it as unresolved.
    WrapperBuilder WB(F, LibF, Log);
    if (!WB.build()) {
      F->deleteBody();
      continue;
    }
    DeclaredFunctions.insert(LibF->getName());
    ++Generated;
  }
  return Generated;
}

} // namespace pocl
