// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include "c_api.h"
#include "Passes.hpp"
#include "Trait.hpp"
#include "TraitAttributes.hpp"
#include "TraitOps.hpp"
#include "TraitTypes.hpp"
#include <mlir/CAPI/IR.h>
#include <mlir/CAPI/Pass.h>
#include <mlir/CAPI/Support.h>
#include <mlir/CAPI/Wrap.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Pass/PassRegistry.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/SymbolTable.h>

using namespace mlir;
using namespace mlir::trait;

/// Unwrap an array into owned storage for a builder. Empty arrays may be null.
template <typename T>
static auto unwrapArray(T *elements, intptr_t count) {
  SmallVector<decltype(unwrap(*elements))> storage;
  if (count > 0)
    (void)unwrapList(count, elements, storage);
  return storage;
}

/// Points `builder` where the next member function of `owner` stands: after
/// `owner` and the member functions already standing directly after it, which
/// keeps them in the order they were added. A detached `owner` leaves the
/// builder with no insertion point, so the function is created detached.
static void insertAfterMembers(OpBuilder &builder, Operation *owner,
                               llvm::function_ref<bool(StringAttr)> isMember) {
  if (!owner->getBlock())
    return;
  Operation *last = owner;
  while (Operation *next = last->getNextNode()) {
    auto function = dyn_cast<func::FuncOp>(next);
    if (!function || !isMember(function.getSymNameAttr()))
      break;
    last = next;
  }
  builder.setInsertionPointAfter(last);
}

extern "C" {

void traitRegisterDialect(MlirContext context) {
  unwrap(context)->loadDialect<TraitDialect>();
}

void traitRegisterPasses(void) {
  // The pass registry refuses a pipeline registered twice, so the registration
  // runs once per process however often this is called.
  static const bool registered = [] {
    PassRegistration<VerifyAcyclicTraitsPass>();
    PassRegistration<InstantiateMonomorphsPass>();
    PassRegistration<ErasePolymorphsPass>();
    // Monomorphization as a whole is a pipeline, not a pass: instantiate the
    // monomorphs each trait call needs, then erase the residual polymorphism
    // and collect the templates nothing names. A registered pipeline name
    // resolves before a pass name, so a row spelling `monomorphize-trait` runs
    // both.
    PassPipelineRegistration<>(
        "monomorphize-trait",
        "Instantiate monomorphs for trait calls, then erase all polymorphs and "
        "collect the templates nothing names.",
        [](OpPassManager &pm) {
          pm.addPass(createInstantiateMonomorphsPass());
          pm.addPass(createErasePolymorphsPass());
        });
    return true;
  }();
  (void)registered;
}

MlirPass traitCreateInstantiateMonomorphsPass() {
  return wrap(createInstantiateMonomorphsPass().release());
}

MlirPass traitCreateErasePolymorphsPass() {
  return wrap(createErasePolymorphsPass().release());
}

MlirAttribute traitTraitApplicationAttrGet(MlirContext wrappedCtx,
                                           MlirStringRef traitName,
                                           MlirType* typeArgs, intptr_t numTypeArgs) {
  MLIRContext *ctx = unwrap(wrappedCtx);
  OpBuilder builder(ctx);

  auto typeArgsAttr = builder.getTypeArrayAttr(unwrapArray(typeArgs, numTypeArgs));

  auto traitRef = FlatSymbolRefAttr::get(
    ctx, StringRef(traitName.data, traitName.length)
  );

  return wrap(TraitApplicationAttr::get(ctx, traitRef, typeArgsAttr));
}

bool traitAttributeIsATraitApplication(MlirAttribute attribute) {
  return isa<TraitApplicationAttr>(unwrap(attribute));
}

MlirType traitPolyTypeGet(MlirContext wrappedCtx, unsigned int label) {
  return wrap(PolyType::get(unwrap(wrappedCtx), label));
}

MlirType traitClaimTypeGet(MlirContext wrappedCtx,
                           MlirAttribute wrappedPredicate) {
  MLIRContext* ctx = unwrap(wrappedCtx);
  auto claim = ClaimType::getChecked(
      [&] { return emitError(UnknownLoc::get(ctx)); }, ctx,
      unwrap(wrappedPredicate), /*proof=*/FlatSymbolRefAttr());
  return wrap(claim);
}

MlirType traitClaimTypeWithApplication(MlirType wrappedClaimType,
                                       MlirAttribute wrappedTraitApp) {
  ClaimType claimType = dyn_cast<ClaimType>(unwrap(wrappedClaimType));
  TraitApplicationAttr traitApp = dyn_cast<TraitApplicationAttr>(unwrap(wrappedTraitApp));
  if (!claimType || !traitApp) return {};
  // A claim names the proof of exactly the application it spells
  // (`verifyCitation`), so the claim of another application names none.
  return wrap(ClaimType::get(claimType.getContext(), traitApp));
}

MlirAttribute traitClaimTypeGetTraitApplication(MlirType wrappedClaimType) {
  ClaimType claimType = dyn_cast<ClaimType>(unwrap(wrappedClaimType));
  if (!claimType) return {}; // invalid type
  return wrap(claimType.getTraitApplication());
}

bool traitTypeIsAClaim(MlirType type) {
  return isa<ClaimType>(unwrap(type));
}

MlirType traitProjectionTypeGet(MlirContext wrappedCtx,
                                MlirAttribute wrappedTraitApp,
                                MlirStringRef assocName,
                                MlirType *assocTypeArgs, intptr_t numAssocTypeArgs) {
  MLIRContext *ctx = unwrap(wrappedCtx);
  TraitApplicationAttr traitApp = dyn_cast<TraitApplicationAttr>(unwrap(wrappedTraitApp));
  if (!traitApp) return {};
  StringAttr nameAttr = StringAttr::get(ctx, StringRef(assocName.data, assocName.length));
  auto args = unwrapArray(assocTypeArgs, numAssocTypeArgs);
  return wrap(ProjectionType::get(ctx, traitApp, nameAttr, args));
}

MlirAttribute traitTypeEqualityAttrGet(MlirContext wrappedCtx,
                                       MlirType lhs, MlirType rhs) {
  MLIRContext *ctx = unwrap(wrappedCtx);
  auto eq = TypeEqualityAttr::getChecked(
      [&] { return emitError(UnknownLoc::get(ctx)); }, ctx, unwrap(lhs),
      unwrap(rhs));
  return wrap(eq);
}

MlirAttribute traitImplArgumentsAttrGet(MlirContext ctx, const MlirType *types,
                                        intptr_t numTypes) {
  SmallVector<Type> unwrapped;
  for (intptr_t i = 0; i < numTypes; ++i)
    unwrapped.push_back(unwrap(types[i]));
  return wrap(ImplArgumentsAttr::get(unwrap(ctx), unwrapped));
}

bool traitTypeIsAPoly(MlirType type) {
  return isa<PolyType>(unwrap(type));
}

unsigned int traitPolyTypeGetLabel(MlirType polyType) {
  return cast<PolyType>(unwrap(polyType)).getLabel();
}

MlirAttribute traitClaimTypeGetPredicate(MlirType claimType) {
  return wrap(cast<ClaimType>(unwrap(claimType)).getPredicate());
}

MlirStringRef traitTraitApplicationAttrGetTraitName(MlirAttribute traitApp) {
  return wrap(cast<TraitApplicationAttr>(unwrap(traitApp)).getTraitName().getValue());
}

intptr_t traitTraitApplicationAttrGetNumTypeArgs(MlirAttribute traitApp) {
  return cast<TraitApplicationAttr>(unwrap(traitApp)).getTypeArgs().size();
}

MlirType traitTraitApplicationAttrGetTypeArg(MlirAttribute traitApp, intptr_t index) {
  return wrap(cast<TraitApplicationAttr>(unwrap(traitApp)).getTypeArgs()[index]);
}

bool traitAttributeIsATypeEquality(MlirAttribute attr) {
  return isa<TypeEqualityAttr>(unwrap(attr));
}

MlirType traitTypeEqualityAttrGetLhs(MlirAttribute equality) {
  return wrap(cast<TypeEqualityAttr>(unwrap(equality)).getLhs());
}

MlirType traitTypeEqualityAttrGetRhs(MlirAttribute equality) {
  return wrap(cast<TypeEqualityAttr>(unwrap(equality)).getRhs());
}

bool traitTypeIsAProjection(MlirType type) {
  return isa<ProjectionType>(unwrap(type));
}

MlirAttribute traitProjectionTypeGetTraitApplication(MlirType projection) {
  return wrap(cast<ProjectionType>(unwrap(projection)).getTraitApplication());
}

MlirStringRef traitProjectionTypeGetAssocName(MlirType projection) {
  return wrap(cast<ProjectionType>(unwrap(projection)).getAssocName().getValue());
}

intptr_t traitProjectionTypeGetNumAssocTypeArgs(MlirType projection) {
  return cast<ProjectionType>(unwrap(projection)).getAssocTypeArgs().size();
}

MlirType traitProjectionTypeGetAssocTypeArg(MlirType projection, intptr_t index) {
  return wrap(cast<ProjectionType>(unwrap(projection)).getAssocTypeArgs()[index]);
}

MlirOperation traitTraitOpAddMember(MlirOperation traitOp, MlirStringRef name,
                                    MlirType signature, bool withDefault) {
  auto trait = cast<TraitOp>(unwrap(traitOp));
  OpBuilder builder(trait.getContext());
  insertAfterMembers(builder, trait, [&](StringAttr symbol) {
    return trait.getMemberPosition(FlatSymbolRefAttr::get(symbol)).has_value();
  });
  return wrap(trait
                  .addMember(builder, trait.getLoc(), unwrap(name),
                             cast<FunctionType>(unwrap(signature)), withDefault)
                  .getOperation());
}

void traitTraitOpDeclareAssociatedType(MlirOperation traitOp,
                                       MlirStringRef name, intptr_t arity) {
  cast<TraitOp>(unwrap(traitOp)).declareAssociatedType(unwrap(name), arity);
}

MlirOperation traitImplOpAddMember(MlirOperation implOp, MlirAttribute member,
                                   MlirType signature) {
  auto impl = cast<ImplOp>(unwrap(implOp));
  OpBuilder builder(impl.getContext());
  insertAfterMembers(builder, impl, [&](StringAttr symbol) {
    return llvm::any_of(impl.getMembers(), [&](Attribute entry) {
      return cast<ArrayAttr>(entry)[1] == FlatSymbolRefAttr::get(symbol);
    });
  });
  return wrap(impl
                  .addMember(builder, impl.getLoc(),
                             cast<FlatSymbolRefAttr>(unwrap(member)),
                             cast<FunctionType>(unwrap(signature)))
                  .getOperation());
}

void traitImplOpBindAssociatedType(MlirOperation implOp, MlirStringRef name,
                                   MlirType type) {
  cast<ImplOp>(unwrap(implOp)).bindAssociatedType(unwrap(name), unwrap(type));
}

void traitMemberSymbolPrint(MlirStringRef owner, MlirStringRef name,
                            MlirStringCallback callback, void *userData) {
  std::string symbol = getMemberSymbol(unwrap(owner), unwrap(name));
  callback(wrap(StringRef(symbol)), userData);
}

MlirStringRef traitMemberNameOf(MlirStringRef owner, MlirStringRef symbol) {
  std::optional<StringRef> name = getMemberName(unwrap(owner), unwrap(symbol));
  return name ? wrap(*name) : mlirStringRefCreate(nullptr, 0);
}

intptr_t traitGetGenericTypesIn(MlirType type, MlirType *results, intptr_t maxResults) {
  auto generics = getGenericTypesIn(unwrap(type));
  intptr_t count = static_cast<intptr_t>(generics.size());
  if (results) {
    intptr_t n = std::min(count, maxResults);
    for (intptr_t i = 0; i < n; ++i)
      results[i] = wrap(generics[i]);
  }
  return count;
}

} // end extern "C"
