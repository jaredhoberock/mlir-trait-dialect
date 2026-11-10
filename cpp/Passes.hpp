// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Transforms/DialectConversion.h>

namespace mlir::trait {

/// Whether `op` is a generic trait call instantiation can rewrite now -- the one
/// readiness law the call-lowering pattern gates on, spelled here once: a
/// trait.func.call with monomorphic operands, proven operand claims, and a
/// callee with a signature, read in the symbol table it stands in through
/// `symbolTable`. A claim is proven when every application claim it spells
/// names its proof, those in its arguments included. False for any other op.
bool isRewritableGenericCall(Operation *op, SymbolTableCollection &symbolTable);

/// Whether `op` is foreign code this compilation carries to no target: a
/// template (a trait, impl, or proof declaration, or a function the template
/// rule names one, `isTemplateSignature`) or code inside one. The leftover
/// discipline reads this so it never serves or judges what leaves with a
/// template.
bool isForeign(Operation *op);

/// Builds the type converter erase-polymorphs applies in its phase-1 partial
/// conversion: every type converts to itself, except `!trait.claim`, which
/// converts to no types -- the SSA value carrying an erased proof disappears.
/// Built by one function so a second caller can build the identical converter.
TypeConverter makeErasePolymorphsConverter();

/// Configures the ConversionTarget erase-polymorphs applies in its phase-1
/// partial conversion: the trait, impl, and proof declarations are legal and
/// recursively legal; a func.func is legal (and recursively legal) while the
/// template rule names it one (`isTemplateSignature`), and legal once its
/// attributes mention no claim
/// or projection; every other op is legal once it is a template or erasure
/// rewrites nothing in it -- it is no evidence op (allege, derive, project,
/// witness, coerce) and mentions no claim or projection. No op still pending
/// instantiation reaches the conversion: the pass's entry refuses each first.
/// Built by one function so a second caller can build the identical target.
void populateErasePolymorphsLegality(ConversionTarget &target);

/// The first half of monomorphization: instantiates the monomorphs every trait
/// call needs and proves the monomorphic claims, leaving the polymorphic
/// templates standing for erase-polymorphs to judge and its collector to take.
struct InstantiateMonomorphsPass : PassWrapper<InstantiateMonomorphsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InstantiateMonomorphsPass);

  inline StringRef getArgument() const final { return "instantiate-monomorphs-trait"; }
  inline StringRef getDescription() const final { return "Instantiate monomorphs for trait calls."; }

  void runOnOperation() override;
};

std::unique_ptr<Pass> createInstantiateMonomorphsPass();

/// Erases all residual polymorphism from the module, the second half of
/// monomorphization. Its entry refuses the work instantiate-monomorphs still
/// owes, then judges every claim standing outside a template, at the result of
/// an op, the argument of a block, or a type an attribute carries alike: an
/// equality must hold, and one carrying a type variable never does there; a
/// proven application's arguments must name types, each ground projection
/// among them resolving through selection. It refuses what fails, so nothing it
/// removes is erased unjudged whatever ran before it. Three phases follow.
/// Evidence
/// lowering erases the claims, projections, witnesses and coerces and rewrites
/// the signatures they stood on; the type sweep respells the remaining types of
/// every op outside a template; the exit check holds everything standing
/// outside a template theory-free and free of any mention of a template. It
/// deletes nothing for being a template: a `symbol-dce` the pass then runs over
/// the same module collects what nothing names. That collector is inside the
/// pass because the module between the two halves does not verify — a standing
/// template's interior can name a generic definition another dialect's erasure
/// took — so the boundary this pass closes is the one with the templates
/// already gone.
struct ErasePolymorphsPass : PassWrapper<ErasePolymorphsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ErasePolymorphsPass);

  inline StringRef getArgument() const final { return "erase-polymorphs-trait"; }
  inline StringRef getDescription() const final { return "Erase all residual polymorphism from the module."; }

  void runOnOperation() override;
};

std::unique_ptr<Pass> createErasePolymorphsPass();

/// The acyclicity check: the trait-to-trait `where`-clause edges hold no cycle,
/// followed by a full module verify. `verify-acyclic-traits` and the
/// monomorphize pass run this.
LogicalResult verifyAcyclicTraits(ModuleOp module);

struct VerifyAcyclicTraitsPass : PassWrapper<VerifyAcyclicTraitsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyAcyclicTraitsPass);

  inline StringRef getArgument() const final { return "verify-acyclic-traits"; }
  inline StringRef getDescription() const final { return "Verify that the trait dependency graph is acyclic."; }

  void runOnOperation() override;
};

}
