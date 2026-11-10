// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt %s -pass-pipeline='builtin.module(monomorphize-trait)' | FileCheck %s --check-prefix=LOWERED

// A ground projection one impl resolves stands only in the signature of a
// bodiless declaration nothing calls: no value carries it, but the type its
// function-type attribute carries is a standing site, and instantiation, which
// resolves a projection wherever an op spells one, owes the work there and
// resolves it, so erasure does not meet a projection it does not resolve; the
// collector then takes the declaration nothing names.

trait.trait private @A(!trait.claim<@A[!trait.poly<0>]>) assoc {Item = 0}
trait.impl private @A_impl(%self: !trait.claim<@A[!trait.poly<0>]>) bindings {Item = !trait.poly<0>} {
}

// LOWERED-NOT: trait.
// LOWERED: func.func @main() -> i64
// LOWERED-NOT: trait.
func.func private @decl(!trait.proj<@A[i64], "Item">) -> i64

func.func @main() -> i64 {
  %k = arith.constant 7 : i64
  return %k : i64
}
