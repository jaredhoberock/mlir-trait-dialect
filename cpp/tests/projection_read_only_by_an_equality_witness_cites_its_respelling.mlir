// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt -pass-pipeline='builtin.module(instantiate-monomorphs-trait)' %s | FileCheck %s
// RUN: mlir-opt -pass-pipeline='builtin.module(monomorphize-trait)' %s | FileCheck %s --check-prefix=LOWERED

// @f's instance projects @Leaf out of a @Pair claim whose second argument is
// spelled `@Has[i8].Root`; the impl it reads returns @Leaf[i32]. The inlined
// evidence is coerced to the projection's spelling citing the witness that
// `@Has[i8].Root` is i32, copied out of the proof the @Pair claim names, whose
// body coerced the impl's claim by it: the only reader of the projection is an
// equality witness, which reads its premise through the coercion and so never
// settles it.

!T = !trait.poly<0>
!U = !trait.poly<1>
!Root = !trait.proj<@Has[!T], "Root">

trait.trait private @Leaf(!trait.claim<@Leaf[!T]>)
trait.trait private @Has(!trait.claim<@Has[!T]>) -> !trait.claim<@Leaf[!Root]> assoc {Root = 0}
trait.trait private @Pair(!trait.claim<@Pair[!T, !U]>) -> !trait.claim<@Leaf[!U]>
trait.trait private @Out(!trait.claim<@Out[!T]>) assoc {A = 0}

trait.impl private @Leaf_i32(%self: !trait.claim<@Leaf[i32]>) {
}
trait.impl private @Has_i8(%self: !trait.claim<@Has[i8]>) bindings {Root = i32} {
  %l = trait.derive @Leaf[i32] from @Leaf_i32 given()
  %e = trait.witness proj_resolve !trait.proj<@Has[i8], "Root"> resolves i32 by @Has_i8 : !trait.claim<!trait.proj<@Has[i8], "Root"> = i32>
  %c = trait.coerce %l : !trait.claim<@Leaf[i32]> to !trait.claim<@Leaf[!trait.proj<@Has[i8], "Root">]> via (%e) : (!trait.claim<!trait.proj<@Has[i8], "Root"> = i32>)
  trait.return %c : !trait.claim<@Leaf[!trait.proj<@Has[i8], "Root">]>
}
trait.impl private @Pair_i64_i32(%self: !trait.claim<@Pair[i64, i32]>) {
  %l = trait.derive @Leaf[i32] from @Leaf_i32 given()
  trait.return %l : !trait.claim<@Leaf[i32]>
}
trait.impl private @Out_tuple(%self: !trait.claim<@Out[tuple<!T>]>, %leaf: !trait.claim<@Leaf[!T]>) bindings {A = i64} {
}

func.func private @g(%e: !trait.claim<!trait.proj<@Out[!T], "A"> = i64>) {
  return
}

func.func private @f(%h: !trait.claim<@Has[!T]>, %p: !trait.claim<@Pair[i64, !Root]>) {
  %leaf = trait.project %p[0] : <@Pair[i64, !Root]> -> <@Leaf[!Root]>
  %a = trait.witness proj_resolve !trait.proj<@Out[tuple<!Root>], "A"> resolves i64 by @Out_tuple[!Root] given(%leaf) : (!trait.claim<@Leaf[!Root]>) : !trait.claim<!trait.proj<@Out[tuple<!Root>], "A"> = i64>
  trait.func.call @g(%a) : (!trait.claim<!trait.proj<@Out[tuple<!Root>], "A"> = i64>) -> ()
  return
}

func.func @main() {
  %h = trait.derive @Has[i8] from @Has_i8 given()
  %p = trait.derive @Pair[i64, i32] from @Pair_i64_i32 given()
  %e = trait.witness proj_resolve !trait.proj<@Has[i8], "Root"> resolves i32 by @Has_i8 : !trait.claim<!trait.proj<@Has[i8], "Root"> = i32>
  %c = trait.coerce %p : !trait.claim<@Pair[i64, i32]> to !trait.claim<@Pair[i64, !trait.proj<@Has[i8], "Root">]> via (%e) : (!trait.claim<!trait.proj<@Has[i8], "Root"> = i32>)
  trait.func.call @f(%h, %c) : (!trait.claim<@Has[i8]>, !trait.claim<@Pair[i64, !trait.proj<@Has[i8], "Root">]>) -> ()
  return
}

// CHECK-LABEL: func.func private @f_
// CHECK-NOT: trait.project
// CHECK: %[[LEAF:.*]] = trait.witness @Leaf_i32 for @Leaf[i32]
// CHECK: %[[ROOT:.*]] = trait.witness proj_resolve !trait.proj<@Has[i8], "Root"> resolves i32 by @Has_i8
// CHECK: %[[RESPELLED:.*]] = trait.coerce %[[LEAF]] : {{.*}} to !trait.claim<@Leaf[!trait.proj<@Has[i8], "Root">]> via (%[[ROOT]])
// CHECK: trait.witness proj_resolve {{.*}} given(%[[RESPELLED]])

// LOWERED-LABEL: func.func private @f_
// LOWERED-NOT: trait.
// LOWERED: call @g_
