// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt -pass-pipeline='builtin.module(instantiate-monomorphs-trait)' %s | FileCheck %s
// RUN: mlir-opt -pass-pipeline='builtin.module(monomorphize-trait)' %s | FileCheck %s --check-prefix=LOWERED

// @f calls @Trait1's member computing evidence through a receiver projected
// out of @Trait2, spelled `@Trait2[i32].Sub` where @Trait2_i32 returns
// @Trait1[i16]: the projection's inlined evidence is coerced to that spelling
// citing the witness that `@Trait2[i32].Sub` is i16. The member's body returns
// @Trait0 spelled at `@Trait1[i16].Root<i8>`, the call states it at
// `@Trait1[@Trait2[i32].Sub].Root<i8>`; the two meet by the same witness, which
// the coercion of the body's result cites from the receiver's coercion.

!T = !trait.poly<0>
!U = !trait.poly<1>
!Sub = !trait.proj<@Trait2[!T], "Sub">
!RootAtSub = !trait.proj<@Trait1[!Sub], "Root", [i8]>

trait.trait private @Trait0(!trait.claim<@Trait0[!T]>)
trait.trait private @Trait1(!trait.claim<@Trait1[!T]>)
    assoc {Root = 1}
    members [
      @Trait1.requirement.0
    ]
func.func private @Trait1.requirement.0(!trait.claim<@Trait1[!T]>, !trait.claim<@Trait0[!U]>) -> !trait.claim<@Trait0[!trait.proj<@Trait1[!T], "Root", [!U]>]>
trait.trait private @Trait2(!trait.claim<@Trait2[!T]>) -> !trait.claim<@Trait1[!Sub]>
    assoc {Sub = 0}
trait.trait private @Trait3(!trait.claim<@Trait3[!T]>)
    assoc {A = 0}

trait.impl private @Trait0_i8(%self: !trait.claim<@Trait0[i8]>) {
}
trait.impl private @Trait1_i16(%self: !trait.claim<@Trait1[i16]>)
    bindings {Root = !T}
    members [
      @Trait1.requirement.0 -> @Trait1_i16.requirement.0
    ] {
}
func.func private @Trait1_i16.requirement.0(%self: !trait.claim<@Trait1[i16]>, %x: !trait.claim<@Trait0[!T]>) -> !trait.claim<@Trait0[!trait.proj<@Trait1[i16], "Root", [!T]>]> {
  %b = trait.witness proj_resolve !trait.proj<@Trait1[i16], "Root", [!T]> resolves !T by @Trait1_i16 : !trait.claim<!trait.proj<@Trait1[i16], "Root", [!T]> = !T>
  %c = trait.coerce %x : !trait.claim<@Trait0[!T]> to !trait.claim<@Trait0[!trait.proj<@Trait1[i16], "Root", [!T]>]> via (%b) : (!trait.claim<!trait.proj<@Trait1[i16], "Root", [!T]> = !T>)
  return %c : !trait.claim<@Trait0[!trait.proj<@Trait1[i16], "Root", [!T]>]>
}
trait.impl private @Trait2_i32(%self: !trait.claim<@Trait2[i32]>)
    bindings {Sub = i16} {
  %d = trait.derive @Trait1[i16] from @Trait1_i16 given()
  %b = trait.witness proj_resolve !trait.proj<@Trait2[i32], "Sub"> resolves i16 by @Trait2_i32 : !trait.claim<!trait.proj<@Trait2[i32], "Sub"> = i16>
  %c = trait.coerce %d : !trait.claim<@Trait1[i16]> to !trait.claim<@Trait1[!trait.proj<@Trait2[i32], "Sub">]> via (%b) : (!trait.claim<!trait.proj<@Trait2[i32], "Sub"> = i16>)
  trait.return %c : !trait.claim<@Trait1[!trait.proj<@Trait2[i32], "Sub">]>
}
trait.impl private @Trait3_tuple(%self: !trait.claim<@Trait3[tuple<!T>]>, %g: !trait.claim<@Trait0[!T]>)
    bindings {A = i64} {
}

func.func private @g(%t: !trait.claim<@Trait3[!T]>, %e: !trait.claim<!trait.proj<@Trait3[!T], "A"> = i64>) {
  return
}

func.func private @f(%p: !trait.claim<@Trait2[!T]>) {
  %sub = trait.project %p[0] : <@Trait2[!T]> -> <@Trait1[!Sub]>
  %s0 = trait.derive @Trait0[i8] from @Trait0_i8 given()
  %root = trait.func.call @Trait1.requirement.0(%sub, %s0) : (!trait.claim<@Trait1[!Sub]>, !trait.claim<@Trait0[i8]>) -> !trait.claim<@Trait0[!RootAtSub]>
  %t = trait.derive @Trait3[tuple<!RootAtSub>] from @Trait3_tuple[!RootAtSub] given(%root) : (!trait.claim<@Trait0[!RootAtSub]>)
  %sub2 = trait.project %p[0] : <@Trait2[!T]> -> <@Trait1[!Sub]>
  %s02 = trait.derive @Trait0[i8] from @Trait0_i8 given()
  %root2 = trait.func.call @Trait1.requirement.0(%sub2, %s02) : (!trait.claim<@Trait1[!Sub]>, !trait.claim<@Trait0[i8]>) -> !trait.claim<@Trait0[!RootAtSub]>
  %a = trait.witness proj_resolve !trait.proj<@Trait3[tuple<!RootAtSub>], "A"> resolves i64 by @Trait3_tuple[!RootAtSub] given(%root2) : (!trait.claim<@Trait0[!RootAtSub]>) : !trait.claim<!trait.proj<@Trait3[tuple<!RootAtSub>], "A"> = i64>
  trait.func.call @g(%t, %a) : (!trait.claim<@Trait3[tuple<!RootAtSub>]>, !trait.claim<!trait.proj<@Trait3[tuple<!RootAtSub>], "A"> = i64>) -> ()
  return
}

func.func @main() {
  %p = trait.derive @Trait2[i32] from @Trait2_i32 given()
  trait.func.call @f(%p) : (!trait.claim<@Trait2[i32]>) -> ()
  return
}

// CHECK-LABEL: func.func private @f_
// CHECK-NOT: trait.func.call
// CHECK: %[[SUB:.*]] = trait.witness proj_resolve !trait.proj<@Trait2[i32], "Sub"> resolves i16 by @Trait2_i32
// CHECK: trait.coerce {{.*}} to !trait.claim<@Trait0[!trait.proj<@Trait1[!trait.proj<@Trait2[i32], "Sub">], "Root", [i8]>]> via (%[[SUB]])

// LOWERED-LABEL: func.func private @f_
// LOWERED-NOT: trait.
// LOWERED: call @g_
