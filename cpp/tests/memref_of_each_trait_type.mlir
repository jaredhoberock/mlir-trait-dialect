// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// RUN: mlir-opt %s | mlir-opt | FileCheck %s

// A memref may be made of each trait type: every one is a memref element.

trait.trait @Show(!trait.claim<@Show[!trait.poly<0>]>) assoc {Out = 0}

// CHECK-LABEL: func.func private @f
// CHECK-SAME: memref<2x!trait.poly<0>>
// CHECK-SAME: memref<2x!trait.claim<@Show[i32]>>
// CHECK-SAME: memref<2x!trait.proj<@Show[i32], "Out">>
func.func private @f(memref<2x!trait.poly<0>>, memref<2x!trait.claim<@Show[i32]>>,
                     memref<2x!trait.proj<@Show[i32], "Out">>)
