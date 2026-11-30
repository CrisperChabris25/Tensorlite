// tensorlite: operations on Tensors (Milestone 2).
//
// Ops are free functions, not Tensor members: they take their inputs as const Tensor&
// and return a brand-new, contiguous Tensor. Inputs may have any strides.
#pragma once

#include "tensorlite/tensor.h"

namespace tensorlite {

// Element-wise sum. Shapes must match exactly.
// Throws std::invalid_argument (naming both shapes) otherwise.
Tensor add(const Tensor& a, const Tensor& b);

// a + b, same as add(a, b).
Tensor operator+(const Tensor& a, const Tensor& b);

}  // namespace tensorlite
