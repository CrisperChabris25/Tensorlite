// tensorlite: operations on Tensors (Milestone 2).
//
// Ops are free functions, not Tensor members: they take their inputs as const Tensor&
// and return a brand-new, contiguous Tensor. Inputs may have any strides.
#pragma once

#include <cstddef>
#include <vector>

#include "tensorlite/tensor.h"

namespace tensorlite {

// The shape two shapes broadcast to, by NumPy's rules: right-align them; each pair of
// dims must be equal or contain a 1; a missing dim counts as 1.
// {2,1,4} & {3,1} -> {2,3,4}. Throws std::invalid_argument (naming both) if incompatible.
std::vector<std::size_t> broadcast_shapes(const std::vector<std::size_t>& a,
                                          const std::vector<std::size_t>& b);

// Element-wise sum with broadcasting: the result has shape broadcast_shapes(a, b).
// Throws std::invalid_argument (naming both shapes) if they don't broadcast.
Tensor add(const Tensor& a, const Tensor& b);

// a + b, same as add(a, b).
Tensor operator+(const Tensor& a, const Tensor& b);

// Matrix product of two 2-D tensors: {m,k} @ {k,n} -> a new contiguous {m,n} tensor with
// out[i][j] = sum_k a[i][k] * b[k][j]. Inputs may be any strided view (e.g. a transpose).
// Throws std::invalid_argument (naming both shapes) if either input isn't 2-D or the
// inner dims differ. Deliberately no operator*: * will mean element-wise mul, as in
// NumPy/PyTorch. (Python gets @ via __matmul__.)
Tensor matmul(const Tensor& a, const Tensor& b);

}  // namespace tensorlite
