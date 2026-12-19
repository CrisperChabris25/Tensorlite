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

// Element-wise product with broadcasting (same rules and errors as add).
Tensor mul(const Tensor& a, const Tensor& b);

// a * b, same as mul(a, b): ELEMENT-WISE, as in NumPy/PyTorch. Matrix product is matmul.
Tensor operator*(const Tensor& a, const Tensor& b);

// max(x, 0) element-wise; any strides, fresh contiguous output. Gradient: grad_out where
// x > 0, else 0 (including at x == 0, matching PyTorch).
Tensor relu(const Tensor& x);

// Matrix product of two 2-D tensors: {m,k} @ {k,n} -> a new contiguous {m,n} tensor with
// out[i][j] = sum_k a[i][k] * b[k][j]. Inputs may be any strided view (e.g. a transpose).
// Throws std::invalid_argument (naming both shapes) if either input isn't 2-D or the
// inner dims differ. Not operator*: that is element-wise mul. (Python gets @.)
Tensor matmul(const Tensor& a, const Tensor& b);

}  // namespace tensorlite
