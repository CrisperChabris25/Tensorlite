// tensorlite: reductions (Milestone 3).
//
// Each returns a new contiguous Tensor and reads its input through strides, so views
// (transposes, expands) work. A full reduction returns a 0-dim tensor (shape {}), not a
// float, so that later loss.backward() can be called on it.
#pragma once

#include <cstddef>
#include <vector>

#include "tensorlite/tensor.h"

namespace tensorlite {

// Sum over every element -> 0-dim tensor.
Tensor sum(const Tensor& t);

// Sum over one axis, dropping it: {2,3} axis 0 -> {3}, axis 1 -> {2}.
// Throws std::out_of_range if axis >= ndim.
Tensor sum(const Tensor& t, std::size_t axis);

// Sum over a set of axes (any order, no repeats). keepdim=false drops them; keepdim=true
// keeps each as size 1 ({2,3} axes {1} -> {2,1}), so the result broadcasts back against t.
// Throws std::out_of_range for an axis >= ndim, std::invalid_argument for a repeat.
Tensor sum(const Tensor& t, const std::vector<std::size_t>& axes, bool keepdim);

// Mean over every element -> 0-dim tensor. Throws std::invalid_argument if t is empty.
Tensor mean(const Tensor& t);

// Mean over one axis, dropping it. Throws std::out_of_range if axis >= ndim, and
// std::invalid_argument if that axis has size 0 (nothing to average).
Tensor mean(const Tensor& t, std::size_t axis);

}  // namespace tensorlite
