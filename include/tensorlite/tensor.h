// tensorlite: the Tensor type (Milestone 0).
//
// A contiguous, row-major float32 tensor: a shape, the strides that map a
// multi-dimensional index to a flat position, and a flat buffer with one float per element.
// Views and shared storage come in Milestone 2.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tensorlite {

class Tensor {
 public:
  // A zero-filled tensor of the given shape, e.g. Tensor({2, 3}) holds 6 zeros.
  // Throws std::invalid_argument if any dimension is negative.
  explicit Tensor(std::vector<std::int64_t> dims);

  // Number of elements: the product of the shape ({2, 3} -> 6, {} -> 1).
  std::int64_t size() const;

  // Flat position of a multi-dimensional index: sum of idx[k] * strides[k].
  // Throws std::out_of_range if idx has the wrong length or any idx[k] >= shape[k].
  std::size_t offset(const std::vector<std::size_t>& idx) const;

  // Element at a multi-dimensional index, by reference (so t.at({1, 2}) = 5 writes).
  float& at(const std::vector<std::size_t>& idx);
  const float& at(const std::vector<std::size_t>& idx) const;

  // Declaration order is initialisation order: strides and data are both computed
  // from shape, so shape must come first.
  std::vector<std::int64_t> shape;
  std::vector<std::size_t> strides;  // in elements, row-major: {2,3,4} -> {12,4,1}
  std::vector<float> data;
};

}  // namespace tensorlite
