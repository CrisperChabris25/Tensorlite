// tensorlite: the Tensor type.
//
// Milestone 0 (done): a contiguous, row-major float32 tensor that owns shared storage
// and knows its shape and strides. Enough to prove the build -> bindings -> tests pipeline.
//
// Milestones 1+ (yours to build, see docs/MILESTONES.md): element-wise ops with
// broadcasting, views/reshape, reductions, matmul, then autograd.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tensorlite {

using Shape = std::vector<std::int64_t>;

class Tensor {
 public:
  // A tensor of the given shape filled with `fill`.
  explicit Tensor(Shape shape, float fill = 0.0f);
  // A tensor wrapping a copy of `data`; data.size() must equal the product of `shape`.
  Tensor(std::vector<float> data, Shape shape);

  const Shape& shape() const { return shape_; }
  const Shape& strides() const { return strides_; }
  std::int64_t ndim() const { return static_cast<std::int64_t>(shape_.size()); }
  std::int64_t numel() const;

  // Element access by multi-dimensional index (bounds-checked).
  float at(const Shape& index) const;
  void set(const Shape& index, float value);

  // Flat copy of the elements in row-major order.
  std::vector<float> to_vector() const;

  std::string repr() const;

 private:
  std::int64_t offset_of(const Shape& index) const;

  std::shared_ptr<std::vector<float>> storage_;
  Shape shape_;
  Shape strides_;          // in elements, row-major
  std::int64_t offset_ = 0;  // start position inside storage_ (used by views later)
};

// Row-major (C-contiguous) strides for a shape, e.g. {2,3,4} -> {12,4,1}.
Shape contiguous_strides(const Shape& shape);

Tensor zeros(const Shape& shape);
Tensor ones(const Shape& shape);

}  // namespace tensorlite
