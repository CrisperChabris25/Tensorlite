// tensorlite: the Tensor type.
//
// A Tensor is a *view*: a shared float buffer (storage) plus a shape, strides and a
// starting offset that say how to read it. Element idx lives at
//     (*storage)[storage_offset + sum(idx[k] * strides[k])].
// Several tensors can share one storage (expand now; reshape/transpose views later);
// the buffer is freed when the last tensor pointing at it goes away.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace tensorlite {

struct AutogradMeta;  // defined in autograd.h; a Tensor only holds a pointer to it

class Tensor {
 public:
  // A zero-filled, contiguous tensor of the given shape with its own new storage,
  // e.g. Tensor({2, 3}) holds 6 zeros. Throws std::invalid_argument if a dim is negative.
  explicit Tensor(std::vector<std::int64_t> dims);

  // Number of elements: the product of the shape ({2, 3} -> 6, {} -> 1).
  std::int64_t size() const;

  // Position in storage of a multi-dimensional index:
  // storage_offset + sum(idx[k] * strides[k]).
  // Throws std::out_of_range if idx has the wrong length or any idx[k] >= shape[k].
  std::size_t offset(const std::vector<std::size_t>& idx) const;

  // Element at a multi-dimensional index, by reference into the shared storage
  // (so t.at({1, 2}) = 5 writes, and every view of the same storage sees it).
  float& at(const std::vector<std::size_t>& idx);
  const float& at(const std::vector<std::size_t>& idx) const;

  // The whole underlying buffer, in storage order. For a fresh tensor that is exactly its
  // elements in row-major order; for a view it is the *shared* buffer, so use at() or
  // to_vector() to read a view's logical elements.
  std::vector<float>& data() { return *storage; }
  const std::vector<float>& data() const { return *storage; }

  // The tensor's elements in row-major order, as a new vector. Walks the strides, so it
  // is correct for any view (non-contiguous, expanded, offset).
  std::vector<float> to_vector() const;

  // A broadcast view with the given shape that shares this tensor's storage (no copy).
  // Shapes are right-aligned; where this tensor's dim equals the target dim its stride
  // is kept, where it is 1 or missing the stride becomes 0. Throws std::invalid_argument
  // if a dim is neither 1 nor equal to the target, or if the target has fewer dims.
  // Writing through at() on the result writes the ONE shared element behind every
  // position that maps to it (and changes the original tensor too).
  Tensor expand(const std::vector<std::size_t>& target) const;

  // A view with dims dim0 and dim1 swapped (swaps their shape entries and strides; same
  // storage, no copy). With no arguments it is the 2-D matrix transpose.
  // Throws std::out_of_range if either dim is >= ndim.
  Tensor transpose(std::size_t dim0 = 0, std::size_t dim1 = 1) const;

  // True if the elements sit in storage in plain row-major order (strides are the
  // row-major strides of shape), so a flat walk from storage_offset visits them in order.
  bool is_contiguous() const;

  // This tensor if it is already contiguous (shares storage), otherwise a fresh
  // row-major copy of its elements with its own storage.
  Tensor contiguous() const;

  // ---- autograd (implemented in autograd.cpp) ----

  // Whether gradients flow to this tensor. False unless set on a leaf, or the tensor was
  // produced by an op with at least one input that requires grad.
  bool requires_grad() const;

  // Turn gradient tracking on/off for a leaf tensor (one the user created, not an op's
  // output). Copies made afterwards share the setting. Throws std::invalid_argument on a
  // non-leaf.
  void set_requires_grad(bool value);

  // A leaf has no backward function: it was created by the user, not computed by an op.
  bool is_leaf() const;

  // dL/d(this) accumulated by backward() calls. Only leaves keep a grad (intermediate
  // grads are freed after each backward). Throws std::runtime_error if there is none yet.
  Tensor grad() const;

  // Whether a grad is stored (grad() would succeed).
  bool has_grad() const;

  // Drop the stored grad, back to "none" (PyTorch's set_to_none=True default). The next
  // backward() then starts from a fresh grad instead of adding to the old one.
  void zero_grad();

  // Backpropagate from this tensor with seed dL/d(this) = ones (backward()) or `seed`.
  // Throws std::runtime_error if this doesn't require grad, std::invalid_argument if
  // the seed's shape differs from this tensor's.
  void backward();
  void backward(const Tensor& seed);

  // Same storage, shape and strides, but no autograd node: a plain tensor.
  Tensor detach() const;

  // Declaration order is initialisation order: strides and storage are both computed
  // from shape, so shape must come first.
  std::vector<std::int64_t> shape;
  std::vector<std::size_t> strides;  // in elements; row-major for a fresh tensor: {2,3,4} -> {12,4,1}
  std::shared_ptr<std::vector<float>> storage;
  std::size_t storage_offset = 0;  // where element [0,...,0] sits in storage

  // Null for plain tensors. Shared by every copy of this tensor (a Tensor is passed and
  // returned by value), so all copies are one node in the graph.
  std::shared_ptr<AutogradMeta> autograd;
};

}  // namespace tensorlite
