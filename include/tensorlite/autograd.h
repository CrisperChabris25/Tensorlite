// tensorlite: reverse-mode automatic differentiation (Milestone 4).
//
// Every tensor produced by an op whose inputs require grad gets an AutogradMeta node:
// its parents (the op's inputs) and a backward function that maps dL/d(output) to
// dL/d(each parent) -- a vector-Jacobian product. Tensor::backward() orders the nodes
// topologically and runs those functions from the output back to the leaves.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "tensorlite/tensor.h"

namespace tensorlite {

// Given G = dL/d(output), return dL/d(parent) for every parent, in the same order as
// AutogradMeta::parents (entries for parents that don't require grad are ignored).
// Must NOT capture the output tensor: output -> meta -> backward_fn -> output would be a
// shared_ptr cycle that is never freed. Capture detach()ed inputs or shapes instead.
using BackwardFn = std::function<std::vector<Tensor>(const Tensor& grad_out)>;

struct AutogradMeta {
  bool requires_grad = false;
  std::shared_ptr<Tensor> grad;  // leaves only; null until backward reaches it
  std::vector<Tensor> parents;   // the op's inputs (graph edges point backward only)
  BackwardFn backward_fn;        // empty for leaves
};

// Called by each differentiable op on its fresh output when at least one input requires
// grad: makes `out` a non-leaf node that requires grad. Ops skip it otherwise, so plain
// tensor math builds no graph.
void record_op(Tensor& out, std::vector<Tensor> parents, BackwardFn fn);

// ---- helpers used by backward functions (all return plain tensors, no graph) ----

// Undo broadcasting: sum g down to `shape`. Leading dims that `shape` lacks are summed
// away; dims where `shape` has 1 but g doesn't are summed and kept as 1.
// {3,4} -> {4} sums axis 0; {3,4} -> {3,1} sums axis 1 with keepdim.
Tensor sum_to(const Tensor& g, const std::vector<std::int64_t>& shape);

// A stride-0 view of t with the given (broadcast-compatible) shape. No copy.
Tensor broadcast_to(const Tensor& t, const std::vector<std::int64_t>& shape);

// A view of t with a new size-1 dim inserted at `axis` ({3} -> axis 1 -> {3,1}).
Tensor unsqueeze(const Tensor& t, std::size_t axis);

}  // namespace tensorlite
