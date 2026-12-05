#include "tensorlite/reduce.h"

#include "strided.h"
#include "tensorlite/autograd.h"
#include "tensorlite/ops.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace tensorlite {

namespace {

// THE reduction loop (no autograd; the public functions record their own nodes).
// Sums t over every axis k with reduced[k] == true. The kept axes, in order, form the
// output shape; with keepdim the reduced axes stay as size 1. Keeping 1s doesn't change
// the row-major order of the output, so the same loop fills both.
//
// Split the input's dims into two groups and walk each with its own odometer:
//   outer: the kept dims    -> one iteration per output element
//   inner: the reduced dims -> every input element that collapses into it
// Input offset = (kept part) + (reduced part), both from t's own strides.
Tensor reduce_sum(const Tensor& t, const vector<bool>& reduced, bool keepdim) {
  vector<int64_t> kept_shape, red_shape, out_shape;
  vector<size_t> kept_strides, red_strides;
  for (size_t k = 0; k < t.shape.size(); ++k) {
    if (reduced[k]) {
      red_shape.push_back(t.shape[k]);
      red_strides.push_back(t.strides[k]);
      if (keepdim) out_shape.push_back(1);
    } else {
      kept_shape.push_back(t.shape[k]);
      kept_strides.push_back(t.strides[k]);
      out_shape.push_back(t.shape[k]);
    }
  }

  Tensor out(out_shape);  // fresh, contiguous; shape {} for a full reduction
  float* po = out.data().data();
  const size_t n_out = out.data().size();
  size_t n_red = 1;
  for (int64_t d : red_shape) n_red *= static_cast<size_t>(d);

  const float* base = t.storage->data() + t.storage_offset;
  vector<size_t> oidx(kept_shape.size(), 0);
  vector<size_t> ridx(red_shape.size(), 0);  // back to all zeros after each inner pass
  for (size_t i = 0; i < n_out; ++i) {
    const float* p = base + detail::unchecked_offset(oidx, kept_strides);
    float acc = 0.0f;
    for (size_t r = 0; r < n_red; ++r) {
      acc += p[detail::unchecked_offset(ridx, red_strides)];
      detail::next_index(ridx, red_shape);
    }
    po[i] = acc;  // out is contiguous and oidx runs in row-major order
    detail::next_index(oidx, kept_shape);
  }
  return out;
}

void check_axis(const Tensor& t, size_t axis, const char* op) {
  if (axis >= t.shape.size()) {
    throw out_of_range(string(op) + ": axis " + to_string(axis) + " out of range for a " +
                       to_string(t.shape.size()) + "-dim tensor");
  }
}

vector<bool> mask_of(const Tensor& t, const vector<size_t>& axes, const char* op) {
  vector<bool> mask(t.shape.size(), false);
  for (size_t a : axes) {
    check_axis(t, a, op);
    if (mask[a]) throw invalid_argument(string(op) + ": axis " + to_string(a) + " repeated");
    mask[a] = true;
  }
  return mask;
}

// The gradient of a sum: every input element that was added into an output element gets
// that output's gradient. So: put 1s back where the reduced axes were (if they were
// dropped), then broadcast (stride-0 view) to the input shape. Reverse of reduce_sum.
Tensor sum_backward(const Tensor& g, const vector<bool>& mask, bool keepdim,
                    const vector<int64_t>& in_shape) {
  Tensor ge = g;
  if (!keepdim) {
    for (size_t k = 0; k < mask.size(); ++k)  // left to right, so later axes line up
      if (mask[k]) ge = unsqueeze(ge, k);
  }
  return broadcast_to(ge, in_shape);
}

// A 0-dim tensor holding v (for scaling by 1/n via mul's broadcasting).
Tensor scalar(float v) {
  Tensor s(vector<int64_t>{});
  s.data()[0] = v;
  return s;
}

// Forward + graph for sum over `mask` (optionally scaled by 1/count for mean).
Tensor reduce_op(const Tensor& t, const vector<bool>& mask, bool keepdim, bool is_mean,
                 const char* op) {
  Tensor out = reduce_sum(t, mask, keepdim);
  float scale = 1.0f;
  if (is_mean) {
    int64_t count = 1;
    for (size_t k = 0; k < mask.size(); ++k)
      if (mask[k]) count *= t.shape[k];
    if (count == 0) throw invalid_argument(string(op) + ": mean of zero elements");
    const float c = static_cast<float>(count);
    scale = 1.0f / c;                      // for backward: d(mean)/dx = 1/n
    for (float& v : out.data()) v /= c;    // still a fresh tensor with no node: safe
  }
  if (t.requires_grad()) {
    record_op(out, {t}, [mask, keepdim, is_mean, scale, shape = t.shape](const Tensor& g) {
      Tensor gs = is_mean ? mul(g, scalar(scale)) : g;  // d(mean)/dx = 1/n
      return vector<Tensor>{sum_backward(gs, mask, keepdim, shape)};
    });
  }
  return out;
}

}  // namespace

Tensor sum(const Tensor& t) {
  return reduce_op(t, vector<bool>(t.shape.size(), true), false, false, "sum");
}

Tensor sum(const Tensor& t, size_t axis) {
  return reduce_op(t, mask_of(t, {axis}, "sum"), false, false, "sum");
}

Tensor sum(const Tensor& t, const vector<size_t>& axes, bool keepdim) {
  return reduce_op(t, mask_of(t, axes, "sum"), keepdim, false, "sum");
}

Tensor mean(const Tensor& t) {
  return reduce_op(t, vector<bool>(t.shape.size(), true), false, true, "mean");
}

Tensor mean(const Tensor& t, size_t axis) {
  return reduce_op(t, mask_of(t, {axis}, "mean"), false, true, "mean");
}

}  // namespace tensorlite
