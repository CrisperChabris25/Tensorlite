#include "tensorlite/reduce.h"

#include "strided.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

namespace tensorlite {

namespace {

// THE reduction loop. Sums t over every axis k with reduced[k] == true; the kept axes,
// in order, form the output shape. Single-axis sum reduces {axis}; full sum reduces all
// axes (output shape {}, i.e. 0-dim). One loop for both, and it already handles any set
// of axes, which M4 needs (gradient of a broadcast = sum over the broadcast axes).
//
// Split the input's dims into two groups and walk each with its own odometer:
//   outer: the kept dims    -> one iteration per output element
//   inner: the reduced dims -> every input element that collapses into it
// Input offset = (kept part) + (reduced part), both computed from t's own strides.
Tensor reduce_sum(const Tensor& t, const vector<bool>& reduced) {
  vector<int64_t> kept_shape, red_shape;
  vector<size_t> kept_strides, red_strides;
  for (size_t k = 0; k < t.shape.size(); ++k) {
    if (reduced[k]) {
      red_shape.push_back(t.shape[k]);
      red_strides.push_back(t.strides[k]);
    } else {
      kept_shape.push_back(t.shape[k]);
      kept_strides.push_back(t.strides[k]);
    }
  }

  Tensor out(kept_shape);  // fresh, contiguous; shape {} for a full reduction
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

// sum / count, in place. count = number of input elements folded into each output.
Tensor divide_by_count(Tensor s, int64_t count, const char* op) {
  if (count == 0) throw invalid_argument(string(op) + ": mean of zero elements");
  const float c = static_cast<float>(count);
  for (float& v : s.data()) v /= c;
  return s;  // s is a by-value parameter: returned by move, no copy
}

}  // namespace

Tensor sum(const Tensor& t) { return reduce_sum(t, vector<bool>(t.shape.size(), true)); }

Tensor sum(const Tensor& t, size_t axis) {
  check_axis(t, axis, "sum");
  vector<bool> reduced(t.shape.size(), false);
  reduced[axis] = true;
  return reduce_sum(t, reduced);
}

Tensor mean(const Tensor& t) { return divide_by_count(sum(t), t.size(), "mean"); }

Tensor mean(const Tensor& t, size_t axis) {
  check_axis(t, axis, "mean");
  return divide_by_count(sum(t, axis), t.shape[axis], "mean");
}

}  // namespace tensorlite
