#include "tensorlite/ops.h"

#include "strided.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

using namespace std;

namespace tensorlite {

namespace {

// "[2, 3]" for error messages. A template so it works for both int64_t shapes
// (Tensor::shape) and size_t shapes (broadcast_shapes).
template <typename T>
string shape_str(const vector<T>& shape) {
  string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + to_string(shape[i]);
  return s + "]";
}

// Tensor::shape is int64_t, broadcast_shapes works in size_t: convert at the boundary.
// Safe because the Tensor constructor already rejected negative dims.
vector<size_t> to_size_t(const vector<int64_t>& shape) { return {shape.begin(), shape.end()}; }
vector<int64_t> to_int64(const vector<size_t>& shape) { return {shape.begin(), shape.end()}; }

// Strides for reading tensor `t` as if it had shape `out` (which t broadcasts to).
// Right-align t's dims with out's. For each output dim k:
//   - t has no dim there (k is in the padded part on the left) -> stride 0
//   - t's dim is 1 (stretched to out[k])                      -> stride 0
//   - otherwise                                                -> t's own stride
// Stride 0 means "moving along this output dim doesn't move in t's memory": the same
// element is read again, which is all broadcasting is. Nothing is copied.
vector<size_t> broadcast_strides(const Tensor& t, const vector<size_t>& out) {
  vector<size_t> strides(out.size(), 0);
  const size_t pad = out.size() - t.shape.size();  // out has at least t's rank
  for (size_t k = pad; k < out.size(); ++k) {
    const size_t j = k - pad;  // matching dim of t
    strides[k] = (t.shape[j] == 1) ? 0 : t.strides[j];
  }
  return strides;
}

}  // namespace

vector<size_t> broadcast_shapes(const vector<size_t>& a, const vector<size_t>& b) {
  const size_t n = max(a.size(), b.size());
  vector<size_t> out(n);
  // Walk from the right. i counts positions from the end: i = 1 is the last dim.
  for (size_t i = 1; i <= n; ++i) {
    const size_t da = (i <= a.size()) ? a[a.size() - i] : 1;  // missing dim counts as 1
    const size_t db = (i <= b.size()) ? b[b.size() - i] : 1;
    if (da != db && da != 1 && db != 1) {
      throw invalid_argument("shapes " + shape_str(a) + " and " + shape_str(b) +
                             " cannot be broadcast together");
    }
    out[n - i] = (da == 1) ? db : da;  // the non-1 one, or 1 if both are 1
  }
  return out;
}

Tensor add(const Tensor& a, const Tensor& b) {
  const vector<size_t> out_shape = broadcast_shapes(to_size_t(a.shape), to_size_t(b.shape));
  Tensor out(to_int64(out_shape));  // fresh, contiguous, row-major
  const vector<size_t> sa = broadcast_strides(a, out_shape);
  const vector<size_t> sb = broadcast_strides(b, out_shape);

  // Each input starts at its own storage_offset inside its (possibly shared) buffer.
  const float* pa = a.storage->data() + a.storage_offset;
  const float* pb = b.storage->data() + b.storage_offset;
  float* po = out.data().data();

  vector<size_t> idx(out_shape.size(), 0);
  // The odometer visits output indices in row-major order, which is exactly the order of
  // a contiguous output's buffer, so out's flat position is just the counter i.
  const size_t n = out.data().size();
  for (size_t i = 0; i < n; ++i) {
    po[i] = pa[detail::unchecked_offset(idx, sa)] + pb[detail::unchecked_offset(idx, sb)];
    detail::next_index(idx, out.shape);
  }
  return out;
}

Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }

}  // namespace tensorlite
