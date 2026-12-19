#include "tensorlite/ops.h"

#include "strided.h"
#include "tensorlite/autograd.h"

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

namespace {

// THE element-wise loop, shared by add and mul (and sub/div later). `f` is the arithmetic
// on one pair of floats; it's a template parameter, so the compiler inlines it and the
// loop is as fast as if the + or * were written in it directly.
template <typename F>
Tensor broadcast_binary(const Tensor& a, const Tensor& b, F f) {
  const vector<size_t> out_shape = broadcast_shapes(to_size_t(a.shape), to_size_t(b.shape));
  // Broadcasting happens here and only here: both inputs become views of out's shape
  // (stride 0 on stretched dims, no data copied). From now on it's a same-shape loop.
  // detach(): the views are internal plumbing, not part of the graph (op records its own).
  const Tensor ea = a.detach().expand(out_shape);
  const Tensor eb = b.detach().expand(out_shape);
  Tensor out(to_int64(out_shape));  // fresh, contiguous, row-major

  // Each input starts at its own storage_offset inside its (possibly shared) buffer.
  const float* pa = ea.storage->data() + ea.storage_offset;
  const float* pb = eb.storage->data() + eb.storage_offset;
  float* po = out.data().data();

  vector<size_t> idx(out_shape.size(), 0);
  // The odometer visits output indices in row-major order, which is exactly the order of
  // a contiguous output's buffer, so out's flat position is just the counter i.
  const size_t n = out.data().size();
  for (size_t i = 0; i < n; ++i) {
    po[i] = f(pa[detail::unchecked_offset(idx, ea.strides)],
              pb[detail::unchecked_offset(idx, eb.strides)]);
    detail::next_index(idx, out.shape);
  }
  return out;
}

// THE one-input element-wise loop (relu now; neg/exp/log later): out[i] = f(t[i]) for
// every element, reading t through its strides, writing a fresh contiguous output.
template <typename F>
Tensor unary_map(const Tensor& t, F f) {
  Tensor out(t.shape);
  const float* pt = t.storage->data() + t.storage_offset;
  float* po = out.data().data();
  vector<size_t> idx(t.shape.size(), 0);
  const size_t n = out.data().size();
  for (size_t i = 0; i < n; ++i) {
    po[i] = f(pt[detail::unchecked_offset(idx, t.strides)]);
    detail::next_index(idx, t.shape);
  }
  return out;
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b) {
  Tensor out = broadcast_binary(a, b, [](float x, float y) { return x + y; });
  if (a.requires_grad() || b.requires_grad()) {
    // C = A + B: dC/dA = dC/dB = identity, so each input gets G -- summed back down to
    // its own shape if it was broadcast. Only the shapes are needed, not the values.
    record_op(out, {a, b}, [sa = a.shape, sb = b.shape](const Tensor& g) {
      return vector<Tensor>{sum_to(g, sa), sum_to(g, sb)};
    });
  }
  return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {
  Tensor out = broadcast_binary(a, b, [](float x, float y) { return x * y; });
  if (a.requires_grad() || b.requires_grad()) {
    // C = A * B: dC/dA = B, dC/dB = A (element-wise), then undo any broadcasting.
    // Capture detached copies: same storage, no node, so no cycle and no graph-building.
    record_op(out, {a, b}, [ad = a.detach(), bd = b.detach()](const Tensor& g) {
      return vector<Tensor>{sum_to(mul(g, bd), ad.shape), sum_to(mul(g, ad), bd.shape)};
    });
  }
  return out;
}

Tensor relu(const Tensor& x) {
  Tensor out = unary_map(x, [](float v) { return v > 0.0f ? v : 0.0f; });
  if (x.requires_grad()) {
    // d relu/dx = 1 where x > 0, else 0 (0 at the kink x == 0, as in PyTorch).
    // Capture detached x (never `out`: that would be a shared_ptr cycle).
    record_op(out, {x}, [xd = x.detach()](const Tensor& g) {
      const Tensor mask = unary_map(xd, [](float v) { return v > 0.0f ? 1.0f : 0.0f; });
      return vector<Tensor>{mul(g, mask)};
    });
  }
  return out;
}

Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }

Tensor operator*(const Tensor& a, const Tensor& b) { return mul(a, b); }

Tensor matmul(const Tensor& a, const Tensor& b) {
  if (a.shape.size() != 2 || b.shape.size() != 2 || a.shape[1] != b.shape[0]) {
    throw invalid_argument("matmul: shapes " + shape_str(a.shape) + " and " + shape_str(b.shape) +
                           " are not compatible (need {m,k} @ {k,n})");
  }
  const size_t m = static_cast<size_t>(a.shape[0]);
  const size_t kk = static_cast<size_t>(a.shape[1]);
  const size_t n = static_cast<size_t>(b.shape[1]);
  Tensor out({a.shape[0], b.shape[1]});  // fresh, contiguous, zero-filled

  // Read through strides (not the flat buffer), so transposed/strided views just work.
  // These are the same offsets at() computes, minus its per-call bounds checks.
  const float* pa = a.storage->data() + a.storage_offset;
  const float* pb = b.storage->data() + b.storage_offset;
  const size_t a0 = a.strides[0], a1 = a.strides[1];
  const size_t b0 = b.strides[0], b1 = b.strides[1];
  float* po = out.data().data();

  // Naive i-j-k order: out[i][j] is the dot product of row i of a with column j of b.
  // The inner k loop walks b DOWN a column (stride b0 = n for a contiguous b), which is
  // cache-unfriendly; Milestone 6 reorders to i-k-j and tiles.
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (size_t k = 0; k < kk; ++k) acc += pa[i * a0 + k * a1] * pb[k * b0 + j * b1];
      po[i * n + j] = acc;  // out is contiguous {m,n}: row stride n, column stride 1
    }
  }
  if (a.requires_grad() || b.requires_grad()) {
    // C = A @ B: dA = G @ B^T ({m,n}@{n,k} = {m,k}), dB = A^T @ G ({k,m}@{m,n} = {k,n}).
    // transpose() is a stride-swapping view and matmul reads through strides: no copies.
    // (The engine checks each returned grad has its parent's shape.)
    record_op(out, {a, b}, [ad = a.detach(), bd = b.detach()](const Tensor& g) {
      return vector<Tensor>{matmul(g, bd.transpose()), matmul(ad.transpose(), g)};
    });
  }
  return out;
}

}  // namespace tensorlite
