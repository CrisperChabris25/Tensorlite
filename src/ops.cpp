#include "tensorlite/ops.h"

#include <stdexcept>
#include <string>

using namespace std;

namespace tensorlite {

namespace {

// "[2, 3]" for error messages.
string shape_str(const vector<int64_t>& shape) {
  string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + to_string(shape[i]);
  return s + "]";
}

// sum(idx[k] * strides[k]) with NO bounds checks. Only for loops that generate idx
// themselves and so know it is in range; everything else should use Tensor::offset().
inline size_t unchecked_offset(const vector<size_t>& idx, const vector<size_t>& strides) {
  size_t pos = 0;
  for (size_t k = 0; k < idx.size(); ++k) pos += idx[k] * strides[k];
  return pos;
}

// Advance idx to the next multi-index of `shape` in row-major order, like an odometer:
// bump the last digit; if it reaches its dim, reset it to 0 and carry one to the left.
// (Callers run it exactly size() times, so the final wrap-around back to all zeros is
// harmless.)
inline void next_index(vector<size_t>& idx, const vector<int64_t>& shape) {
  for (size_t k = idx.size(); k > 0; --k) {
    if (++idx[k - 1] < static_cast<size_t>(shape[k - 1])) return;  // no carry: done
    idx[k - 1] = 0;                                                  // carry left
  }
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b) {
  if (a.shape != b.shape) {
    throw invalid_argument("add: shapes " + shape_str(a.shape) + " and " + shape_str(b.shape) +
                           " do not match");
  }
  Tensor out(a.shape);  // fresh, contiguous, row-major
  vector<size_t> idx(out.shape.size(), 0);
  // The odometer visits indices in row-major order, which is exactly the order of a
  // contiguous output's buffer, so out's flat position is just the counter i.
  for (size_t i = 0; i < out.data.size(); ++i) {
    out.data[i] = a.data[unchecked_offset(idx, a.strides)] + b.data[unchecked_offset(idx, b.strides)];
    next_index(idx, out.shape);
  }
  return out;
}

Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }

}  // namespace tensorlite
