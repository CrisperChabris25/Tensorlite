// Internal (not installed, not public): helpers for loops that walk a tensor's strides.
// Shared by tensor.cpp (to_vector) and ops.cpp (element-wise ops) so there is exactly
// one odometer in the codebase.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tensorlite {
namespace detail {

// sum(idx[k] * strides[k]) with NO bounds checks. Only for loops that generate idx
// themselves and so know it is in range; everything else should use Tensor::offset().
inline std::size_t unchecked_offset(const std::vector<std::size_t>& idx,
                                    const std::vector<std::size_t>& strides) {
  std::size_t pos = 0;
  for (std::size_t k = 0; k < idx.size(); ++k) pos += idx[k] * strides[k];
  return pos;
}

// Advance idx to the next multi-index of `shape` in row-major order, like an odometer:
// bump the last digit; if it reaches its dim, reset it to 0 and carry one to the left.
// After exactly size() calls idx is back to all zeros (the last call carries out of every
// digit). Element-wise loops ignore that; reduce.cpp relies on it to reuse idx.
inline void next_index(std::vector<std::size_t>& idx, const std::vector<std::int64_t>& shape) {
  for (std::size_t k = idx.size(); k > 0; --k) {
    if (++idx[k - 1] < static_cast<std::size_t>(shape[k - 1])) return;  // no carry: done
    idx[k - 1] = 0;                                                       // carry left
  }
}

}  // namespace detail
}  // namespace tensorlite
