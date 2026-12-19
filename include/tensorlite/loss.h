// tensorlite: loss functions (Milestone 5).
#pragma once

#include <cstdint>
#include <vector>

#include "tensorlite/tensor.h"

namespace tensorlite {

// Mean softmax cross-entropy of `logits` {N, C} (any strides) against N class indices.
// Returns a 0-dim tensor: (1/N) * sum_i [ logsumexp(logits[i]) - logits[i][targets[i]] ].
// Computed with the log-sum-exp trick, so huge logits (|x| ~ 1e4) don't overflow.
// Gradient: (softmax(logits) - onehot(targets)) / N, times the incoming scalar grad.
// Throws std::invalid_argument if logits isn't 2-D, N == 0 or targets.size() != N, and
// std::out_of_range for a target outside [0, C).
Tensor cross_entropy(const Tensor& logits, const std::vector<std::int64_t>& targets);

}  // namespace tensorlite
