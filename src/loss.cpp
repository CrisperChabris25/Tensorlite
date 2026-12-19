#include "tensorlite/loss.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "tensorlite/autograd.h"

using namespace std;

namespace tensorlite {

Tensor cross_entropy(const Tensor& logits, const vector<int64_t>& targets) {
  if (logits.shape.size() != 2) {
    throw invalid_argument("cross_entropy: logits must be 2-D {N, C}, got " +
                           to_string(logits.shape.size()) + "-D");
  }
  const int64_t N = logits.shape[0], C = logits.shape[1];
  if (N == 0) throw invalid_argument("cross_entropy: empty batch (N == 0)");
  if (static_cast<int64_t>(targets.size()) != N) {
    throw invalid_argument("cross_entropy: " + to_string(targets.size()) + " targets for " +
                           to_string(N) + " rows of logits");
  }
  for (size_t i = 0; i < targets.size(); ++i) {
    if (targets[i] < 0 || targets[i] >= C) {
      throw out_of_range("cross_entropy: target " + to_string(targets[i]) + " at row " +
                         to_string(i) + " outside [0, " + to_string(C) + ")");
    }
  }

  // Read through strides so transposed/expanded logits work.
  const float* base = logits.storage->data() + logits.storage_offset;
  const size_t s0 = logits.strides[0], s1 = logits.strides[1];
  const size_t n = static_cast<size_t>(N), c = static_cast<size_t>(C);

  Tensor probs({N, C});  // softmax, cached for backward (plain tensor: no node, no cycle)
  float* pp = probs.data().data();
  double total = 0.0;    // sum of row losses; double so N rows don't add rounding error
  for (size_t i = 0; i < n; ++i) {
    const float* row = base + i * s0;
    // Log-sum-exp trick: lse = m + log(sum_j exp(x_j - m)), with m = max_j x_j. Every
    // exponent is <= 0, so exp can't overflow, and the largest term is exactly 1, so the
    // sum is in [1, C] and the log is safe too.
    float m = row[0];
    for (size_t j = 1; j < c; ++j) m = max(m, row[j * s1]);
    double sum = 0.0;
    for (size_t j = 0; j < c; ++j) sum += exp(static_cast<double>(row[j * s1]) - m);
    const double lse = m + log(sum);
    total += lse - row[static_cast<size_t>(targets[i]) * s1];
    for (size_t j = 0; j < c; ++j)  // softmax_j = exp(x_j - lse)
      pp[i * c + j] = static_cast<float>(exp(static_cast<double>(row[j * s1]) - lse));
  }

  Tensor out(vector<int64_t>{});  // 0-dim mean loss
  out.data()[0] = static_cast<float>(total / static_cast<double>(n));

  if (logits.requires_grad()) {
    record_op(out, {logits}, [probs, targets, n, c](const Tensor& g) {
      // dL/dx_ij = g * (softmax_ij - [j == target_i]) / N
      const float scale = g.at({}) / static_cast<float>(n);
      Tensor grad({static_cast<int64_t>(n), static_cast<int64_t>(c)});
      const float* pp = probs.data().data();
      float* pg = grad.data().data();
      for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < c; ++j) pg[i * c + j] = pp[i * c + j] * scale;
        pg[i * c + static_cast<size_t>(targets[i])] -= scale;  // minus one-hot
      }
      return vector<Tensor>{grad};
    });
  }
  return out;
}

}  // namespace tensorlite
