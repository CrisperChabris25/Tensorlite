// Milestone 5: softmax cross-entropy.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tensorlite/autograd.h"
#include "tensorlite/loss.h"
#include "tensorlite/tensor.h"

using namespace std;
using tensorlite::cross_entropy;
using tensorlite::Tensor;

TEST(Loss, CrossEntropyHandComputed) {
  Tensor x({2, 3});
  x.data() = {1, 2, 3, 1, 1, 1};
  x.set_requires_grad(true);
  Tensor L = cross_entropy(x, {2, 0});
  // Row 0: lse = log(e + e^2 + e^3) = 3.4076059, loss = lse - 3 = 0.4076059
  // Row 1: lse = log(3e) = 1 + log 3,           loss = lse - 1 = log 3 = 1.0986123
  // Mean: (0.4076059 + 1.0986123) / 2 = 0.7531091
  EXPECT_EQ(L.shape, (vector<int64_t>{}));
  EXPECT_NEAR(L.at({}), 0.7531091, 1e-6);

  L.backward();
  // Row 0: softmax [0.0900306, 0.2447285, 0.6652410] minus onehot(2), / 2
  // Row 1: softmax [1/3, 1/3, 1/3] minus onehot(0), / 2 -> [-1/3, 1/6, 1/6]
  const vector<float> expected = {0.0900306f / 2, 0.2447285f / 2, (0.6652410f - 1) / 2,
                                  -1.0f / 3,      1.0f / 6,       1.0f / 6};
  const vector<float> g = x.grad().to_vector();
  for (size_t i = 0; i < 6; ++i) EXPECT_NEAR(g[i], expected[i], 1e-6) << "i=" << i;
}

TEST(Loss, CrossEntropyHugeLogitsStayFinite) {
  Tensor x({2, 2});
  x.data() = {1000, -1000, -1000, 1000};  // naive exp(1000) = inf
  x.set_requires_grad(true);
  Tensor L = cross_entropy(x, {0, 0});
  // Row 0 is confidently right (loss ~0); row 1 is confidently wrong (loss 2000).
  EXPECT_TRUE(isfinite(L.at({})));
  EXPECT_NEAR(L.at({}), 1000.0f, 1e-3);
  L.backward();
  for (float v : x.grad().to_vector()) EXPECT_TRUE(isfinite(v));
  EXPECT_EQ(x.grad().to_vector(), (vector<float>{0, 0, -0.5f, 0.5f}));
}

TEST(Loss, CrossEntropyTransposedLogits) {
  Tensor x({3, 2});
  x.data() = {1, 1, 2, 1, 3, 1};  // transpose is [[1,2,3],[1,1,1]], the hand case above
  EXPECT_NEAR(cross_entropy(x.transpose(), {2, 0}).at({}), 0.7531091, 1e-6);
}

TEST(Loss, CrossEntropyErrors) {
  EXPECT_THROW(cross_entropy(Tensor({6}), {0}), invalid_argument);            // not 2-D
  EXPECT_THROW(cross_entropy(Tensor({2, 3}), {0}), invalid_argument);         // 1 target, 2 rows
  EXPECT_THROW(cross_entropy(Tensor({0, 3}), {}), invalid_argument);          // N == 0
  EXPECT_THROW(cross_entropy(Tensor({2, 3}), {0, 3}), out_of_range);          // 3 not in [0,3)
  EXPECT_THROW(cross_entropy(Tensor({2, 3}), {-1, 0}), out_of_range);
}
