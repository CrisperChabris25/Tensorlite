// Milestone 5: zero_grad and in-place optimizer steps.
#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "tensorlite/autograd.h"
#include "tensorlite/optim.h"
#include "tensorlite/reduce.h"
#include "tensorlite/tensor.h"

using namespace std;
using tensorlite::Tensor;

namespace {
Tensor vec(vector<float> v) {
  Tensor t({static_cast<int64_t>(v.size())});
  t.data() = std::move(v);
  return t;
}
}  // namespace

TEST(Optim, ZeroGrad) {
  Tensor p = vec({1, 2});
  p.set_requires_grad(true);
  EXPECT_FALSE(p.has_grad());
  tensorlite::sum(p).backward();
  EXPECT_TRUE(p.has_grad());
  p.zero_grad();
  EXPECT_FALSE(p.has_grad());
  EXPECT_THROW(p.grad(), runtime_error);
  tensorlite::sum(p).backward();                       // starts fresh: 1, not 1 + 1
  EXPECT_EQ(p.grad().to_vector(), (vector<float>{1, 1}));
}

TEST(Optim, SgdOneStep) {
  Tensor p = vec({1, 2});
  p.set_requires_grad(true);
  const Tensor storage_before = p;  // same storage: in-place means it changes too
  tensorlite::sgd_step_(p, vec({0.5f, -1}), 0.1);
  // 1 - 0.1*0.5 = 0.95;  2 - 0.1*(-1) = 2.1
  EXPECT_FLOAT_EQ(p.to_vector()[0], 0.95f);
  EXPECT_FLOAT_EQ(p.to_vector()[1], 2.1f);
  EXPECT_EQ(storage_before.storage.get(), p.storage.get());
  EXPECT_TRUE(p.requires_grad() && p.is_leaf());  // still a leaf, no graph built
  EXPECT_THROW(tensorlite::sgd_step_(p, vec({1, 2, 3}), 0.1), invalid_argument);
}

TEST(Optim, AdamOneStep) {
  Tensor p = vec({1, 2}), m = vec({0, 0}), v = vec({0, 0});
  const Tensor g = vec({0.5f, -1});
  tensorlite::adam_step_(p, g, m, v, 0.1, 0.9, 0.999, 1e-8, 1);
  // m = 0.1*g = [0.05, -0.1];  v = 0.001*g^2 = [0.00025, 0.001]
  EXPECT_FLOAT_EQ(m.to_vector()[0], 0.05f);
  EXPECT_FLOAT_EQ(m.to_vector()[1], -0.1f);
  EXPECT_FLOAT_EQ(v.to_vector()[0], 0.00025f);
  EXPECT_FLOAT_EQ(v.to_vector()[1], 0.001f);
  // Step 1: m_hat = m/0.1 = g, v_hat = v/0.001 = g^2, so the update is lr*g/(|g|+eps):
  // lr * sign(g) up to eps. p = [1 - 0.1, 2 + 0.1] = [0.9, 2.1].
  EXPECT_NEAR(p.to_vector()[0], 0.9f, 1e-6);
  EXPECT_NEAR(p.to_vector()[1], 2.1f, 1e-6);

  Tensor nc = Tensor({2, 3}).transpose();
  EXPECT_THROW(tensorlite::sgd_step_(nc, Tensor({3, 2}), 0.1), invalid_argument);
  EXPECT_THROW(tensorlite::adam_step_(p, g, m, v, 0.1, 0.9, 0.999, 1e-8, 0), invalid_argument);
}
