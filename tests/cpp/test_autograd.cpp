// Milestone 4: autograd checked against finite differences, plus hand-computed cases.
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

#include "tensorlite/autograd.h"
#include "tensorlite/ops.h"
#include "tensorlite/reduce.h"
#include "tensorlite/tensor.h"

using namespace std;
using tensorlite::Tensor;

namespace {

using Fn = function<Tensor(const vector<Tensor>&)>;

// A tensor of `shape` with values uniform in [-1, 1] from `rng`.
Tensor uniform(const vector<int64_t>& shape, mt19937& rng) {
  uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Tensor t(shape);
  for (float& v : t.data()) v = dist(rng);
  return t;
}

// L = sum(out * W), accumulated in double so the finite difference isn't drowned in the
// rounding error of the sum itself.
double weighted_sum(const Tensor& out, const Tensor& w) {
  const vector<float> o = out.to_vector(), wv = w.to_vector();
  double s = 0.0;
  for (size_t i = 0; i < o.size(); ++i) s += static_cast<double>(o[i]) * wv[i];
  return s;
}

// Checks every input's analytic gradient against central differences.
//   scalar:   L = sum(f(inputs) * W) for a fixed random W in f's output shape
//   analytic: f(inputs).backward(W)  (dL/d(out) = W, so this is exactly dL/d(inputs))
//   numeric:  (L(x+h) - L(x-h)) / step for each element x of each input
// Returns true if all agree within tol * (1 + |numeric|); prints every mismatch.
bool gradcheck(const Fn& f, vector<Tensor> inputs, double tol = 1e-4, unsigned seed = 1234) {
  for (Tensor& t : inputs) t.set_requires_grad(true);
  mt19937 rng(seed);

  Tensor out = f(inputs);
  const Tensor w = uniform(out.shape, rng);
  out.backward(w);  // analytic grads, computed BEFORE we start perturbing the inputs

  const float h = 1e-2f;
  bool ok = true;
  for (size_t n = 0; n < inputs.size(); ++n) {
    const vector<float> analytic = inputs[n].grad().to_vector();
    vector<float>& x = inputs[n].data();  // inputs are fresh, contiguous: flat i = element i
    for (size_t i = 0; i < x.size(); ++i) {
      const float orig = x[i];
      const float xp = orig + h, xm = orig - h;
      x[i] = xp;
      const double lp = weighted_sum(f(inputs), w);
      x[i] = xm;
      const double lm = weighted_sum(f(inputs), w);
      x[i] = orig;
      // The step that was actually taken, as stored in float32 (not exactly 2h).
      const double step = static_cast<double>(xp) - static_cast<double>(xm);
      const double numeric = (lp - lm) / step;
      if (fabs(analytic[i] - numeric) > tol * (1.0 + fabs(numeric))) {
        ADD_FAILURE() << "gradcheck: input " << n << ", flat index " << i
                      << ": analytic " << analytic[i] << " vs numeric " << numeric;
        ok = false;
      }
    }
  }
  return ok;
}

Tensor iota(const vector<int64_t>& shape) {
  Tensor t(shape);
  for (size_t i = 0; i < t.data().size(); ++i) t.data()[i] = static_cast<float>(i);
  return t;
}

}  // namespace

TEST(Autograd, GradAdd) {
  mt19937 rng(1);
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return v[0] + v[1]; },
                        {uniform({2, 3}, rng), uniform({2, 3}, rng)}));
}

TEST(Autograd, GradMul) {
  mt19937 rng(2);
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return v[0] * v[1]; },
                        {uniform({2, 3}, rng), uniform({2, 3}, rng)}));
  // x used twice by one op: both uses must add up, d(x*x)/dx = 2x.
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return v[0] * v[0]; }, {uniform({2, 3}, rng)}));

  Tensor x = uniform({2, 3}, rng);
  x.set_requires_grad(true);
  (x * x).backward();
  const vector<float> xv = x.to_vector(), gv = x.grad().to_vector();
  for (size_t i = 0; i < xv.size(); ++i) EXPECT_FLOAT_EQ(gv[i], 2.0f * xv[i]) << "i=" << i;
}

TEST(Autograd, GradMatmul) {
  mt19937 rng(3);
  // Non-square on purpose: a missing or misplaced transpose gives the wrong shape.
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return tensorlite::matmul(v[0], v[1]); },
                        {uniform({3, 4}, rng), uniform({4, 5}, rng)}));

  // Hand check with seed = ones: dA = 1 @ B^T -> each row is B's row sums (6, 22, 38);
  // dB = A^T @ 1 -> row k is A's column-k sum (3, 5, 7) repeated.
  Tensor A = iota({2, 3}), B = iota({3, 4});
  A.set_requires_grad(true);
  B.set_requires_grad(true);
  tensorlite::matmul(A, B).backward();
  EXPECT_EQ(A.grad().shape, A.shape);
  EXPECT_EQ(B.grad().shape, B.shape);
  EXPECT_EQ(A.grad().to_vector(), (vector<float>{6, 22, 38, 6, 22, 38}));
  EXPECT_EQ(B.grad().to_vector(), (vector<float>{3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7}));
}

TEST(Autograd, GradSum) {
  mt19937 rng(4);
  const Tensor a = uniform({3, 4}, rng);
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return tensorlite::sum(v[0]); }, {a}));
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return tensorlite::sum(v[0], 0); }, {a}));
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return tensorlite::sum(v[0], 1); }, {a}));
}

TEST(Autograd, GradMean) {
  mt19937 rng(5);
  const Tensor a = uniform({3, 4}, rng);
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return tensorlite::mean(v[0]); }, {a}));
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return tensorlite::mean(v[0], 0); }, {a}));
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return tensorlite::mean(v[0], 1); }, {a}));
}

TEST(Autograd, GradBroadcastAdd) {
  mt19937 rng(6);
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return v[0] + v[1]; },
                        {uniform({3, 4}, rng), uniform({4}, rng)}));     // row added to every row
  EXPECT_TRUE(gradcheck([](const vector<Tensor>& v) { return v[0] + v[1]; },
                        {uniform({3, 4}, rng), uniform({3, 1}, rng)}));  // column to every column
}

TEST(Autograd, GradChain) {
  mt19937 rng(7);
  // L = sum(A @ B + c): a Linear layer ({3,4} @ {4,5} + bias {5}) followed by a sum loss.
  auto f = [](const vector<Tensor>& v) { return tensorlite::sum(tensorlite::matmul(v[0], v[1]) + v[2]); };
  EXPECT_TRUE(gradcheck(f, {uniform({3, 4}, rng), uniform({4, 5}, rng), uniform({5}, rng)}));

  // Hand check: c is added once to each of the 3 rows, so dL/dc = 3 everywhere.
  Tensor A = uniform({3, 4}, rng), B = uniform({4, 5}, rng), c = uniform({5}, rng);
  for (Tensor* t : {&A, &B, &c}) t->set_requires_grad(true);
  Tensor L = f({A, B, c});
  EXPECT_EQ(L.shape, (vector<int64_t>{}));  // a 0-dim loss
  L.backward();
  EXPECT_EQ(c.grad().to_vector(), (vector<float>(5, 3.0f)));
}
