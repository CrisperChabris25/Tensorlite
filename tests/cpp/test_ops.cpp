// Milestone 2: element-wise add, with strided (non-contiguous) inputs.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tensorlite/autograd.h"
#include "tensorlite/ops.h"
#include "tensorlite/tensor.h"

using namespace std;
using tensorlite::Tensor;

namespace {
// A contiguous tensor of `shape` whose flat data is start, start+1, ...
Tensor iota(const vector<int64_t>& shape, float start) {
  Tensor t(shape);
  for (size_t i = 0; i < t.data().size(); ++i) t.data()[i] = start + static_cast<float>(i);
  return t;
}
}  // namespace

TEST(Ops, AddBasic) {
  Tensor a = iota({2, 3}, 0.0f);   // 0..5
  Tensor b = iota({2, 3}, 10.0f);  // 10..15
  Tensor c = a + b;
  EXPECT_EQ(c.shape, (vector<int64_t>{2, 3}));
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 3; ++j)
      EXPECT_EQ(c.at({i, j}), a.at({i, j}) + b.at({i, j})) << "at [" << i << "," << j << "]";
  // and spelled out: 0+10, 1+11, ... = 10, 12, ..., 20
  for (size_t i = 0; i < 6; ++i) EXPECT_EQ(c.data()[i], 10.0f + 2.0f * static_cast<float>(i));
}

TEST(Ops, AddNonContiguous) {
  // Data 0..5 read with strides {1,3} as shape {3,2}: element [i,j] = data[i + 3j] = j*3 + i.
  // This is the transpose of the contiguous {2,3} tensor [[0,1,2],[3,4,5]].
  Tensor t = iota({3, 2}, 0.0f);
  t.strides = {1, 3};
  Tensor ones({3, 2});
  for (float& v : ones.data()) v = 1.0f;

  Tensor c = t + ones;
  EXPECT_EQ(c.shape, (vector<int64_t>{3, 2}));
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 2; ++j)
      EXPECT_EQ(c.at({i, j}), static_cast<float>(j * 3 + i + 1)) << "at [" << i << "," << j << "]";
}

TEST(Ops, AddShapeMismatch) {
  // Trailing dims 3 vs 4: incompatible now, and still incompatible under broadcasting.
  EXPECT_THROW(Tensor({2, 3}) + Tensor({2, 4}), invalid_argument);
}

TEST(Ops, BroadcastShapes) {
  using tensorlite::broadcast_shapes;
  using S = vector<size_t>;
  EXPECT_EQ(broadcast_shapes({2, 3}, {3}), (S{2, 3}));           // missing dim counts as 1
  EXPECT_EQ(broadcast_shapes({3, 1}, {1, 4}), (S{3, 4}));        // 1s stretch both ways
  EXPECT_EQ(broadcast_shapes({2, 1, 4}, {3, 1}), (S{2, 3, 4}));  // right-aligned
  EXPECT_THROW(broadcast_shapes({2, 3}, {2}), invalid_argument); // 3 vs 2, neither is 1
}

TEST(Ops, AddBroadcast) {
  // {2,3} + {3}: the row r is added to every row of a.
  Tensor a = iota({2, 3}, 0.0f);  // [[0,1,2],[3,4,5]]
  Tensor r({3});
  r.data() = {10.0f, 20.0f, 30.0f};
  Tensor c = a + r;
  EXPECT_EQ(c.shape, (vector<int64_t>{2, 3}));
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 3; ++j)
      EXPECT_EQ(c.at({i, j}), a.at({i, j}) + r.at({j})) << "row case at [" << i << "," << j << "]";

  // {3,1} + {1,4}: an outer sum, out[i,j] = col[i] + row[j] = i + 10j.
  Tensor col = iota({3, 1}, 0.0f);  // 0,1,2
  Tensor row({1, 4});
  row.data() = {0.0f, 10.0f, 20.0f, 30.0f};
  Tensor d = col + row;
  EXPECT_EQ(d.shape, (vector<int64_t>{3, 4}));
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 4; ++j)
      EXPECT_EQ(d.at({i, j}), static_cast<float>(i + 10 * j)) << "outer case at [" << i << "," << j << "]";
}

TEST(Ops, AddBroadcastRow) {
  Tensor a = iota({2, 3}, 0.0f);  // [[0,1,2],[3,4,5]]
  Tensor r({3});
  r.data() = {10.0f, 20.0f, 30.0f};
  Tensor c = a + r;
  ASSERT_EQ(c.shape, (vector<int64_t>{2, 3}));
  const float expected[2][3] = {{10, 21, 32}, {13, 24, 35}};
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 3; ++j) EXPECT_EQ(c.at({i, j}), expected[i][j]) << "[" << i << "," << j << "]";
}

TEST(Ops, AddBroadcastOuter) {
  Tensor a({2, 1});
  a.data() = {1.0f, 2.0f};
  Tensor b({1, 3});
  b.data() = {10.0f, 20.0f, 30.0f};
  Tensor c = a + b;
  ASSERT_EQ(c.shape, (vector<int64_t>{2, 3}));
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 3; ++j)
      EXPECT_EQ(c.at({i, j}), a.at({i, 0}) + b.at({0, j})) << "[" << i << "," << j << "]";
}

TEST(Ops, AddBroadcastMismatch) {
  EXPECT_THROW(Tensor({2, 3}) + Tensor({4}), invalid_argument);  // trailing 3 vs 4
}

TEST(Tensor, ExpandSharesStorage) {
  Tensor r({3});
  r.data() = {10.0f, 20.0f, 30.0f};
  Tensor v = r.expand({2, 3});

  EXPECT_EQ(v.shape, (vector<int64_t>{2, 3}));
  EXPECT_EQ(v.strides, (vector<size_t>{0, 1}));  // new leading dim: stride 0
  EXPECT_EQ(v.storage.get(), r.storage.get());   // same buffer: nothing copied
  EXPECT_EQ(v.storage.use_count(), 2);           // two tensors own it
  EXPECT_EQ(v.data().size(), 3u);                // still 3 floats, not 6
  EXPECT_EQ(v.to_vector(), (vector<float>{10, 20, 30, 10, 20, 30}));

  // The catch: [0,1] and [1,1] are the SAME float. Writing one changes both, and r too.
  v.at({1, 1}) = 99.0f;
  EXPECT_EQ(v.at({0, 1}), 99.0f);
  EXPECT_EQ(r.at({1}), 99.0f);

  Tensor col({3, 1});
  EXPECT_EQ(col.expand({3, 4}).strides, (vector<size_t>{1, 0}));  // size-1 dim: stride 0
  EXPECT_THROW(col.expand({2, 4}), invalid_argument);  // 3 is neither 1 nor 2
  EXPECT_THROW(r.expand({}), invalid_argument);        // fewer dims than r
}

TEST(Ops, MatmulBasic) {
  Tensor A = iota({2, 3}, 0.0f);  // [[0,1,2],[3,4,5]]
  Tensor B = iota({3, 4}, 0.0f);  // [[0,1,2,3],[4,5,6,7],[8,9,10,11]]
  Tensor C = tensorlite::matmul(A, B);
  ASSERT_EQ(C.shape, (vector<int64_t>{2, 4}));
  // C[0][0] = row 0 of A . column 0 of B = 0*0 + 1*4 + 2*8  = 0 + 4 + 16  = 20
  // C[1][2] = row 1 of A . column 2 of B = 3*2 + 4*6 + 5*10 = 6 + 24 + 50 = 80
  // C[1][3] = row 1 of A . column 3 of B = 3*3 + 4*7 + 5*11 = 9 + 28 + 55 = 92
  const float expected[2][4] = {{20, 23, 26, 29}, {56, 68, 80, 92}};
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 4; ++j) EXPECT_EQ(C.at({i, j}), expected[i][j]) << "[" << i << "," << j << "]";
}

TEST(Ops, MatmulShapeMismatch) {
  EXPECT_THROW(tensorlite::matmul(Tensor({2, 3}), Tensor({2, 3})), invalid_argument);  // 3 != 2
  EXPECT_THROW(tensorlite::matmul(Tensor({2, 3, 1}), Tensor({1, 3})), invalid_argument);  // not 2-D
}

TEST(Ops, MatmulTransposedView) {
  Tensor C = iota({3, 2}, 0.0f);  // [[0,1],[2,3],[4,5]]
  Tensor Ct = C.transpose();      // [[0,2,4],[1,3,5]], strides {1,2}
  ASSERT_EQ(Ct.storage.get(), C.storage.get());  // really a view: same buffer...
  ASSERT_FALSE(Ct.is_contiguous());              // ...read through swapped strides
  Tensor B = iota({3, 4}, 0.0f);

  Tensor R = tensorlite::matmul(Ct, B);
  // R[0][0] = 0*0 + 2*4 + 4*8 = 40;  R[1][0] = 1*0 + 3*4 + 5*8 = 52
  // (A flat-buffer matmul would read Ct as [[0,1,2],[3,4,5]] and return A@B = [[20,...]].)
  const float expected[2][4] = {{40, 46, 52, 58}, {52, 61, 70, 79}};
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 4; ++j) EXPECT_EQ(R.at({i, j}), expected[i][j]) << "[" << i << "," << j << "]";

  EXPECT_EQ(R.to_vector(), tensorlite::matmul(Ct.contiguous(), B).to_vector());
}

TEST(Ops, MulBroadcast) {
  Tensor a = iota({2, 3}, 0.0f);  // [[0,1,2],[3,4,5]]
  Tensor r({3});
  r.data() = {10.0f, 20.0f, 30.0f};
  Tensor c = a * r;                // element-wise, row r scales every row
  ASSERT_EQ(c.shape, (vector<int64_t>{2, 3}));
  EXPECT_EQ(c.to_vector(), (vector<float>{0, 20, 60, 30, 80, 150}));
  EXPECT_THROW(Tensor({2, 3}) * Tensor({4}), invalid_argument);
}

TEST(Ops, ReluForward) {
  Tensor x({2, 3});
  x.data() = {-2, -0.5f, 0, 0.5f, 1, 3};
  EXPECT_EQ(tensorlite::relu(x).to_vector(), (vector<float>{0, 0, 0, 0.5f, 1, 3}));

  // Non-contiguous: transpose of [[-1,2,-3],[4,-5,6]] is [[-1,4],[2,-5],[-3,6]].
  Tensor y({2, 3});
  y.data() = {-1, 2, -3, 4, -5, 6};
  Tensor r = tensorlite::relu(y.transpose());
  EXPECT_EQ(r.shape, (vector<int64_t>{3, 2}));
  EXPECT_EQ(r.to_vector(), (vector<float>{0, 4, 2, 0, 0, 6}));
}

TEST(Ops, ReluBackwardMask) {
  Tensor x({5});
  x.data() = {-2, -0.1f, 0, 0.1f, 2};
  x.set_requires_grad(true);
  Tensor seed({5});
  seed.data() = {10, 20, 30, 40, 50};
  tensorlite::relu(x).backward(seed);
  // grad = seed where x > 0; 0 for negatives AND at x == 0 (PyTorch's convention).
  EXPECT_EQ(x.grad().to_vector(), (vector<float>{0, 0, 0, 40, 50}));
}
