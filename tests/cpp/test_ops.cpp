// Milestone 2: element-wise add, with strided (non-contiguous) inputs.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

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
