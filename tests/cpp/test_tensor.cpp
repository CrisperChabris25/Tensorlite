// Milestone 0: the minimal Tensor (shape, data, size) plus strides and indexing.
#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tensorlite/tensor.h"

using namespace std;
using tensorlite::Tensor;

TEST(Tensor, StoresShape) {
  Tensor t({2, 3});
  EXPECT_EQ(t.shape, (vector<int64_t>{2, 3}));
}

TEST(Tensor, SizeIsProductOfShape) {
  EXPECT_EQ(Tensor({2, 3}).size(), 6);
  EXPECT_EQ(Tensor({2, 3, 4}).size(), 24);
  EXPECT_EQ(Tensor({5}).size(), 5);
}

TEST(Tensor, NewTensorIsAllZeros) {
  Tensor t({2, 3});
  ASSERT_EQ(t.data().size(), 6u);               // one float per element...
  for (float v : t.data()) EXPECT_EQ(v, 0.0f);  // ...and every one is 0
}

TEST(Tensor, Strides) {
  EXPECT_EQ(Tensor({2, 3}).strides, (vector<size_t>{3, 1}));
  EXPECT_EQ(Tensor({2, 3, 4}).strides, (vector<size_t>{12, 4, 1}));
}

TEST(Tensor, At) {
  Tensor t({2, 3});
  t.at({1, 2}) = 5.0f;              // write through the reference at() returns
  EXPECT_EQ(t.at({1, 2}), 5.0f);    // reads back
  EXPECT_EQ(t.data()[5], 5.0f);       // and landed at flat position 1*3 + 2*1 = 5

  const Tensor& ct = t;             // the const overload of at() reads too
  EXPECT_EQ(ct.at({1, 2}), 5.0f);

  EXPECT_THROW(t.at({2, 0}), out_of_range);     // row 2 doesn't exist (dim is 2)
  EXPECT_THROW(t.at({0}), out_of_range);        // wrong number of indices
}

TEST(Tensor, TransposeAndContiguous) {
  Tensor c({3, 2});
  c.data() = {0, 1, 2, 3, 4, 5};  // [[0,1],[2,3],[4,5]]
  Tensor ct = c.transpose();      // [[0,2,4],[1,3,5]]
  EXPECT_EQ(ct.shape, (vector<int64_t>{2, 3}));
  EXPECT_EQ(ct.strides, (vector<size_t>{1, 2}));     // swapped, not recomputed
  EXPECT_EQ(ct.storage.get(), c.storage.get());      // a view: same buffer
  EXPECT_FALSE(ct.is_contiguous());
  EXPECT_EQ(ct.at({0, 2}), 4.0f);
  EXPECT_EQ(ct.at({1, 0}), 1.0f);

  Tensor cc = ct.contiguous();                        // non-contiguous -> fresh copy
  EXPECT_TRUE(cc.is_contiguous());
  EXPECT_NE(cc.storage.get(), c.storage.get());
  EXPECT_EQ(cc.data(), (vector<float>{0, 2, 4, 1, 3, 5}));
  EXPECT_EQ(c.contiguous().storage.get(), c.storage.get());  // already contiguous -> same

  EXPECT_THROW(c.transpose(0, 2), out_of_range);
}
