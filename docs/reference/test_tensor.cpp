#include <gtest/gtest.h>

#include <stdexcept>

#include "tensorlite/tensor.h"

using tensorlite::Shape;
using tensorlite::Tensor;

TEST(Strides, RowMajor) {
  EXPECT_EQ(tensorlite::contiguous_strides({2, 3, 4}), (Shape{12, 4, 1}));
  EXPECT_EQ(tensorlite::contiguous_strides({5}), (Shape{1}));
  EXPECT_TRUE(tensorlite::contiguous_strides({}).empty());
}

TEST(Tensor, ConstructAndIndex) {
  Tensor t({1, 2, 3, 4, 5, 6}, {2, 3});
  EXPECT_EQ(t.numel(), 6);
  EXPECT_FLOAT_EQ(t.at({1, 2}), 6.0f);
  t.set({0, 1}, -1.0f);
  EXPECT_FLOAT_EQ(t.at({0, 1}), -1.0f);
}

TEST(Tensor, Errors) {
  EXPECT_THROW(Tensor({1, 2, 3}, {2, 2}), std::invalid_argument);
  EXPECT_THROW(tensorlite::zeros({2, 2}).at({2, 0}), std::out_of_range);
}
