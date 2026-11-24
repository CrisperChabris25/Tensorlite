// Milestone 0 (rebuilt): the minimal Tensor — shape, data, size(), zero-initialised.
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "tensorlite/tensor.h"

using tensorlite::Tensor;

TEST(Tensor, StoresShape) {
  Tensor t({2, 3});
  EXPECT_EQ(t.shape, (std::vector<std::int64_t>{2, 3}));
}

TEST(Tensor, SizeIsProductOfShape) {
  EXPECT_EQ(Tensor({2, 3}).size(), 6);
  EXPECT_EQ(Tensor({2, 3, 4}).size(), 24);
  EXPECT_EQ(Tensor({5}).size(), 5);
}

TEST(Tensor, NewTensorIsAllZeros) {
  Tensor t({2, 3});
  ASSERT_EQ(t.data.size(), 6u);  // data has one float per element...
  for (float v : t.data) EXPECT_EQ(v, 0.0f);  // ...and every one is 0
}
