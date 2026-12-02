// Milestone 3: sum and mean, over one axis and over everything.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tensorlite/reduce.h"
#include "tensorlite/tensor.h"

using namespace std;
using tensorlite::Tensor;

TEST(Reduce, SumAxes) {
  Tensor A({2, 3});
  A.data() = {0, 1, 2, 3, 4, 5};  // [[0,1,2],[3,4,5]]

  Tensor s0 = tensorlite::sum(A, 0);  // down the columns: 0+3, 1+4, 2+5
  EXPECT_EQ(s0.shape, (vector<int64_t>{3}));
  EXPECT_EQ(s0.to_vector(), (vector<float>{3, 5, 7}));

  Tensor s1 = tensorlite::sum(A, 1);  // along the rows: 0+1+2, 3+4+5
  EXPECT_EQ(s1.shape, (vector<int64_t>{2}));
  EXPECT_EQ(s1.to_vector(), (vector<float>{3, 12}));

  Tensor s = tensorlite::sum(A);  // everything, as a 0-dim tensor
  EXPECT_EQ(s.shape, (vector<int64_t>{}));
  EXPECT_EQ(s.at({}), 15.0f);

  EXPECT_EQ(tensorlite::mean(A, 1).to_vector(), (vector<float>{1, 4}));
  EXPECT_EQ(tensorlite::mean(A, 0).to_vector(), (vector<float>{1.5f, 2.5f, 3.5f}));

  EXPECT_THROW(tensorlite::sum(A, 2), out_of_range);
}
