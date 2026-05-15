#include "catch.hpp"
#include "nn_ops.h"

TEST_CASE("Question #3.1 matmul multiplies rank-2 tensors") {
  utec::tf::Tensor<float> lhs(
      utec::tf::Shape{2, 3},
      std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  utec::tf::Tensor<float> rhs(
      utec::tf::Shape{3, 2},
      std::vector<float>{1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f});

  const auto out = utec::tf::ops::matmul(lhs, rhs);

  REQUIRE((out.shape() == utec::tf::Shape{2, 2}));
  REQUIRE(out[0] == Approx(4.0));
  REQUIRE(out[1] == Approx(5.0));
  REQUIRE(out[2] == Approx(10.0));
  REQUIRE(out[3] == Approx(11.0));
}
