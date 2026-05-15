#include "catch.hpp"
#include "nn_ops.h"
#include "tensor_backend.h"

TEST_CASE("Question #2.2 Tensor backend rejects invalid data and nn_ops rejects bad ranks") {
  REQUIRE_THROWS_AS((utec::tf::Tensor<float>(utec::tf::Shape{2, 2}, std::vector<float>{1.0f, 2.0f})),
                    std::invalid_argument);

  utec::tf::Tensor<float> vector(utec::tf::Shape{3},
                                 std::vector<float>{1.0f, 2.0f, 3.0f});
  utec::tf::Tensor<float> matrix(utec::tf::Shape{3, 1},
                                 std::vector<float>{1.0f, 2.0f, 3.0f});
  REQUIRE_THROWS_AS(utec::tf::ops::matmul(vector, matrix), std::invalid_argument);
}
