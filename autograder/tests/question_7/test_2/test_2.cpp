#include "catch.hpp"
#include "nn_dense.h"

TEST_CASE("Question #7.2 Dense forward computes matmul plus bias") {
  utec::tf::layers::Dense dense(2, utec::tf::Activation::Linear);
  dense.build(utec::tf::Shape{4});
  utec::tf::Tensor<float> input(
      utec::tf::Shape{1, 4},
      std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});

  const auto output = dense.forward(input);

  REQUIRE((output.shape() == utec::tf::Shape{1, 2}));
  REQUIRE(output[0] == Approx(2.5));
  REQUIRE(output[1] == Approx(2.5));
  REQUIRE_THROWS_AS(utec::tf::layers::Dense(0), std::invalid_argument);
}
