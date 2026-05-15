#include "catch.hpp"
#include "nn_activation.h"

TEST_CASE("Question #5.1 Linear, Relu and Softmax activations work") {
  utec::tf::Tensor<float> values(
      utec::tf::Shape{2, 3},
      std::vector<float>{-1.0f, 0.0f, 2.0f, 1.0f, 1.0f, 1.0f});

  const auto linear = utec::tf::apply_activation(values, utec::tf::Activation::Linear);
  const auto relu = utec::tf::apply_activation(values, utec::tf::Activation::Relu);
  const auto softmax = utec::tf::apply_activation(values, utec::tf::Activation::Softmax);

  REQUIRE(linear[0] == Approx(-1.0));
  REQUIRE(relu[0] == Approx(0.0));
  REQUIRE(relu[2] == Approx(2.0));
  REQUIRE(softmax[3] == Approx(1.0 / 3.0));
  REQUIRE(softmax[0] + softmax[1] + softmax[2] == Approx(1.0));
}
