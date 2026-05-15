#include "catch.hpp"
#include "nn_convolution.h"

TEST_CASE("Question #8.1 Conv2D build initializes weights and bias") {
  utec::tf::layers::Conv2D conv(4, {3, 3}, utec::tf::Activation::Relu);
  conv.build(utec::tf::Shape{8, 8, 1});

  const auto params = conv.parameters();
  REQUIRE((conv.output_shape() == utec::tf::Shape{6, 6, 4}));
  REQUIRE(params.contains("weights"));
  REQUIRE(params.contains("bias"));
  REQUIRE((params.at("weights").shape() == utec::tf::Shape{3, 3, 1, 4}));
  REQUIRE((params.at("bias").shape() == utec::tf::Shape{4}));
}
