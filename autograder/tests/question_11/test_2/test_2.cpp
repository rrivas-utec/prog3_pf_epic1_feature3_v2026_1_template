#include "catch.hpp"
#include "neural_network.h"

TEST_CASE("Question #11.2 Sequential exposes deterministic trainable parameters") {
  utec::tf::Sequential model;
  model.add(utec::tf::layers::Input(utec::tf::Shape{8, 8, 1}));
  model.add(utec::tf::layers::Conv2D(4, {3, 3}, utec::tf::Activation::Relu));
  model.add(utec::tf::layers::MaxPooling2D({2, 2}));
  model.add(utec::tf::layers::Flatten());
  model.add(utec::tf::layers::Dense(3, utec::tf::Activation::Softmax));

  const auto params = model.parameters();

  REQUIRE(params.contains("conv2d_0/weights"));
  REQUIRE(params.contains("conv2d_0/bias"));
  REQUIRE(params.contains("dense_0/weights"));
  REQUIRE(params.contains("dense_0/bias"));
  REQUIRE((params.at("conv2d_0/weights").shape() == utec::tf::Shape{3, 3, 1, 4}));
  REQUIRE((params.at("dense_0/weights").shape() == utec::tf::Shape{36, 3}));
  REQUIRE_FALSE(params.contains("maxpooling2d_0/weights"));
}
