#include "catch.hpp"
#include "neural_network.h"

TEST_CASE("Question #11.1 Sequential chains layers and predicts output shape") {
  utec::tf::Sequential model;
  model.add(utec::tf::layers::Input(utec::tf::Shape{8, 8, 1}));
  model.add(utec::tf::layers::Conv2D(4, {3, 3}, utec::tf::Activation::Relu));
  model.add(utec::tf::layers::MaxPooling2D({2, 2}));
  model.add(utec::tf::layers::Flatten());
  model.add(utec::tf::layers::Dense(3, utec::tf::Activation::Softmax));
  model.compile(utec::tf::optimizers::SGD(0.01f), utec::tf::losses::CategoricalCrossentropy{});

  const auto pred = model.predict(utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 8, 8, 1}));

  REQUIRE(model.compiled());
  REQUIRE((pred.shape() == utec::tf::Shape{2, 3}));
  REQUIRE(pred[0] + pred[1] + pred[2] == Approx(1.0));
}
