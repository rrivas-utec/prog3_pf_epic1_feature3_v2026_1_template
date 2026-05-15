#include "catch.hpp"
#include "neural_network.h"

TEST_CASE("Question #12.2 Sequential rejects incompatible prediction batches") {
  utec::tf::Sequential model;
  model.add(utec::tf::layers::Input(utec::tf::Shape{8, 8, 1}));
  model.add(utec::tf::layers::Conv2D(4, {3, 3}, utec::tf::Activation::Relu));
  model.add(utec::tf::layers::MaxPooling2D({2, 2}));
  model.add(utec::tf::layers::Flatten());
  model.add(utec::tf::layers::Dense(3, utec::tf::Activation::Softmax));

  REQUIRE_NOTHROW(model.predict(utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 8, 8, 1})));
  REQUIRE_THROWS_AS(model.predict(utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 7, 7, 1})),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(model.predict(utec::tf::Tensor<float>::ones(utec::tf::Shape{8, 8, 1})),
                    std::invalid_argument);
}
