#include <cmath>

#include "catch.hpp"
#include "nn_activation.h"
#include "nn_loss.h"

TEST_CASE("Question #5.2 CategoricalCrossentropy validates shapes and computes mean loss") {
  utec::tf::losses::CategoricalCrossentropy loss;
  utec::tf::Tensor<float> y_true(
      utec::tf::Shape{2, 3},
      std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
  utec::tf::Tensor<float> y_pred(
      utec::tf::Shape{2, 3},
      std::vector<float>{0.8f, 0.1f, 0.1f, 0.2f, 0.7f, 0.1f});

  const auto expected = (-std::log(0.8f) - std::log(0.7f)) / 2.0f;
  REQUIRE(loss(y_true, y_pred) == Approx(expected));
  REQUIRE_THROWS_AS(loss(y_true, utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 2})),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(utec::tf::apply_activation(utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 2, 1}),
                                     utec::tf::Activation::Softmax),
                    std::invalid_argument);
}
