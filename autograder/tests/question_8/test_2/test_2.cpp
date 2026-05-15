#include "catch.hpp"
#include "nn_convolution.h"

TEST_CASE("Question #8.2 Conv2D forward adds bias and activation") {
  utec::tf::layers::Conv2D conv(1, {2, 2}, utec::tf::Activation::Linear);
  conv.build(utec::tf::Shape{3, 3, 1});
  utec::tf::Tensor<float> image(
      utec::tf::Shape{1, 3, 3, 1},
      std::vector<float>{1.0f, 2.0f, 3.0f,
                         4.0f, 5.0f, 6.0f,
                         7.0f, 8.0f, 9.0f});

  const auto output = conv.forward(image);

  REQUIRE((output.shape() == utec::tf::Shape{1, 2, 2, 1}));
  REQUIRE(output[0] == Approx(3.0));
  REQUIRE(output[3] == Approx(7.0));
  REQUIRE_THROWS_AS((utec::tf::layers::Conv2D(4, {0, 3}, utec::tf::Activation::Relu)),
                    std::invalid_argument);
}
