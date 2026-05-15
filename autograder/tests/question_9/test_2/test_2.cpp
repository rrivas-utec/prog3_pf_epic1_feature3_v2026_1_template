#include "catch.hpp"
#include "nn_pooling.h"

TEST_CASE("Question #9.2 MaxPooling2D forward selects window maxima") {
  utec::tf::layers::MaxPooling2D pool({2, 2});
  pool.build(utec::tf::Shape{4, 4, 1});
  utec::tf::Tensor<float> image(
      utec::tf::Shape{1, 4, 4, 1},
      std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f,
                         5.0f, 6.0f, 7.0f, 8.0f,
                         9.0f, 10.0f, 11.0f, 12.0f,
                         13.0f, 14.0f, 15.0f, 16.0f});

  const auto output = pool.forward(image);

  REQUIRE((output.shape() == utec::tf::Shape{1, 2, 2, 1}));
  REQUIRE(output[0] == Approx(6.0));
  REQUIRE(output[3] == Approx(16.0));
  REQUIRE_THROWS_AS((utec::tf::layers::MaxPooling2D({0, 2})), std::invalid_argument);
}
