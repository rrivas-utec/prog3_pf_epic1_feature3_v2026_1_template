#include "catch.hpp"
#include "nn_flatten.h"

TEST_CASE("Question #10.2 Flatten forward preserves row-major batch order") {
  utec::tf::layers::Flatten flatten;
  flatten.build(utec::tf::Shape{2, 2, 1});
  utec::tf::Tensor<float> input(
      utec::tf::Shape{2, 2, 2, 1},
      std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f,
                         5.0f, 6.0f, 7.0f, 8.0f});

  const auto output = flatten.forward(input);

  REQUIRE((output.shape() == utec::tf::Shape{2, 4}));
  REQUIRE(output[0] == Approx(1.0));
  REQUIRE(output[3] == Approx(4.0));
  REQUIRE(output[4] == Approx(5.0));
  REQUIRE(output[7] == Approx(8.0));
}
