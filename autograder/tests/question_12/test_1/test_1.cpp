#include "catch.hpp"
#include "neural_network.h"

TEST_CASE("Question #12.1 Invalid layer configuration throws standard exceptions") {
  REQUIRE_THROWS_AS(utec::tf::layers::Dense(0), std::invalid_argument);
  REQUIRE_THROWS_AS((utec::tf::layers::Conv2D(4, {0, 3}, utec::tf::Activation::Relu)),
                    std::invalid_argument);
  REQUIRE_THROWS_AS((utec::tf::layers::MaxPooling2D({0, 2})), std::invalid_argument);

  utec::tf::layers::Conv2D conv(2, {5, 5}, utec::tf::Activation::Linear);
  REQUIRE_THROWS_AS(conv.build(utec::tf::Shape{3, 3, 1}), std::invalid_argument);
}
