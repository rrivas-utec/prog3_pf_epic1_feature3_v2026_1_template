#include "catch.hpp"
#include "nn_pooling.h"

TEST_CASE("Question #9.1 MaxPooling2D build computes output shape") {
  utec::tf::layers::MaxPooling2D pool({2, 2});
  pool.build(utec::tf::Shape{8, 8, 4});

  REQUIRE((pool.output_shape() == utec::tf::Shape{4, 4, 4}));
  REQUIRE(pool.parameters().empty());
}
