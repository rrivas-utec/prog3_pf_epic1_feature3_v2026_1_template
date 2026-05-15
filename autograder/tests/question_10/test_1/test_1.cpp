#include "catch.hpp"
#include "nn_flatten.h"

TEST_CASE("Question #10.1 Flatten build converts sample shape to feature count") {
  utec::tf::layers::Flatten flatten;
  flatten.build(utec::tf::Shape{3, 3, 4});

  REQUIRE((flatten.output_shape() == utec::tf::Shape{36}));
  REQUIRE(flatten.parameters().empty());
}
