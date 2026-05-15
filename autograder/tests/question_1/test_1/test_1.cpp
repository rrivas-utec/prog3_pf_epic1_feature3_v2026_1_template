#include "catch.hpp"
#include "shape.h"

TEST_CASE("Question #1.1 Shape stores dimensions and computes total size") {
  utec::tf::Shape shape{2, 3, 4};

  REQUIRE(shape.rank() == 3);
  REQUIRE(shape.size() == 3);
  REQUIRE(shape[0] == 2);
  REQUIRE(shape[1] == 3);
  REQUIRE(shape[2] == 4);
  REQUIRE(shape.total_size() == 24);
  REQUIRE((shape == utec::tf::Shape{2, 3, 4}));
}
