#include "catch.hpp"
#include "nn_interfaces.h"

TEST_CASE("Question #4.1 Input layer exposes sample shape") {
  utec::tf::layers::Input input(utec::tf::Shape{8, 8, 1});

  input.build(utec::tf::Shape{});
  REQUIRE((input.output_shape() == utec::tf::Shape{8, 8, 1}));
  REQUIRE(input.parameters().empty());
}
