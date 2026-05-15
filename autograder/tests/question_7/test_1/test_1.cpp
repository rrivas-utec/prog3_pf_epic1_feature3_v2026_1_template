#include "catch.hpp"
#include "nn_dense.h"

TEST_CASE("Question #7.1 Dense build initializes parameter shapes") {
  utec::tf::layers::Dense dense(3, utec::tf::Activation::Relu);
  dense.build(utec::tf::Shape{5});

  const auto params = dense.parameters();
  REQUIRE((dense.output_shape() == utec::tf::Shape{3}));
  REQUIRE(params.contains("weights"));
  REQUIRE(params.contains("bias"));
  REQUIRE((params.at("weights").shape() == utec::tf::Shape{5, 3}));
  REQUIRE((params.at("bias").shape() == utec::tf::Shape{3}));
}
