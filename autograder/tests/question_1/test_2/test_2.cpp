#include "catch.hpp"
#include "shape.h"
#include "tensor_backend.h"

TEST_CASE("Question #1.2 Tensor validates shape, indexing and reshape") {
  auto tensor = utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 3});

  REQUIRE((tensor.shape() == utec::tf::Shape{2, 3}));
  REQUIRE(tensor.size() == 6);
  REQUIRE(tensor[0] == Approx(1.0));
  tensor.at({1, 2}) = 7.0f;
  REQUIRE(tensor[5] == Approx(7.0));

  tensor.reshape(utec::tf::Shape{3, 2});
  REQUIRE((tensor.shape() == utec::tf::Shape{3, 2}));
  REQUIRE_THROWS_AS(tensor.reshape(utec::tf::Shape{4, 2}), std::invalid_argument);
  REQUIRE_THROWS_AS((utec::tf::Shape{2, 0}), std::invalid_argument);
}
