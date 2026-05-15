#include "catch.hpp"
#include "nn_ops.h"

TEST_CASE("Question #3.2 conv2d and flatten_batch preserve expected order") {
  utec::tf::Tensor<float> image(
      utec::tf::Shape{1, 3, 3, 1},
      std::vector<float>{1.0f, 2.0f, 3.0f,
                         4.0f, 5.0f, 6.0f,
                         7.0f, 8.0f, 9.0f});
  utec::tf::Tensor<float> kernel(
      utec::tf::Shape{2, 2, 1, 1},
      std::vector<float>{1.0f, 1.0f,
                         1.0f, 1.0f});

  const auto convolved = utec::tf::ops::conv2d(image, kernel);
  REQUIRE((convolved.shape() == utec::tf::Shape{1, 2, 2, 1}));
  REQUIRE(convolved[0] == Approx(12.0));
  REQUIRE(convolved[3] == Approx(28.0));

  const auto flat = utec::tf::ops::flatten_batch(convolved);
  REQUIRE((flat.shape() == utec::tf::Shape{1, 4}));
  REQUIRE(flat[0] == Approx(12.0));
  REQUIRE(flat[3] == Approx(28.0));
}
