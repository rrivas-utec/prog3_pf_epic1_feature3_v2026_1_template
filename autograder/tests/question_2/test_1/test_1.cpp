#include "catch.hpp"
#include "tensor_backend.h"

TEST_CASE("Question #2.1 Tensor backend creates zero and filled tensors") {
  auto zeros = utec::tf::Tensor<float>::zeros(utec::tf::Shape{2, 2});
  auto filled = utec::tf::Tensor<int>(utec::tf::Shape{2, 3}, 5);

  REQUIRE((zeros.shape() == utec::tf::Shape{2, 2}));
  for (std::size_t i = 0; i < zeros.size(); ++i) {
    REQUIRE(zeros[i] == Approx(0.0));
  }

  REQUIRE((filled.shape() == utec::tf::Shape{2, 3}));
  REQUIRE(filled.size() == 6);
  REQUIRE(filled[4] == 5);
}
