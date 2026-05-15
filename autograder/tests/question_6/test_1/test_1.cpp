#include "catch.hpp"
#include "nn_optimizer.h"

TEST_CASE("Question #6.1 SGD stores learning rate") {
  utec::tf::optimizers::SGD optimizer(0.05f);

  REQUIRE(optimizer.learning_rate == Approx(0.05));
}
