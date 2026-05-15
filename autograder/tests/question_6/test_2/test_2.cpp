#include "catch.hpp"
#include "neural_network.h"

TEST_CASE("Question #6.2 Sequential compile marks model as compiled") {
  utec::tf::Sequential model;
  model.add(utec::tf::layers::Input(utec::tf::Shape{4}));
  model.add(utec::tf::layers::Dense(2));

  model.compile(utec::tf::optimizers::SGD(0.01f), utec::tf::losses::CategoricalCrossentropy{});

  REQUIRE(model.compiled());
}
