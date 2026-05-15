#include <memory>

#include "catch.hpp"
#include "nn_interfaces.h"

TEST_CASE("Question #4.2 Layer contract supports clone and forward") {
  utec::tf::layers::Input input(utec::tf::Shape{4});
  std::unique_ptr<utec::tf::Layer> layer = input.clone();
  auto batch = utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 4});

  const auto output = layer->forward(batch);

  REQUIRE((layer->output_shape() == utec::tf::Shape{4}));
  REQUIRE((output.shape() == utec::tf::Shape{2, 4}));
  REQUIRE(output[0] == Approx(1.0));
  REQUIRE_THROWS_AS(utec::tf::layers::Input(utec::tf::Shape{}), std::invalid_argument);
}
