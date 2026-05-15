#!/usr/bin/env bash

project_name='prog3_pf_epic1_feature3_v2026_1'
source_code='
  include/utec/algebra/shape.h
  include/utec/algebra/tensor_backend.h
  include/utec/algebra/tensor_ops.h
  include/utec/nn/neural_network.h
  include/utec/nn/nn_activation.h
  include/utec/nn/nn_convolution.h
  include/utec/nn/nn_dense.h
  include/utec/nn/nn_flatten.h
  include/utec/nn/nn_interfaces.h
  include/utec/nn/nn_loss.h
  include/utec/nn/nn_ops.h
  include/utec/nn/nn_optimizer.h
  include/utec/nn/nn_pooling.h
  '
cd .. || exit 1
rm -f ${project_name}.zip
zip -r -S ${project_name} ${source_code}
