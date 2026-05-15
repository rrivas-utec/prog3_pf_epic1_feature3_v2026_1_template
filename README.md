# Task #PF-EPIC1-Feature3: Proyecto Final - Epic 1 - Feature 3 - Capas, parametros y forward propagation
**course:** Programacion III
**unit:** final project
**cmake project:** prog3_pf_epic1_feature3_v2026_1

## Indicaciones Especificas
El tiempo limite para la evaluacion es 1 semanas.

Cada pregunta debera ser respondida manteniendo la estructura del proyecto:

 - `include/utec/algebra/shape.h`
 - `include/utec/algebra/tensor_backend.h`
 - `include/utec/algebra/tensor_ops.h`
 - `include/utec/nn/neural_network.h`
 - `include/utec/nn/nn_activation.h`
 - `include/utec/nn/nn_convolution.h`
 - `include/utec/nn/nn_dense.h`
 - `include/utec/nn/nn_flatten.h`
 - `include/utec/nn/nn_interfaces.h`
 - `include/utec/nn/nn_loss.h`
 - `include/utec/nn/nn_ops.h`
 - `include/utec/nn/nn_optimizer.h`
 - `include/utec/nn/nn_pooling.h`

Para la entrega, genera el archivo `.zip` con el script disponible en `src/`:

```bash
bash src/generate_zip.sh
```

Este comando crea el archivo de entrega con los headers solicitados para subirlo a www.gradescope.com.

## Question #1 - Shape y Tensor - base estable para inferencia por lotes (1 points)

Refuerza `Shape` y `Tensor<T>` como primitivas base para el resto de la red neuronal. Los tests verifican construccion valida de shapes, calculo de tamano total, indexacion, creacion de tensores, acceso por indice y `reshape` con validaciones.

**Use Case:**
```cpp
utec::tf::Shape shape{2, 3, 4};
std::cout << shape.rank() << '\n';       // 3
std::cout << shape.total_size() << '\n'; // 24

auto tensor = utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 3});
tensor.at({1, 2}) = 7.0f;
tensor.reshape(utec::tf::Shape{3, 2});
std::cout << tensor[5] << '\n';          // 7
```

## Question #2 - Tensor backend y nn_ops - primitivas reutilizables para capas (1.5 points)

Completa el backend tensorial necesario para operaciones reutilizables de capas. Los tests validan tensores de ceros, tensores con valor constante, rechazo de datos con tamano incompatible y validaciones basicas de operaciones en `nn_ops`.

**Use Case:**
```cpp
auto zeros = utec::tf::Tensor<float>::zeros(utec::tf::Shape{2, 2});
auto filled = utec::tf::Tensor<int>(utec::tf::Shape{2, 3}, 5);

std::cout << zeros[0] << '\n';           // 0
std::cout << filled[4] << '\n';          // 5
```

## Question #3 - NN Ops - matmul, conv2d y flatten_batch como dependencia del modelo (1.5 points)

Implementa las operaciones numericas usadas por las capas: `ops::matmul`, `ops::conv2d` y `ops::flatten_batch`. Los tests validan resultados numericos, shapes de salida y preservacion del orden de datos al aplanar batches.

**Use Case:**
```cpp
utec::tf::Tensor<float> lhs(
    utec::tf::Shape{2, 3},
    std::vector<float>{1, 2, 3, 4, 5, 6});
utec::tf::Tensor<float> rhs(
    utec::tf::Shape{3, 2},
    std::vector<float>{1, 0, 0, 1, 1, 1});

auto product = utec::tf::ops::matmul(lhs, rhs);
std::cout << product[0] << ' ' << product[3] << '\n'; // 4 11
```

## Question #4 - NN Interfaces - Input y contrato comun de capas (1.5 points)

Define el contrato comun para capas y la capa `layers::Input`. Los tests verifican que `Input` exponga el shape de una muestra, no el batch completo, que no tenga parametros entrenables y que pueda tratarse mediante la interfaz base `Layer`.

**Use Case:**
```cpp
utec::tf::layers::Input input(utec::tf::Shape{8, 8, 1});
std::unique_ptr<utec::tf::Layer> layer = input.clone();

auto batch = utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 8, 8, 1});
auto output = layer->forward(batch);
std::cout << layer->output_shape()[0] << '\n'; // 8
```

## Question #5 - Activaciones y perdida - Linear, Relu, Softmax y CategoricalCrossentropy (2 points)

Implementa activaciones minimas y una perdida de clasificacion. Los tests verifican `Activation::Linear`, `Activation::Relu`, `Activation::Softmax` por fila y `losses::CategoricalCrossentropy` con tensores one-hot y probabilidades predichas.

**Use Case:**
```cpp
utec::tf::Tensor<float> logits(
    utec::tf::Shape{1, 3},
    std::vector<float>{1.0f, 1.0f, 1.0f});

auto probs = utec::tf::apply_activation(logits, utec::tf::Activation::Softmax);
std::cout << probs[0] << '\n'; // aproximadamente 1/3

utec::tf::losses::CategoricalCrossentropy loss;
```

## Question #6 - Optimizador minimo y compile (1 points)

Agrega un optimizador minimo `optimizers::SGD` y soporte de `Sequential::compile`. En este feature el optimizador solo almacena configuracion; no actualiza parametros ni ejecuta entrenamiento.

**Use Case:**
```cpp
utec::tf::Sequential model;
model.add(utec::tf::layers::Input(utec::tf::Shape{4}));
model.add(utec::tf::layers::Dense(2));

model.compile(
    utec::tf::optimizers::SGD(0.01f),
    utec::tf::losses::CategoricalCrossentropy{});

std::cout << std::boolalpha << model.compiled() << '\n'; // true
```

## Question #7 - Dense - parametros, build y forward (2 points)

Implementa `layers::Dense` con `build`, inicializacion de `weights` y `bias`, `output_shape`, `parameters` y `forward`. Los tests validan formas de parametros, salida y rechazo de unidades invalidas.

**Use Case:**
```cpp
utec::tf::layers::Dense dense(2, utec::tf::Activation::Linear);
dense.build(utec::tf::Shape{4});

utec::tf::Tensor<float> input(
    utec::tf::Shape{1, 4},
    std::vector<float>{1, 2, 3, 4});

auto output = dense.forward(input);
std::cout << output.shape()[1] << '\n'; // 2
```

## Question #8 - Conv2D - parametros, bias y activacion (2 points)

Implementa `layers::Conv2D` usando convencion `NHWC` para entrada y `HWIO` para pesos. Los tests verifican `weights`, `bias`, calculo de shape, suma de bias por filtro, activacion y validacion de kernel/filtros invalidos.

**Use Case:**
```cpp
utec::tf::layers::Conv2D conv(4, {3, 3}, utec::tf::Activation::Relu);
conv.build(utec::tf::Shape{8, 8, 1});

auto params = conv.parameters();
std::cout << params.at("weights").shape()[3] << '\n'; // 4
std::cout << conv.output_shape()[0] << '\n';           // 6
```

## Question #9 - MaxPooling2D - ventana valida y forward (1.5 points)

Implementa `layers::MaxPooling2D` con stride igual al tamano de ventana. Los tests validan calculo de output shape, seleccion de maximos por ventana y ausencia de parametros entrenables.

**Use Case:**
```cpp
utec::tf::layers::MaxPooling2D pool({2, 2});
pool.build(utec::tf::Shape{4, 4, 1});

auto image = utec::tf::Tensor<float>::ones(utec::tf::Shape{1, 4, 4, 1});
auto output = pool.forward(image);
std::cout << output.shape()[1] << ' ' << output.shape()[2] << '\n'; // 2 2
```

## Question #10 - Flatten - conexion entre bloques convolucionales y Dense (1 points)

Implementa `layers::Flatten` para convertir una salida espacial por muestra en un vector de features por batch. Los tests verifican shape de salida, preservacion del orden de datos y ausencia de parametros.

**Use Case:**
```cpp
utec::tf::layers::Flatten flatten;
flatten.build(utec::tf::Shape{3, 3, 4});

auto input = utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 3, 3, 4});
auto output = flatten.forward(input);
std::cout << output.shape()[0] << ' ' << output.shape()[1] << '\n'; // 2 36
```

## Question #11 - Sequential - add, compile, predict y parameters (3 points)

Integra las capas en `Sequential`. Los tests verifican encadenamiento, propagacion de shapes, `predict` sobre batches validos, `compile` y exposicion deterministica de parametros entrenables con nombres como `conv2d_0/weights` y `dense_0/bias`.

**Use Case:**
```cpp
utec::tf::Sequential model;
model.add(utec::tf::layers::Input(utec::tf::Shape{8, 8, 1}));
model.add(utec::tf::layers::Conv2D(4, {3, 3}, utec::tf::Activation::Relu));
model.add(utec::tf::layers::MaxPooling2D({2, 2}));
model.add(utec::tf::layers::Flatten());
model.add(utec::tf::layers::Dense(3, utec::tf::Activation::Softmax));

auto pred = model.predict(utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 8, 8, 1}));
auto params = model.parameters();
std::cout << pred.shape()[0] << ' ' << pred.shape()[1] << '\n'; // 2 3
std::cout << params.contains("dense_0/weights") << '\n';        // 1
```

## Question #12 - Validaciones de shapes, kernels, ventanas y batch de entrada (2 points)

Completa las validaciones defensivas de capas y modelo. Los tests esperan `std::invalid_argument` para unidades invalidas, kernels invalidos, ventanas invalidas, kernels mas grandes que la entrada y batches incompatibles en `predict`.

**Use Case:**
```cpp
try {
  utec::tf::layers::Dense dense(0);
} catch (const std::invalid_argument&) {
  std::cout << "dense invalido\n";
}

utec::tf::Sequential model;
model.add(utec::tf::layers::Input(utec::tf::Shape{8, 8, 1}));
model.add(utec::tf::layers::Flatten());
model.add(utec::tf::layers::Dense(3));

// Debe lanzar porque la muestra esperada es 8x8x1, no 7x7x1.
model.predict(utec::tf::Tensor<float>::ones(utec::tf::Shape{2, 7, 7, 1}));
```
