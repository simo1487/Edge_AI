# Edge_AI

> **End-to-end Edge AI portfolio: machine-learning and deep-learning models compressed, converted, and deployed on resource-constrained hardware.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow Lite Micro](https://img.shields.io/badge/TFLite%20Micro-Edge%20AI-orange)
![ESP32](https://img.shields.io/badge/ESP32-Espressif-red)
![hls4ml](https://img.shields.io/badge/hls4ml-FPGA-blueviolet)

## Overview

Edge_AI demonstrates the complete embedded AI lifecycle: data preparation, model design, evaluation, quantization, embedded code generation, and on-device inference. The project covers both **machine learning** and **deep learning**, with a strong focus on making models small and efficient enough for real hardware constraints.

The implementation is currently available on the [`dev_Mo`](https://github.com/simo1487/Edge_AI/tree/dev_Mo) branch. It includes embedded inference examples, quantized model artifacts, conversion pipelines, and FPGA-oriented generation with hls4ml.

## Key highlights

- **End-to-end embedded deployment** on ESP32 with PlatformIO/Arduino:
  - Random Forest inference generated as C code with emlearn;
  - int8 MNIST inference with TensorFlow Lite Micro, including quantization, dequantization, and argmax handling.
- **Full-integer post-training quantization** using representative datasets, int8 inputs/outputs, and per-channel quantization.
- **Significant model-footprint reductions**, for example:
  - MNIST MLP TFLite: ~1.59 MB → ~415 kB (**~74% smaller**);
  - MNIST CNN TinyMaix TMDL: ~12.9 kB → ~3.9 kB (**~70% smaller**);
  - MobileNet 96 / width multiplier 0.25: ~2.16 MB → ~589 kB (**~73% smaller**).
- **Multi-format embedded export**: C headers, TensorFlow Lite, TinyMaix TMDL, ONNX, PyTorch, ExecuTorch, and hls4ml-generated HLS C++.
- **FPGA acceleration workflow** using hls4ml with fixed-point arithmetic (`fixed<8,2>`), `io_parallel`, latency-oriented strategy, and a 5 ns clock target.
- **Broad application coverage**: healthcare, human activity recognition, embedded vision, mobility analysis, and battery remaining-useful-life estimation.

## Edge AI pipeline

```mermaid
flowchart LR
    A[Data preparation<br/>feature engineering] --> B[Model development<br/>scikit-learn / TensorFlow]
    B --> C[Compression<br/>quantization / fixed-point]
    C --> D[Export<br/>TFLite / TMDL / C / ONNX / HLS]
    D --> E[Embedded targets<br/>ESP32 / FPGA]
```

## Application domains

| Domain | Work represented in `dev_Mo` |
|---|---|
| **Healthcare and medical AI** | Breast-cancer classification with Random Forest and MLP approaches; heart-disease prediction with Random Forest, KNN, and TensorFlow MLP; exported scalers and embedded headers; ECG data included for time-series exploration. |
| **Human activity recognition** | Accelerometer-based activity recognition artifacts using Conv1D, LSTM, and RNN architectures; int8 TFLite exports for embedded time-series inference. |
| **Embedded computer vision** | MNIST MLP/CNN models in fp32 and int8; quantized CIFAR-10 artifacts; cats-vs-dogs MobileNetV1-style model; ImageNet-oriented MobileNetV3, ResNet50V2, and VGG16 transfer-learning experiments. |
| **Mobility and vehicle sensing** | Driving-behavior motion data and Passive Vehicular Sensors (PVS) preprocessing for accelerometer-based analysis. |
| **Energy and predictive maintenance** | Battery Remaining Useful Life dataset with voltage/current-derived cycle features. |
| **Tabular regression** | Housing-price regression using polynomial features and Ridge regression as a compact classical ML baseline. |

## Technical stack

| Area | Technologies |
|---|---|
| Data processing | pandas, NumPy, scikit-learn preprocessing, matplotlib |
| Classical ML | Random Forest, KNN, Ridge regression, feature-importance analysis |
| Deep learning | TensorFlow/Keras, MLP, CNN, Conv1D, RNN, LSTM, transfer learning |
| Model compression | post-training int8 quantization, representative datasets, fixed-point precision |
| Embedded runtimes | TensorFlow Lite Micro, TinyMaix, emlearn-generated C |
| Embedded hardware | ESP32, Arduino framework, PlatformIO |
| FPGA/HLS | hls4ml, Vivado backend, fixed-point HLS C++ |
| Export formats | `.h`, `.tflite`, `.tmdl`, `.h5`, `.keras`, `.pth`, `.onnx`, `.pte` |

## Repository structure

```text
Mo-dev/Python/             Model development, evaluation, conversion, and export scripts
Mo-dev/Python/data/        Datasets, generated models, scalers, and embedded artifacts
Mo-dev/TinyMaix/tools/     TFLite/TinyMaix conversion utilities
ESP32/heart_rf/            ESP32 Random Forest inference example using emlearn
ESP32/C/mnist_mlp_8/       ESP32 int8 MNIST inference example using TensorFlow Lite Micro
```

## Embedded examples

### Random Forest on ESP32

`ESP32/heart_rf/` integrates a heart-disease Random Forest exported by emlearn. The embedded code reproduces the preprocessing step on-device by scaling input features before calling the generated `rf_predict` function.

```bash
cd ESP32/heart_rf
pio run --target upload
pio device monitor
```

### int8 neural network on ESP32

`ESP32/C/mnist_mlp_8/` integrates an int8-quantized MNIST MLP with TensorFlow Lite Micro. The example handles quantized input conversion, inference, output dequantization, class scores, and prediction selection.

```bash
cd ESP32/C/mnist_mlp_8
pio run --target upload
pio device monitor
```

## Python workflow

Typical development workflow:

1. Prepare and inspect the dataset.
2. Train a classical ML or deep-learning model.
3. Evaluate accuracy, feature importance, memory footprint, and model complexity.
4. Export preprocessing parameters such as scaler means and scale factors.
5. Convert the model to an embedded representation:
   - emlearn C headers or CSV for tree models;
   - TensorFlow Lite fp32/int8 for neural networks;
   - TinyMaix TMDL for highly constrained targets;
   - ONNX, PyTorch, or ExecuTorch artifacts for additional deployment paths;
   - hls4ml HLS C++ for FPGA acceleration.
6. Integrate the generated artifact into an ESP32 or FPGA project.

Example setup:

```bash
git checkout dev_Mo
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install pandas scikit-learn matplotlib emlearn tensorflow tensorflow-datasets pillow
```

Run examples from `Mo-dev/Python/`:

```bash
cd Mo-dev/Python
python sklearn_rf_heart.py
python tf_mlp_cancer.py
python tf_mlp_mnist.py
```

Most scripts use paths relative to `Mo-dev/Python/`.

## FPGA/HLS workflow

`Mo-dev/Python/hls_cancer.py` converts the breast-cancer MLP into HLS C++ with hls4ml. The generated configuration emphasizes hardware efficiency through:

- fixed-point precision: `fixed<8,2>`;
- parallel I/O: `io_parallel`;
- latency-oriented implementation strategy;
- 5 ns clock period;
- generated Vivado project and synthesis scripts.

Generated files are stored under `Mo-dev/Python/data/breast-cancer/hls/`.

## What this project demonstrates

This repository showcases practical competencies across the full embedded AI chain:

- selecting classical ML or deep-learning approaches according to data type and hardware constraints;
- designing compact MLP, CNN, and time-series architectures;
- applying post-training quantization with representative datasets;
- converting models across multiple embedded formats and runtimes;
- reproducing preprocessing and inference logic in embedded C/C++;
- deploying inference on microcontrollers;
- exploring FPGA acceleration with fixed-point arithmetic;
- connecting AI techniques to concrete domains such as medical diagnosis support, wearable sensing, embedded vision, mobility, and battery health.
