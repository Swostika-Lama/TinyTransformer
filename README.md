# TinyTransformer — Training, Customizing, and Scaling a Tiny Transformer

## Project Overview

This project explores training, customizing, and scaling a small Transformer language model. It uses the Tiny-2.1 implementation as a starting point and extends it with a custom CNN Fundamentals question-and-answer dataset, local PyTorch training, Google Colab GPU training with TensorFlow/Keras, and controlled experiments.

The project was completed in four parts:

1. Train and evaluate the original Tiny Transformer locally.
2. Create a custom CNN Fundamentals dataset and train a model using PyTorch.
3. Reimplement the Transformer using TensorFlow/Keras and train it on a Google Colab GPU.
4. Compare different model configurations through controlled experiments.

## Original Project

The original Tiny-2.1 implementation was provided as the starting point.

Original repository: https://github.com/WollyMonjac/Tiny-2.1

The original source files, documentation, and licence information are preserved in the `Tiny-2.1/` directory.

## Project Structure

```text
TinyTransformer/
├── Tiny-2.1/
│   └── training/                  # Original implementation and local training scripts
├── homework/
│   ├── checkpoints/               # Trained model checkpoints
│   ├── code/
│   │   ├── my_data.py              # Custom CNN Q&A dataset
│   │   ├── train_hw.py              # PyTorch custom training
│   │   └── eval_hw.py               # Local evaluation
│   ├── notebook/
│   │   └── TinyTransformer_Part3_Keras_GPU.ipynb
│   ├── observations/
│   │   ├── part2_observations.md
│   │   └── part3_part4_observations.md
│   ├── results/
│   │   ├── baseline_test_results.txt
│   │   ├── cnn_test_results.txt
│   │   ├── cnn_colab_gpu_training.csv
│   │   ├── cnn_colab_gpu_test_results.csv
│   │   └── part4_experiments.csv
│   └── requirements.txt
├── .gitignore
└── README.md
```

## Part 1 — Local Baseline Training

The original Tiny Transformer was trained locally using the built-in dataset.

- Training time: approximately 3 minutes.
- Model configuration: D=96, L=4, H=4, HID=256.
- Parameters: 366,528.
- The model was evaluated on the built-in test set and exported to the Tiny binary format.

The baseline model had limited accuracy, showing the limitations of a small model trained for a short period.

## Part 2 — Custom CNN Fundamentals Dataset

A custom question-and-answer dataset was created to teach basic CNN concepts.

- 98 training examples.
- 10 separate held-out test examples.
- Topics include convolution, filters, feature maps, padding, stride, pooling, ReLU, and CNN applications.
- The custom model was trained locally using PyTorch for 5 minutes.
- Model configuration: D=64, L=3, H=4, HID=128.
- Parameters: 113,152.
- Training steps: 7,921.

The model achieved very low training loss but performed poorly on unseen questions. This indicates that fitting the training examples did not result in reliable generalization.

## Part 3 — TensorFlow/Keras and Google Colab GPU

The Transformer architecture was reimplemented using TensorFlow/Keras and trained using a Google Colab GPU.

The implementation includes:

- RMSNorm.
- Multi-head causal self-attention.
- Residual connections.
- ReLU feed-forward layers.
- Token and positional embeddings.
- Weight tying between token embeddings and the output projection.
- Masked next-token training.
- AdamW optimization and gradient clipping.

The custom CNN dataset was used for GPU training.

Training results:

- Training duration: 300 seconds.
- Training steps: 20,074.
- Average throughput: approximately 66.91 steps per second.
- Model weights saved in HDF5 format.

The held-out test results showed poor performance, similar to the local PyTorch model. This demonstrates that faster GPU training does not automatically improve generalization.

The complete Keras implementation and experiments are documented in the Colab notebook.

## Part 4 — Controlled Experiments

Four model configurations were compared using 1,000 training steps per experiment.

| Experiment | Parameters | Steps/second | Final training loss |
|---|---:|---:|---:|
| Baseline | 113,152 | 54.72 | 0.0013 |
| Reduced depth | 80,256 | 61.91 | 0.0021 |
| Reduced width | 66,432 | 51.96 | 0.0078 |
| Smaller batch | 113,152 | 58.48 | 0.0022 |

The reduced-depth model was faster in this experiment and used fewer parameters. The reduced-width model had the fewest parameters but the slowest measured throughput among the four configurations.

These results are specific to the tested environment and training setup.

## Checkpoints

The `homework/checkpoints/` directory contains:

- `local_3m.pt` and `local_3m.bin`: Part 1 baseline model.
- `my_pc_model.pt` and `my_pc_tiny.bin`: Part 2 custom PyTorch model.
- `cnn_colab_gpu.weights.h5`: Part 3 Keras model weights.

The Keras weights must be loaded into the matching model architecture defined in the notebook.

## Key Findings and Limitations

- A small Transformer can learn patterns from a limited custom dataset.
- Very low training loss does not guarantee correct answers to unseen questions.
- Both local PyTorch and Colab Keras models struggled with the held-out CNN questions.
- GPU training allowed many more steps within the same training-time budget in the measured run.
- Model size, depth, width, batch size, and hardware affect training speed and model behavior.

The models are experimental educational models, not reliable general-purpose question-answering systems.

## Reproducing the Work

Install the dependencies listed in `homework/requirements.txt` in a suitable Python environment.

For local custom training, use the scripts in `Tiny-2.1/training/` with the custom dataset in `homework/code/` or the corresponding working copies in the training directory.

For the Keras GPU implementation, open:

`homework/notebook/TinyTransformer_Part3_Keras_GPU.ipynb`

Run it in Google Colab with a GPU runtime and follow the notebook cells to recreate the model, train it, and evaluate it.

## Acknowledgements

The original Tiny-2.1 project is credited to its original author. Its source code and licence information are preserved in this repository.