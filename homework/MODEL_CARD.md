# Model Card — TinyTransformer CNN Fundamentals

## 1. Model Overview

**Model name:** TinyTransformer CNN Fundamentals  
**Model type:** Character-level Transformer language model  
**Task:** Generate short answers to questions about CNN fundamentals  
**Frameworks:** PyTorch and TensorFlow/Keras  
**Training hardware:** Local computer CPU and Google Colab GPU

This model was developed as part of the coursework on training, customizing, and scaling a Tiny Transformer. It uses the Tiny-2.1 architecture as its starting point and was trained on a custom CNN Fundamentals question-and-answer dataset.

## 2. Intended Use

The model is intended for:

- Educational experimentation with small Transformer models.
- Demonstrating character-level language modelling.
- Exploring the effects of model configuration and training hardware.
- Studying the difference between training performance and generalization.

It is not intended to provide reliable educational answers without human verification.

## 3. Dataset

The custom dataset covers CNN Fundamentals for beginners.

**Training dataset:**
- 98 question-and-answer examples.
- Topics include CNN basics, convolution, filters, kernels, feature maps, padding, stride, pooling, ReLU, dense layers, training, and applications.

**Test dataset:**
- 10 separate held-out questions.
- These examples were not included in the training dataset.

The dataset uses printable ASCII characters and newline tokens, with a vocabulary size of 97 and a context length of 128 characters.

## 4. Model Architecture

The model is a small decoder-only Transformer.

The custom PyTorch and Keras configurations use:

| Parameter | Value |
|---|---:|
| Embedding dimension (D) | 64 |
| Transformer layers (L) | 3 |
| Attention heads (H) | 4 |
| Feed-forward dimension (HID) | 128 |
| Vocabulary size | 97 |
| Context length | 128 |
| Total parameters | 113,152 |

Main components:

- Token embeddings.
- Positional embeddings.
- RMSNorm.
- Multi-head causal self-attention.
- Residual connections.
- ReLU feed-forward network.
- Final RMSNorm.
- Weight-tied output projection.

## 5. Training

### Local PyTorch model

- Training duration: 5 minutes.
- Training steps: 7,921.
- Optimizer and training pipeline: based on the provided Tiny-2.1 implementation.
- Checkpoint: `my_pc_model.pt`.

### TensorFlow/Keras GPU model

- Training duration: 300 seconds.
- Training steps: 20,074.
- Hardware: Google Colab GPU.
- Optimizer: AdamW.
- Gradient clipping: global norm 1.0.
- Checkpoint: `cnn_colab_gpu.weights.h5`.

The GPU training run reached a very low training loss. This should not be interpreted as evidence of strong performance on unseen questions.

## 6. Evaluation

The models were evaluated using 10 held-out CNN Fundamentals questions.

The generated answers were mostly incorrect or contained garbled text. Both the local PyTorch and Keras GPU models showed poor performance on these unseen examples.

The models could reproduce some familiar training examples but struggled with paraphrased questions and questions requiring generalization.

No formal accuracy score is claimed for this evaluation because a separate, validated scoring procedure was not established.

## 7. Limitations

- Small training dataset.
- Limited model capacity.
- Character-level tokenization.
- Short context length.
- Limited training time.
- Poor generalization to unseen questions.
- Generated answers can be incomplete, incorrect, or nonsensical.

The model should not be used as a trusted source of CNN educational information.

## 8. Ethical Considerations

The model is intended for learning and experimentation. Its outputs should be checked against reliable educational resources.

Users should not rely on its generated answers for important technical or academic decisions.

## 9. Reproducibility and Files

Relevant project files:

- `homework/code/my_data.py` — custom dataset.
- `homework/code/train_hw.py` — local training script.
- `homework/code/eval_hw.py` — local evaluation script.
- `homework/notebook/TinyTransformer_Part3_Keras_GPU.ipynb` — Keras implementation and GPU experiments.
- `homework/checkpoints/` — trained model checkpoints.
- `homework/results/` — training logs, evaluation outputs, and experiment results.

The Keras checkpoint requires the matching model architecture to be instantiated before loading the saved weights.

## 10. Overall Conclusion

This project demonstrates how a small Transformer can be customized and trained using a domain-specific dataset, and how the same general architecture can be implemented with PyTorch and TensorFlow/Keras.

The experiments showed that increased training speed and lower training loss do not necessarily lead to better generalization. The poor held-out results highlight the importance of dataset diversity, evaluation, and model capacity.