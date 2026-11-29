# AI Reflection — TinyTransformer Project

## 1. How I Used AI

During this project, I used AI tools as learning and development assistants. They helped me understand the Tiny Transformer architecture, interpret the existing code, troubleshoot programming errors, and plan the implementation of the different assignment parts.

I used AI assistance to understand concepts such as tokenization, embeddings, attention mechanisms, RMSNorm, causal masking, and next-token prediction. I also used it to understand how to adapt the original PyTorch implementation to TensorFlow/Keras.

AI suggestions helped me develop and debug training scripts, evaluation code, dataset preparation, and model implementation. I treated the suggestions as guidance rather than assuming that generated code was always correct.

## 2. What I Learned

One of the most important things I learned was how a Transformer processes text at the character level.

I learned how token embeddings and positional embeddings represent input sequences, how causal self-attention allows a model to use previous tokens, and how the feed-forward layers transform representations.

I also gained practical experience with:

- Training a small Transformer using PyTorch.
- Creating a custom question-and-answer dataset.
- Implementing a Transformer architecture using TensorFlow/Keras.
- Running experiments using a Google Colab GPU.
- Saving model checkpoints and training results.
- Comparing model configurations using controlled experiments.

## 3. Challenges and Problem Solving

A major challenge was getting the model to produce meaningful answers.

During local training, the custom CNN model achieved very low training loss. However, when I tested it using questions that were not included in the training dataset, most generated answers were incorrect or contained meaningless characters.

The same problem appeared in the Keras GPU implementation.

This taught me that a low training loss does not necessarily mean that a model has learned to generalize. A model can memorize examples without understanding how to respond correctly to different questions.

Another challenge was implementing the original architecture in TensorFlow/Keras while preserving important details such as causal attention, RMSNorm, weight tying, and masked loss calculation.

I used AI explanations to understand the implementation, then tested the code by checking output shapes, parameter counts, training steps, and generated answers.

## 4. How I Evaluated AI Assistance

AI-generated suggestions were useful for understanding unfamiliar code and finding possible solutions. However, I learned that AI-generated code must be tested.

For example, I checked whether the Keras model produced the expected output shape and whether its parameter count matched the PyTorch model.

I also evaluated the actual generated answers rather than assuming that successful training meant the model worked correctly.

When the model produced poor results on unseen questions, I kept those results instead of presenting them as successful predictions.

## 5. Responsible Use of AI

I learned that AI should support my understanding rather than replace it.

I reviewed the generated code, ran experiments, checked errors, and compared the outputs with the assignment requirements.

I also recognized that AI explanations and generated answers can be incorrect. Therefore, I should verify important technical information and clearly report limitations.

## 6. What I Would Improve

If I continued this project, I would:

- Increase the size and diversity of the training dataset.
- Include more paraphrased questions.
- Improve the evaluation dataset.
- Experiment with different model sizes and training strategies.
- Investigate why the model memorizes training examples but struggles with unseen questions.
- Explore more systematic evaluation methods.

## 7. Final Reflection

This project improved my understanding of Transformer models and the practical challenges of training small language models.

The most valuable lesson was that successful code execution, fast GPU training, and very low training loss do not guarantee useful model performance.

Using AI as a development assistant helped me learn unfamiliar concepts and solve implementation problems, but testing, debugging, critical thinking, and evaluating the results were still my responsibility.