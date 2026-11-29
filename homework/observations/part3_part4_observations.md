
# Part 3 and Part 4: Keras GPU Training and Experiments

## Part 3: Keras implementation

The Tiny Transformer was implemented in TensorFlow/Keras using the
same main architecture as the PyTorch version.

Implementation features:
- RMSNorm
- Multi-head causal self-attention
- ReLU feed-forward network
- Residual connections
- Token and positional embeddings
- Tied input and output embeddings
- Masked next-token cross-entropy loss
- AdamW optimizer
- Gradient clipping with global_clipnorm=1.0
- Dynamic tf.function input signature

The model configuration was D=64, L=3, H=4, HID=128.
It contained 113,152 parameters.

The Colab environment detected an NVIDIA T4 GPU.

### GPU training results

Training duration: approximately 300 seconds (5 minutes)
Training steps: 20,074
Average throughput: 66.91 steps per second
Final training loss: approximately 0.00006

The model's training loss decreased significantly, showing that it
learned the training examples.

However, evaluation on 10 held-out questions produced mostly
incorrect or garbled answers. This indicates poor generalization.
A very low training loss does not guarantee that a language model
can answer unseen questions correctly.

The local PyTorch run completed 7,921 steps in approximately
300 seconds. The Colab run completed more steps, but this is an
approximate comparison because the frameworks and execution
environments differ.

Note: The learning-rate schedule was configured for 8,000 steps.
The timed training loop continued to 20,074 steps, so the learning
rate remained at its minimum floor after step 8,000.

## Part 4: Controlled experiments

All experiments used 1,000 optimizer steps and the same training
dataset. One configuration variable was changed at a time.

| Experiment | Parameters | Seconds | Steps/sec | Final training loss |
|---|---:|---:|---:|---:|
| Baseline: D=64, L=3, batch=32 | 113,152 | 18.28 | 54.72 | 0.0013 |
| Reduced depth: L=2 | 80,256 | 16.15 | 61.91 | 0.0021 |
| Reduced width: D=48, HID=96 | 66,432 | 19.24 | 51.96 | 0.0078 |
| Smaller batch: batch=16 | 113,152 | 17.10 | 58.48 | 0.0022 |

### Observations

1. Reducing depth from three blocks to two reduced the parameter
   count and improved throughput. Training loss increased slightly.

2. Reducing width created the smallest model, but it had the
   highest final training loss and lowest throughput in this run.

3. Reducing batch size from 32 to 16 improved measured throughput
   slightly, but final training loss was higher.

4. The baseline achieved the lowest training loss among the
   tested configurations.

### Limitations

The experiments used a fixed number of optimizer steps, not an
identical number of training tokens or an identical time budget.
Results can also vary due to random initialization, batch sampling,
and GPU execution.

Training loss alone cannot establish generalization. The held-out
evaluation results show that the model still struggled to produce
correct answers to differently phrased questions.

### Conclusion

The experiments demonstrate the trade-off between model size,
training speed, and training loss. A smaller model can train with
fewer parameters, but reducing model capacity may affect learning.
The baseline performed best on training loss in these experiments.

The evaluation also demonstrates that memorizing a small custom
dataset is not the same as learning to answer new questions.
