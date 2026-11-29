import sys
import train2
import my_data

# Use our custom CNN dataset instead of the built-in dataset
train2.gen2.sample = lambda rng, *args, **kwargs: my_data.sample(rng)

# Training duration in minutes
minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0

# Checkpoint output path
out_pt = sys.argv[2] if len(sys.argv) > 2 else "my_pc_model.pt"

# Model configuration
cfg = train2.Cfg(D=64, L=3, H=4, HID=128)

# Train the model
model = train2.train(
    minutes,
    out_pt,
    cfg=cfg,
    bs=32,
    log_every=100
)

# Export the trained model
train2.export(model, "my_pc_tiny.bin")

# Test questions
test_questions = [
    my_data.PAIRS[0][0],
    "Explain a convolutional neural network.",
    "Capital of Mars?",
]

# Display model answers
for q, a in train2.answer_many(model, test_questions).items():
    print(f"Q: {q}\nA: {a}\n")
