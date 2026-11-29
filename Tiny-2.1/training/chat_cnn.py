import train2

# Load the custom CNN model
model = train2.load_model(
    "../../homework/checkpoints/my_pc_model.pt"
)

print("\nTiny Transformer - CNN Chat")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    answers = train2.answer_many(model, [question])
    print("Model:", answers[question])
    print()