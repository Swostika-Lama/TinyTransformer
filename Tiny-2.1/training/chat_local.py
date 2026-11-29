
import train2

# Load the trained 3-minute model
model = train2.load_model("../../homework/checkpoints/local_3m.pt")

print("\nTiny Transformer Chat")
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
