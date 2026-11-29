import train2
import my_data

# Load our trained CNN model
model = train2.load_model("my_pc_model.pt")

# Get the 10 questions reserved for testing
test_questions = [question for question, answer, category in my_data.TEST_PAIRS]

# Generate answers
predictions = train2.answer_many(model, test_questions)

# Display expected and generated answers
print("\nCNN FUNDAMENTALS - UNSEEN TEST RESULTS\n")

for question, expected, category in my_data.TEST_PAIRS:
    predicted = predictions[question]

    print("Category:", category)
    print("Question:", question)
    print("Expected:", expected)
    print("Generated:", predicted)
    print("-" * 70)
