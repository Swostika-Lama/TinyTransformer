# Part 2 – Training Observations

## 1. Training Loss

The custom CNN model was trained for 5 minutes and completed 7,921 training steps.

The initial training loss was approximately 3.391 at step 100. It gradually decreased and reached approximately 0.000 by the end of training.

The assignment gives ln(97) ≈ 4.57 as the initial random-guessing reference. Our initial loss was already lower than this reference. This may be due to the training setup and dataset distribution.

The very low final training loss indicates that the model learned the training examples very well. However, a low training loss does not guarantee that the model can answer unseen questions correctly.

## 2. Memorization vs. Generalization

I tested the model using exact training questions, reworded questions, and an unrelated question.

- **Exact training question:** The model correctly answered "What is a CNN?" with the expected definition.
- **Reworded question:** When asked "Explain a convolutional neural network," the model generated an incorrect and mostly unreadable answer.
- **Unknown question:** When asked "Capital of Mars?", the model generated meaningless text.

I also evaluated the model on 10 held-out questions that were not included in the training dataset. The generated answers were mostly incorrect.

## 3. Conclusion

The experiment shows that the model can memorize exact question-answer examples when trained on a small custom dataset. However, it struggles with paraphrased questions and questions outside its training distribution.

This indicates poor generalization despite the very low training loss. The results demonstrate why evaluation on separate, unseen test examples is important when developing machine learning models.