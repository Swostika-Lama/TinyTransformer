
import random

# CNN Fundamentals dataset for Tiny-2.1
# Each training example contains:
# (question, answer, category)

QA_PAIRS = [
    ("What is a CNN?", "A CNN is a neural network designed to process grid-like data such as images.", "basics"),
    ("What does CNN stand for?", "CNN stands for Convolutional Neural Network.", "basics"),
    ("What is a neural network?", "A neural network is a model that learns patterns from data.", "basics"),
    ("What is deep learning?", "Deep learning uses neural networks with multiple layers.", "basics"),
    ("What is computer vision?", "Computer vision helps computers understand images and videos.", "basics"),
    ("What is image classification?", "Image classification assigns a category to an image.", "basics"),
    ("Why are CNNs useful?", "CNNs learn visual features such as edges shapes and textures.", "basics"),
    ("What type of data do CNNs process?", "CNNs commonly process images and other grid-like data.", "basics"),
    ("What is an image pixel?", "A pixel is the smallest individual unit of a digital image.", "basics"),
    ("What is an RGB image?", "An RGB image contains red green and blue color channels.", "basics"),

    ("What is convolution?", "Convolution applies a filter to an input to detect features.", "convolution"),
    ("What is a convolution layer?", "A convolution layer applies learnable filters to input data.", "convolution"),
    ("What is a kernel?", "A kernel is a small matrix of weights used to detect features.", "convolution"),
    ("What is a filter in CNN?", "A filter detects patterns such as edges or textures in an image.", "convolution"),
    ("What is a feature map?", "A feature map is the output produced by applying a filter.", "convolution"),
    ("How does a CNN detect edges?", "CNN filters learn patterns that respond to edges in images.", "convolution"),
    ("What is a receptive field?", "A receptive field is the input region that affects a neuron.", "convolution"),
    ("What are convolution weights?", "Convolution weights are learned values inside filters.", "convolution"),
    ("What is a feature extractor?", "A feature extractor identifies useful patterns from input data.", "convolution"),
    ("Why do CNNs share weights?", "Weight sharing reduces parameters because the same filter is used across an image.", "convolution"),

    ("What is stride?", "Stride is the number of pixels a filter moves at each step.", "convolution"),
    ("What happens when stride increases?", "Increasing stride usually makes the output feature map smaller.", "convolution"),
    ("What is padding?", "Padding adds extra pixels around the input image.", "convolution"),
    ("Why is padding used?", "Padding helps preserve spatial dimensions after convolution.", "convolution"),
    ("What is zero padding?", "Zero padding adds pixels with value zero around the input.", "convolution"),
    ("What is valid padding?", "Valid padding applies convolution without adding extra border pixels.", "convolution"),
    ("What is same padding?", "Same padding aims to keep the output dimensions equal to the input dimensions when stride is one.", "convolution"),
    ("What is a one by one convolution?", "A one by one convolution combines information across channels at each pixel.", "convolution"),
    ("What is a channel?", "A channel stores one component of image or feature data.", "convolution"),
    ("How many channels does an RGB image have?", "An RGB image has three color channels.", "convolution"),

    ("What is pooling?", "Pooling reduces the spatial dimensions of feature maps.", "pooling"),
    ("What is max pooling?", "Max pooling selects the largest value from each local region.", "pooling"),
    ("What is average pooling?", "Average pooling calculates the average value in each local region.", "pooling"),
    ("Why is pooling used?", "Pooling reduces computation and helps retain important features.", "pooling"),
    ("What is a pooling window?", "A pooling window is the region used to calculate a pooled value.", "pooling"),
    ("Does max pooling learn weights?", "Standard max pooling does not learn weights.", "pooling"),
    ("What happens after pooling?", "The feature map usually has smaller spatial dimensions.", "pooling"),
    ("What is global average pooling?", "Global average pooling averages each feature map into one value.", "pooling"),
    ("What is downsampling?", "Downsampling reduces the spatial resolution of data.", "pooling"),
    ("What is spatial resolution?", "Spatial resolution describes the height and width of an image or feature map.", "pooling"),

    ("What is an activation function?", "An activation function introduces nonlinearity into a neural network.", "activation"),
    ("What is ReLU?", "ReLU returns zero for negative inputs and the input value for positive inputs.", "activation"),
    ("Why is ReLU popular?", "ReLU is simple and helps neural networks learn nonlinear patterns.", "activation"),
    ("What is sigmoid?", "Sigmoid maps a value to a range between zero and one.", "activation"),
    ("What is softmax?", "Softmax converts scores into probabilities that sum to one.", "activation"),
    ("What is a nonlinear function?", "A nonlinear function does not follow a straight-line relationship.", "activation"),
    ("What happens without nonlinear activation?", "A network made only of linear layers behaves like one linear transformation.", "activation"),
    ("Where is ReLU used in CNNs?", "ReLU is commonly applied after convolution layers.", "activation"),

    ("What is flattening?", "Flattening converts multidimensional feature maps into a one dimensional vector.", "architecture"),
    ("Why do we flatten feature maps?", "Flattening prepares features for a fully connected layer.", "architecture"),
    ("What is a dense layer?", "A dense layer connects each input value to every output neuron.", "architecture"),
    ("What is a fully connected layer?", "A fully connected layer is another name for a dense layer.", "architecture"),
    ("What is the output layer?", "The output layer produces the final prediction of a model.", "architecture"),
    ("What is a CNN architecture?", "A CNN architecture is the arrangement of convolution pooling and other layers.", "architecture"),
    ("What is a hidden layer?", "A hidden layer processes information between input and output layers.", "architecture"),
    ("What is a deep CNN?", "A deep CNN contains multiple layers that learn increasingly complex features.", "architecture"),
    ("What is a batch dimension?", "The batch dimension represents the number of examples processed together.", "architecture"),
    ("What is a tensor?", "A tensor is a multidimensional array used to represent data.", "architecture"),

    ("How does a CNN learn?", "A CNN learns by adjusting its weights to reduce prediction errors.", "training"),
    ("What is training data?", "Training data is the data used to teach a machine learning model.", "training"),
    ("What is a label?", "A label is the correct category or target associated with an example.", "training"),
    ("What is a loss function?", "A loss function measures how far predictions are from correct answers.", "training"),
    ("What is cross entropy loss?", "Cross entropy measures the difference between predicted probabilities and target classes.", "training"),
    ("What is backpropagation?", "Backpropagation calculates gradients used to update model weights.", "training"),
    ("What is gradient descent?", "Gradient descent updates model parameters to reduce the loss.", "training"),
    ("What is an optimizer?", "An optimizer updates model weights using calculated gradients.", "training"),
    ("What is a learning rate?", "The learning rate controls the size of weight updates.", "training"),
    ("What is an epoch?", "An epoch is one complete pass through the training dataset.", "training"),
    ("What is a batch size?", "Batch size is the number of examples processed in one training step.", "training"),
    ("What is overfitting?", "Overfitting happens when a model memorizes training data and performs poorly on new data.", "training"),
    ("What is underfitting?", "Underfitting happens when a model fails to learn important patterns.", "training"),
    ("What is validation data?", "Validation data helps evaluate a model during development.", "training"),
    ("What is test data?", "Test data evaluates model performance on unseen examples.", "training"),
    ("What is data augmentation?", "Data augmentation creates varied training examples using transformations.", "training"),
    ("What is dropout?", "Dropout randomly disables some neurons during training to reduce overfitting.", "training"),
    ("What is a parameter?", "A parameter is a learned value such as a weight or bias.", "training"),
    ("What is an inference step?", "Inference is using a trained model to make predictions.", "training"),
    ("Why normalize images?", "Normalization scales pixel values to make training more stable.", "training"),

    ("What is image recognition?", "Image recognition identifies objects or patterns in images.", "applications"),
    ("Can CNNs recognize animals?", "Yes CNNs can classify images of animals.", "applications"),
    ("How are CNNs used in healthcare?", "CNNs can help analyze medical images such as X rays.", "applications"),
    ("How are CNNs used in self driving cars?", "CNNs can detect roads vehicles and pedestrians in camera images.", "applications"),
    ("Can CNNs detect faces?", "Yes CNNs can learn features useful for face detection.", "applications"),
    ("What is object detection?", "Object detection identifies objects and their locations in an image.", "applications"),
    ("What is image segmentation?", "Image segmentation assigns a class to individual image pixels.", "applications"),
    ("What is facial recognition?", "Facial recognition compares facial features to identify a person.", "applications"),
    ("Can CNNs process video?", "Yes CNNs can process individual video frames.", "applications"),
    ("What is handwritten digit recognition?", "It is the task of identifying digits written by hand.", "applications"),

    ("What is MNIST?", "MNIST is a dataset of handwritten digit images.", "datasets"),
    ("What is CIFAR 10?", "CIFAR 10 is a dataset containing images from ten classes.", "datasets"),
    ("What is ImageNet?", "ImageNet is a large dataset of labeled images.", "datasets"),
    ("What is a training sample?", "A training sample is one example used to train a model.", "datasets"),
    ("What is a class in classification?", "A class is one possible category predicted by a classifier.", "datasets"),
    ("What is class imbalance?", "Class imbalance occurs when some categories have many more examples than others.", "datasets"),
    ("Why split a dataset?", "A dataset is split to train validate and test a model fairly.", "datasets"),
    ("What is a grayscale image?", "A grayscale image contains intensity values instead of color channels.", "datasets"),
    ("What is image resizing?", "Image resizing changes the height and width of an image.", "datasets"),
    ("What is a pixel value?", "A pixel value represents the intensity or color at one image location.", "datasets"),
]


# Separate test examples: do not use these during training.
TEST_PAIRS = [
    ("Explain a convolutional neural network.", "A CNN is a neural network designed to process grid-like data such as images.", "basics"),
    ("What is the full form of CNN?", "CNN stands for Convolutional Neural Network.", "basics"),
    ("How does a filter find patterns?", "A filter detects patterns such as edges or textures in an image.", "convolution"),
    ("What does the movement of a kernel mean?", "Stride is the number of pixels a filter moves at each step.", "convolution"),
    ("Why add zeros around an image?", "Padding adds extra pixels around the input image.", "convolution"),
    ("How does max pooling work?", "Max pooling selects the largest value from each local region.", "pooling"),
    ("What does ReLU return for negative numbers?", "ReLU returns zero for negative inputs and the input value for positive inputs.", "activation"),
    ("Why convert feature maps into a vector?", "Flattening prepares features for a fully connected layer.", "architecture"),
    ("How does a CNN update its weights?", "A CNN learns by adjusting its weights to reduce prediction errors.", "training"),
    ("Give an example of CNN use in medicine.", "CNNs can help analyze medical images such as X rays.", "applications"),
]

PAIRS = QA_PAIRS

def sample(rng, test=False, name=None):
    """Return one question, answer, and category in Tiny-2.1 format."""
    if test:
        candidates = [item for item in TEST_PAIRS if name is None or item[2] == name]
    else:
        candidates = [item for item in QA_PAIRS if name is None or item[2] == name]

    if not candidates:
        candidates = TEST_PAIRS if test else QA_PAIRS

    return rng.choice(candidates)


if __name__ == "__main__":
    print("CNN Fundamentals dataset")
    print("Training examples:", len(QA_PAIRS))
    print("Test examples:", len(TEST_PAIRS))
    print("\nSample training examples:")

    rng = random.Random(42)

    for _ in range(5):
        print(sample(rng))

    print("\nLongest training sequence:")
    longest = max(
        len(question) + 1 + len(answer) + 1
        for question, answer, _ in QA_PAIRS
    )
    print(longest, "characters")
