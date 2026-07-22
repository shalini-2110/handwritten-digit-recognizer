"""
Handwritten Digit Recognizer
============================
A beginner deep learning project that classifies handwritten digits (0-9)
using the MNIST dataset, built with TensorFlow/Keras.

This script trains two models:
1. A simple fully-connected (Dense) neural network
2. A Convolutional Neural Network (CNN) for improved accuracy

Author: [Your Name]
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Conv2D, MaxPooling2D
from sklearn.metrics import confusion_matrix
import seaborn as sns


# ---------------------------------------------------------
# 1. LOAD AND PREPROCESS THE DATA
# ---------------------------------------------------------
# MNIST: 60,000 training images + 10,000 test images, each 28x28 grayscale,
# labeled with the correct digit (0-9).
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values from [0, 255] to [0, 1].
# Smaller, consistent-scale numbers train faster and more stably.
x_train = x_train / 255.0
x_test = x_test / 255.0

print("Training images:", x_train.shape)
print("Test images:", x_test.shape)


# ---------------------------------------------------------
# 2. BASELINE MODEL: SIMPLE DENSE (FULLY-CONNECTED) NETWORK
# ---------------------------------------------------------
# Flatten: unrolls each 28x28 image into a flat list of 784 numbers.
# Dense(128): a hidden layer of 128 neurons, each looking at all 784 inputs.
# Dense(10): output layer, one neuron per digit (0-9), softmax gives probabilities.
dense_model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

dense_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining baseline Dense model...")
dense_model.fit(x_train, y_train, epochs=5, validation_split=0.1)

dense_test_loss, dense_test_acc = dense_model.evaluate(x_test, y_test)
print(f"Dense model test accuracy: {dense_test_acc:.4f}")


# ---------------------------------------------------------
# 3. IMPROVED MODEL: CONVOLUTIONAL NEURAL NETWORK (CNN)
# ---------------------------------------------------------
# CNNs preserve spatial structure in images instead of flattening immediately.
# Conv2D: slides small filters across the image to detect local patterns
#         (edges, curves) regardless of their position in the image.
# MaxPooling2D: shrinks the feature map, keeping only the strongest signals.

# CNNs expect an explicit channel dimension (1 = grayscale).
x_train_cnn = x_train.reshape(-1, 28, 28, 1)
x_test_cnn = x_test.reshape(-1, 28, 28, 1)

cnn_model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining CNN model...")
cnn_model.fit(x_train_cnn, y_train, epochs=5, validation_split=0.1)

cnn_test_loss, cnn_test_acc = cnn_model.evaluate(x_test_cnn, y_test)
print(f"CNN model test accuracy: {cnn_test_acc:.4f}")


# ---------------------------------------------------------
# 4. ERROR ANALYSIS: CONFUSION MATRIX (using the CNN model)
# ---------------------------------------------------------
# Shows exactly which digits get confused with which.
# Rows = true digit, Columns = predicted digit.
predictions = cnn_model.predict(x_test_cnn)
predicted_labels = np.argmax(predictions, axis=1)

cm = confusion_matrix(y_test, predicted_labels)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted digit')
plt.ylabel('True digit')
plt.title('Confusion Matrix (CNN model)')
plt.savefig('confusion_matrix.png')
plt.show()


# ---------------------------------------------------------
# 5. VISUALIZE A SINGLE PREDICTION
# ---------------------------------------------------------
index = 0
image = x_test[index]
true_label = y_test[index]

single_pred = cnn_model.predict(image.reshape(1, 28, 28, 1))
predicted_label = np.argmax(single_pred)

plt.imshow(image, cmap='gray')
plt.title(f"True: {true_label}, Predicted: {predicted_label}")
plt.savefig('sample_prediction.png')
plt.show()


# ---------------------------------------------------------
# 6. SAVE THE TRAINED MODEL
# ---------------------------------------------------------
cnn_model.save('digit_recognizer_cnn.h5')
print("\nModel saved as digit_recognizer_cnn.h5")
