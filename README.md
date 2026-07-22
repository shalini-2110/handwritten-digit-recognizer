# Handwritten Digit Recognizer

A beginner deep learning project that classifies handwritten digits (0-9) using the MNIST dataset. Built with TensorFlow/Keras as an introduction to neural networks and computer vision.

## Overview

This project trains two models to recognize handwritten digits:

1. **A simple Dense (fully-connected) neural network** — baseline model, ~97-98% test accuracy
2. **A Convolutional Neural Network (CNN)** — improved model that preserves spatial structure in images, typically ~99% test accuracy

## Dataset

**MNIST**: 70,000 labeled images of handwritten digits (0-9), each 28x28 pixels, grayscale.
- 60,000 images for training
- 10,000 images for testing (held out, never seen during training)

The dataset is loaded directly via `tensorflow.keras.datasets.mnist` — no manual download needed.

## How it works

### 1. Preprocessing
- Each image is a 28x28 grid of pixel brightness values (0 = black, 255 = white)
- Pixel values are normalized to a 0-1 range for stable, efficient training

### 2. Baseline model architecture (Dense)
```
Flatten(28x28 → 784)  → unrolls the image into a flat list
Dense(128, relu)      → hidden layer of 128 neurons, detects patterns
Dense(10, softmax)    → output layer, one neuron per digit, gives probabilities
```

### 3. Improved model architecture (CNN)
```
Conv2D(32 filters) → MaxPooling2D
Conv2D(64 filters) → MaxPooling2D
Flatten → Dense(64, relu) → Dense(10, softmax)
```
Convolutional layers slide small filters across the image to detect local patterns (edges, curves) regardless of position, which better matches the structure of image data compared to a plain Dense network.

### 4. Training
Both models are trained using:
- **Optimizer:** Adam (adjusts weights based on prediction error)
- **Loss function:** Sparse categorical crossentropy (measures how wrong each prediction is)
- **Epochs:** 5 full passes through the training data
- **Validation split:** 10% of training data held back each epoch to monitor generalization

### 5. Evaluation
- Test accuracy is measured on the 10,000 held-out test images
- A confusion matrix shows exactly which digits get confused with which
- Individual predictions can be visualized against the true label

## Results

| Model | Test Accuracy |
|-------|---------------|
| Dense (baseline) | ~97.3% |
| CNN (improved) | ~99% (typical) |

## Requirements
```
tensorflow
numpy
matplotlib
scikit-learn
seaborn
```

## Usage
```bash
python digit_recognizer.py
```

## Key Concepts Learned
- How images are represented as numerical pixel arrays
- Neural network fundamentals: neurons, weights, biases, activation functions
- Forward pass, loss calculation, and backpropagation (training loop)
- Overfitting and the role of train/validation/test splits
- Convolutional Neural Networks and why they suit image data
- Model evaluation via accuracy and confusion matrices
