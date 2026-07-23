# Handwritten Digit Recognizer

This is my first deep learning project — a model that recognizes handwritten digits (0-9) using the MNIST dataset. I built this to learn the basics of neural networks and computer vision, working through it step by step with TensorFlow/Keras.

## What it does

Takes an image of a handwritten digit (28x28 pixels, grayscale) and predicts which digit (0-9) it is. I built two versions:

1. **A simple Dense (fully-connected) neural network** — the baseline, got ~97.3% accuracy on the test set
2. **A CNN (Convolutional Neural Network)** — a step up from the Dense model, since it actually looks at spatial patterns in the image (edges, curves) instead of treating every pixel independently

## Dataset

MNIST — 70,000 labeled images of handwritten digits, 60,000 for training and 10,000 held out for testing. Comes built into Keras (`tensorflow.keras.datasets.mnist`), so no manual downloading needed.

## How the models work

**Preprocessing:** each pixel is a brightness value from 0-255. I normalized these to 0-1, since neural nets train more stably with smaller numbers.

**Dense model:**
```
Flatten(28x28 → 784)   # unroll the image into one long list
Dense(128, relu)       # hidden layer, learns to detect patterns
Dense(10, softmax)     # output layer, one neuron per digit, gives probabilities
```

**CNN:**
```
Conv2D(32 filters) → MaxPooling2D
Conv2D(64 filters) → MaxPooling2D
Flatten → Dense(64, relu) → Dense(10, softmax)
```
The Conv2D layers slide small filters across the image to pick up local patterns wherever they appear, instead of only ever looking at one fixed pixel position (which is the limitation of the Dense model).

**Training setup:** Adam optimizer, sparse categorical crossentropy loss, 5 epochs, 10% of training data held back each epoch to check for overfitting.

## A bug I ran into (and what it taught me)

Early on, my model's accuracy got stuck at ~11% no matter what — basically random guessing across 10 digits. Loss wasn't dropping either. Took me a while to track down: I'd accidentally run the normalization line (`x_train = x_train / 255.0`) **twice**, which shrank every pixel value down to almost zero the second time. With the data basically flattened to near-zero, there was no real signal left for the model to learn from — every digit looked almost identical to it.

The fix was just reloading the raw data and normalizing exactly once. But it was a good lesson in checking `.min()` / `.max()` on your data when something looks broken, instead of assuming the model architecture itself is wrong.

## Results

| Model | Test Accuracy |
|-------|---------------|
| Dense (baseline) | ~97.3% |
| CNN | ~99% (typical for this architecture) |

I also looked at a confusion matrix to see which digits the model mixes up most — mostly small numbers off the diagonal, no major systematic confusion, which lined up with the overall accuracy being solid.

## What's next

Things I want to try as I keep going with this:
- Test the model on my own handwriting (photo → resize to 28x28 → grayscale → feed to model) — real-world images rarely match MNIST's exact style, so I expect this to be a good stress test
- Try data augmentation (rotating/shifting training images slightly) to make the model more robust
- Compare a few different architectures (more layers, dropout, batch normalization) to see what actually moves accuracy
- Eventually try a harder dataset (like Fashion-MNIST or a custom handwriting sample set)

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
