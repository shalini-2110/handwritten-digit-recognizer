# Project Notes: Tools & Concepts

My own reference notes for this project — what each library/function does and why it's used. Wrote this while going back through the code line by line to make sure I actually understood it, not just copied it.

## Libraries Used

| Library | What it's for | Where I used it |
|---|---|---|
| TensorFlow / Keras | The deep learning framework — builds, trains, and runs neural networks | Building `Sequential` models, all layers, `compile`, `fit`, `evaluate`, `predict` |
| NumPy | Working with arrays (grids of numbers) | Reshaping data, `np.argmax()` to pick the highest-probability prediction |
| Matplotlib | Plotting/visualization | Displaying images (`imshow`), showing/saving charts |
| Seaborn | Prettier statistical plots, built on Matplotlib | Drawing the confusion matrix heatmap |
| scikit-learn | General ML utility functions | `confusion_matrix()` — building the true-vs-predicted grid |

## Key Functions and Their Purpose

**Data:**
- `mnist.load_data()` — loads the 70,000 labeled digit images, pre-split into train/test
- `x_train / 255.0` — normalization (0-255 → 0-1) for stable training
- `.reshape(...)` — reorganizes array shape without changing values (flatten for Dense model input; add channel dimension for CNN)

**Building a model:**
- `Sequential([...])` — stacks layers in order, data flows top to bottom
- `Flatten` — unrolls a 2D image into a 1D list of numbers
- `Dense(n, activation=...)` — a fully-connected layer of `n` neurons, each looking at every input
- `Conv2D(n, (size,size), activation=...)` — `n` sliding filters that detect local patterns (edges, curves) anywhere in the image
- `MaxPooling2D((2,2))` — shrinks the feature map, keeping only the strongest signal per region

**Training:**
- `model.compile(optimizer=, loss=, metrics=)` — sets up how the model will learn
- `model.fit(x_train, y_train, epochs=, validation_split=)` — the actual training loop: guess, compare, adjust weights, repeat

**Evaluating:**
- `model.evaluate(x_test, y_test)` — checks performance on data never trained on
- `model.predict(...)` — runs new data through the trained model, returns probabilities
- `np.argmax(predictions, axis=1)` — converts probabilities into a single predicted digit
- `confusion_matrix(y_test, predicted_labels)` — builds the true-vs-predicted count grid

**Saving:**
- `model.save('filename.h5')` — saves the fully trained model to reuse later without retraining

## The Big Picture Flow

```
Raw images (pixels 0-255)
    -> normalize
Pixels 0-1
    -> feed into
Neural network (Dense or CNN)
    -> train (fit)
Learned weights
    -> test (evaluate)
Accuracy number
    -> analyze
Confusion matrix (where does it get confused?)
    -> save
Reusable model file
```
