import numpy as np
import os
from model import NeuralNetwork

# ----------------------------------
# 1. Load MNIST dataset
# ----------------------------------

data = np.load("mnist.npz")

X_train = data["x_train"].astype(np.float32) / 255.0
y_train = data["y_train"]

X_test = data["x_test"].astype(np.float32) / 255.0
y_test = data["y_test"]

# Flatten images: 28x28 -> 784
X_train = X_train.reshape(60000, 784)
X_test = X_test.reshape(10000, 784)


# ----------------------------------
# 2. Create or load neural network
# ----------------------------------

model = NeuralNetwork()

if os.path.exists("trained_model.npz"):

    saved = np.load("trained_model.npz")

    model.W1 = saved["W1"]
    model.b1 = saved["b1"]
    model.W2 = saved["W2"]
    model.b2 = saved["b2"]

    completed_epochs = int(saved["completed_epochs"])

    print("Previous training progress loaded!")
    print("Previously completed epochs:", completed_epochs)

else:

    completed_epochs = 0
    print("No previous model found. Starting fresh!")


# ----------------------------------
# 3. Training settings
# ----------------------------------

epochs = 5
batch_size = 128
learning_rate = 0.1


# ----------------------------------
# 4. Training loop
# ----------------------------------

for epoch in range(epochs):

    # Shuffle training data
    indices = np.random.permutation(len(X_train))

    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]

    total_loss = 0

    # Process batches
    for i in range(0, len(X_shuffled), batch_size):

        X = X_shuffled[i:i + batch_size]
        y = y_shuffled[i:i + batch_size]

        # Forward propagation
        predictions = model.forward(X)

        # One-hot encoding
        targets = np.zeros((len(y), 10))
        targets[np.arange(len(y)), y] = 1

        # Cross-entropy loss
        loss = -np.mean(
            np.sum(
                targets * np.log(np.clip(predictions, 1e-8, 1.0)),
                axis=1
            )
        )

        total_loss += loss * len(y)

        # ----------------------------------
        # 5. BACKPROPAGATION
        # ----------------------------------

        m = len(X)

        # Output layer gradients
        dZ2 = (predictions - targets) / m

        dW2 = np.dot(model.A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # Hidden layer gradients
        dA1 = np.dot(dZ2, model.W2.T)

        dZ1 = dA1 * (model.Z1 > 0)

        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # ----------------------------------
        # 6. UPDATE WEIGHTS
        # ----------------------------------

        model.W2 -= learning_rate * dW2
        model.b2 -= learning_rate * db2

        model.W1 -= learning_rate * dW1
        model.b1 -= learning_rate * db1

    # ----------------------------------
    # 7. Calculate training accuracy
    # ----------------------------------

    train_predictions = np.argmax(
        model.forward(X_train[:5000]), axis=1
    )

    accuracy = np.mean(
        train_predictions == y_train[:5000]
    ) * 100

    average_loss = total_loss / len(X_train)

    completed_epochs += 1

    print(
        f"Epoch {completed_epochs} | "
        f"Loss: {average_loss:.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

    # ----------------------------------
    # 8. Save training progress
    # ----------------------------------

    np.savez(
        "trained_model.npz",
        W1=model.W1,
        b1=model.b1,
        W2=model.W2,
        b2=model.b2,
        completed_epochs=completed_epochs
    )

    print("Training progress saved!")


# ----------------------------------
# 9. Test the trained model
# ----------------------------------

test_predictions = np.argmax(
    model.forward(X_test), axis=1
)

test_accuracy = np.mean(
    test_predictions == y_test
) * 100

print("\nFinal Test Accuracy:", round(test_accuracy, 2), "%")