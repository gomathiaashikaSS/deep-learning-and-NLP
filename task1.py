
import numpy as np
import matplotlib.pyplot as plt
import torch
import os

# ==========================================
# 1. ACTIVATION FUNCTIONS
# ==========================================

def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


# ==========================================
# 2. LOSS FUNCTIONS
# ==========================================

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )


# Test activation functions
print("\nACTIVATION FUNCTIONS")

print("ReLU:", relu(np.array([-2, 0, 2])))
print("Sigmoid:", sigmoid(np.array([-2, 0, 2])))

print("Softmax:", softmax(np.array([2.0, 1.0, 0.1])))

print("\nLOSS FUNCTIONS")

print("MSE:", mse(np.array([1, 0]), np.array([0.8, 0.2])))

print("Cross Entropy:", cross_entropy(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))


# ==========================================
# 3. XOR DATASET
# ==========================================

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float64)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float64)


# ==========================================
# 4. INITIALIZE 2-4-1 NETWORK
# ==========================================

np.random.seed(42)

# Input layer: 2 neurons
# Hidden layer: 4 neurons
# Output layer: 1 neuron

initial_weights = {
    "W1": np.random.randn(2, 4),
    "b1": np.zeros((1, 4)),
    "W2": np.random.randn(4, 1),
    "b2": np.zeros((1, 1))
}


# ==========================================
# 5. FORWARD AND BACKWARD PROPAGATION
# ==========================================

def train_network(learning_rate, epochs=5000):

    W1 = initial_weights["W1"].copy()
    b1 = initial_weights["b1"].copy()
    W2 = initial_weights["W2"].copy()
    b2 = initial_weights["b2"].copy()

    losses = []

    for epoch in range(epochs):

        # FORWARD PROPAGATION

        z1 = np.dot(X, W1) + b1
        a1 = relu(z1)

        z2 = np.dot(a1, W2) + b2
        a2 = sigmoid(z2)

        # Calculate loss

        loss = cross_entropy(y, a2)

        if not np.isfinite(loss):
            print("Training became unstable at epoch:", epoch)
            break

        losses.append(loss)

        # BACKPROPAGATION

        m = X.shape[0]

        # Output layer gradients
        dz2 = (a2 - y) / m

        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # Hidden layer gradients
        da1 = np.dot(dz2, W2.T)

        dz1 = da1 * (z1 > 0)

        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # UPDATE WEIGHTS

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    # Final predictions

    hidden = relu(np.dot(X, W1) + b1)
    predictions = sigmoid(np.dot(hidden, W2) + b2)

    return losses, predictions


# ==========================================
# 6. TRAIN WITH LEARNING RATE 0.5
# ==========================================

print("\nTRAINING XOR NETWORK")

loss_05, predictions = train_network(
    learning_rate=0.5,
    epochs=5000
)

print("Learning rate: 0.5")
print("Final loss:", loss_05[-1])

print("\nXOR PREDICTIONS")

for i in range(len(X)):
    print(
        X[i],
        "Predicted probability:", predictions[i][0],
        "Predicted class:", int(predictions[i][0] >= 0.5),
        "Actual:", int(y[i][0])
    )


# ==========================================
# 7. COMPARE LEARNING RATES
# ==========================================

loss_001, pred_001 = train_network(
    learning_rate=0.01,
    epochs=5000
)

loss_5, pred_5 = train_network(
    learning_rate=5,
    epochs=5000
)

print("\nLEARNING RATE COMPARISON")

print("LR 0.01 final loss:", loss_001[-1])
print("LR 0.5 final loss:", loss_05[-1])
print("LR 5 final loss:", loss_5[-1])


# ==========================================
# 8. PLOT LOSS CURVES
# ==========================================

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(10, 6))

plt.plot(loss_05, label="Learning Rate 0.5")
plt.plot(loss_001, label="Learning Rate 0.01")
plt.plot(loss_5, label="Learning Rate 5")

plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")

plt.title("XOR Neural Network - Learning Rate Comparison")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("outputs/loss_curve.png", dpi=300)

plt.show()

print("\nLoss curve saved successfully!")


# ==========================================
# 9. MANUAL GRADIENT CALCULATION
# ==========================================

print("\nMANUAL GRADIENT CALCULATION")

w = 1
x = 2
b = 0
t = 10

# Loss = (w*x + b - t)^2

prediction = w * x + b

loss = (prediction - t) ** 2

# Gradient with respect to w
dw = 2 * (prediction - t) * x

# Gradient with respect to b
db = 2 * (prediction - t)

print("Prediction:", prediction)
print("Loss:", loss)
print("Manual dw:", dw)
print("Manual db:", db)


# ==========================================
# 10. VERIFY USING PYTORCH AUTOGRAD
# ==========================================

print("\nPYTORCH AUTOGRAD VERIFICATION")

w_torch = torch.tensor(
    1.0,
    requires_grad=True
)

b_torch = torch.tensor(
    0.0,
    requires_grad=True
)

x_torch = torch.tensor(2.0)
t_torch = torch.tensor(10.0)

prediction_torch = w_torch * x_torch + b_torch

loss_torch = (prediction_torch - t_torch) ** 2

loss_torch.backward()

print("PyTorch Loss:", loss_torch.item())
print("PyTorch dw:", w_torch.grad.item())
print("PyTorch db:", b_torch.grad.item())

print("\nTASK 1 COMPLETED!")
