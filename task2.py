
import os
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# CPU training and num_workers=0 for Windows compatibility
device = torch.device("cpu")

os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)

print("Device:", device)


# ==========================================
# 2. LOAD BREAST CANCER DATASET
# ==========================================

print("\nLOADING DATASET")

data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["target"] = data.target

# Save dataset as CSV
df.to_csv("data/breast_cancer.csv", index=False)

print("Dataset saved successfully!")
print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["target"].value_counts())


# ==========================================
# 3. SPLIT DATA INTO TRAIN AND VALIDATION
# ==========================================

X = df.drop("target", axis=1).values
y = df["target"].values

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("\nTRAIN AND VALIDATION SHAPES")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)


# ==========================================
# 4. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

# Fit only on training data
X_train = scaler.fit_transform(X_train)

# Transform validation data
X_val = scaler.transform(X_val)

print("\nFeature scaling completed!")


# ==========================================
# 5. CUSTOM CSV DATASET CLASS
# ==========================================

class CsvDataset(Dataset):

    def __init__(self, features, labels):

        self.X = torch.tensor(
            features,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            labels,
            dtype=torch.float32
        ).reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


# Create datasets
train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)

print("\nDATASET INFORMATION")

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

sample_X, sample_y = train_dataset[0]

print("Sample tensor:", sample_X.shape)
print("Sample label:", sample_y)


# ==========================================
# 6. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

print("\nDATALOADERS CREATED")

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# ==========================================
# 7. BUILD MLP MODEL
# ==========================================

class MLP(nn.Module):

    def __init__(self, input_size):

        super(MLP, self).__init__()

        self.network = nn.Sequential(

            # First hidden layer
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Second hidden layer
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Output layer
            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x)


model = MLP(input_size=X_train.shape[1]).to(device)


# Count trainable parameters
total_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nMODEL INFORMATION")
print(model)
print("Params:", total_params)


# ==========================================
# 8. LOSS FUNCTION AND OPTIMIZER
# ==========================================

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

EPOCHS = 40
PATIENCE = 8

best_val_accuracy = 0.0
best_epoch = 0
best_model_weights = None

patience_counter = 0

train_losses = []
val_accuracies = []


# ==========================================
# 9. TRAINING AND VALIDATION FUNCTIONS
# ==========================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        # 1. Zero gradients
        optimizer.zero_grad()

        # 2. Forward propagation
        outputs = model(inputs)

        # 3. Calculate loss
        loss = criterion(outputs, labels)

        # 4. Backpropagation
        loss.backward()

        # 5. Update weights
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    return running_loss / len(train_dataset)


def validate():

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            probabilities = torch.sigmoid(outputs)

            predictions = (probabilities >= 0.5).float()

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    accuracy = correct / total

    return accuracy


# ==========================================
# 10. TRAINING LOOP WITH EARLY STOPPING
# ==========================================

print("\nSTARTING MODEL TRAINING")

for epoch in range(EPOCHS):

    train_loss = train_one_epoch()

    val_accuracy = validate()

    train_losses.append(train_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Training Loss: {train_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    # Save best model weights
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1

        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        patience_counter = 0

    else:

        patience_counter += 1

    # Early stopping
    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered!")

        break


# ==========================================
# 11. RESTORE AND SAVE BEST MODEL
# ==========================================

model.load_state_dict(best_model_weights)

torch.save(
    model.state_dict(),
    "outputs/best_model.pth"
)

print("\nMODEL TRAINING COMPLETED")

print("Best validation accuracy:",
      round(best_val_accuracy, 4))

print("Best epoch:", best_epoch)

print("Model saved successfully!")


# ==========================================
# 12. PLOT TRAINING LOSS
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("PyTorch MLP Training Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/training_loss.png",
    dpi=300
)

plt.show()


# ==========================================
# 13. EVALUATE ORIGINAL MODEL
# ==========================================

model.eval()

original_predictions = []

with torch.no_grad():

    for inputs, labels in val_loader:

        outputs = model(inputs)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).int()

        original_predictions.extend(
            predictions.cpu().numpy().flatten()
        )

original_accuracy = accuracy_score(
    y_val,
    original_predictions
)

print("\nORIGINAL MODEL ACCURACY:",
      round(original_accuracy, 4))


# ==========================================
# 14. LOAD SAVED MODEL INTO NEW MODEL
# ==========================================

new_model = MLP(
    input_size=X_train.shape[1]
).to(device)

new_model.load_state_dict(
    torch.load(
        "outputs/best_model.pth",
        map_location=device,
        weights_only=True
    )
)

new_model.eval()

reloaded_predictions = []

with torch.no_grad():

    for inputs, labels in val_loader:

        outputs = new_model(inputs)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).int()

        reloaded_predictions.extend(
            predictions.cpu().numpy().flatten()
        )

reloaded_accuracy = accuracy_score(
    y_val,
    reloaded_predictions
)

print("\nMODEL RELOADING VERIFICATION")

print("Original accuracy:",
      round(original_accuracy, 4))

print("Reloaded model accuracy:",
      round(reloaded_accuracy, 4))

print(
    "Predictions identical:",
    np.array_equal(
        original_predictions,
        reloaded_predictions
    )
)

print(
    "Accuracy identical:",
    original_accuracy == reloaded_accuracy
)


# ==========================================
# 15. SCIKIT-LEARN LOGISTIC REGRESSION
# ==========================================

print("\nLOGISTIC REGRESSION COMPARISON")

logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=SEED
)

logistic_model.fit(
    X_train,
    y_train
)

lr_predictions = logistic_model.predict(X_val)

lr_accuracy = accuracy_score(
    y_val,
    lr_predictions
)

print("Logistic Regression Accuracy:",
      round(lr_accuracy, 4))


# ==========================================
# 16. CLASSIFICATION REPORT
# ==========================================

print("\nPYTORCH CLASSIFICATION REPORT")

print(
    classification_report(
        y_val,
        original_predictions,
        target_names=data.target_names
    )
)

print("\nLOGISTIC REGRESSION CLASSIFICATION REPORT")

print(
    classification_report(
        y_val,
        lr_predictions,
        target_names=data.target_names
    )
)


# ==========================================
# 17. FINAL MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame({

    "Model": [
        "PyTorch MLP",
        "Logistic Regression"
    ],

    "Validation Accuracy": [
        original_accuracy,
        lr_accuracy
    ]

})

print("\nFINAL MODEL COMPARISON")

print(comparison.to_string(index=False))

print("\nALL TASK 2 REQUIREMENTS COMPLETED!")
