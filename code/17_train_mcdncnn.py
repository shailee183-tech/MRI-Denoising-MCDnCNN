
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ==================================================
# 1. PATHS AND SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    ROOT / "data/processed/ixi/training/"
    "ixi_rician_5percent_training.npz"
)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "mcdncnn_checkpoint.pth"
MODEL_PATH = MODEL_DIR / "mcdncnn_rician_5percent.pth"
LOSS_PATH = MODEL_DIR / "training_loss_5percent.png"
CSV_PATH = MODEL_DIR / "training_loss_5percent.csv"

EPOCHS = 10
BATCH_SIZE = 4
LEARNING_RATE = 0.001

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

# Limit CPU threads to reduce system load.
torch.set_num_threads(2)


# ==================================================
# 2. DEVICE
# ==================================================

device = torch.device("cpu")

print("====================================")
print("       MCDnCNN TRAINING")
print("====================================")

print("Training device:", device)
print("CPU threads:", torch.get_num_threads())
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)


# ==================================================
# 3. LOAD TRAINING DATA
# ==================================================

print("\nLoading training dataset...")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {DATA_FILE}"
    )

with np.load(DATA_FILE) as data:
    X_array = data["X"].copy()
    Y_array = data["Y"].copy()

print("Input shape:", X_array.shape)
print("Target shape:", Y_array.shape)

# Convert arrays into PyTorch tensors.
X = torch.from_numpy(X_array).float()
Y = torch.from_numpy(Y_array).float()

del X_array, Y_array

dataset = TensorDataset(X, Y)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)

print("Total training patches:", len(dataset))
print("Batches per epoch:", len(loader))


# ==================================================
# 4. DEFINE MCDnCNN MODEL
# ==================================================

class MCDnCNN(nn.Module):

    def __init__(self):
        super().__init__()

        layers = []

        # Layer 1: Input channels = 5, output = 64
        layers.append(
            nn.Conv2d(
                5, 64,
                kernel_size=3,
                padding=1,
                bias=True
            )
        )

        layers.append(nn.ReLU(inplace=True))

        # Layers 2 to 9: Eight middle layers
        for _ in range(8):

            layers.append(
                nn.Conv2d(
                    64, 64,
                    kernel_size=3,
                    padding=1,
                    bias=False
                )
            )

            layers.append(nn.BatchNorm2d(64))
            layers.append(nn.ReLU(inplace=True))

        # Layer 10: Predict one noise residual channel
        layers.append(
            nn.Conv2d(
                64, 1,
                kernel_size=3,
                padding=1,
                bias=True
            )
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


model = MCDnCNN().to(device)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("\nMCDnCNN architecture created.")
print("Convolution layers: 10")
print("Input channels: 5")
print("Output channels: 1")
print("Filters: 64")
print("Kernel size: 3 x 3")
print("Total parameters:", f"{total_parameters:,}")


# ==================================================
# 5. LOSS, OPTIMIZER AND SCHEDULER
# ==================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer,
    gamma=(1e-4 / LEARNING_RATE) ** (1 / EPOCHS)
)


# ==================================================
# 6. RESUME TRAINING IF CHECKPOINT EXISTS
# ==================================================

loss_history = []
start_epoch = 0

if CHECKPOINT_PATH.exists():

    print("\nExisting checkpoint found.")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    start_epoch = checkpoint["epoch"]
    loss_history = checkpoint["loss_history"]

    print("Resuming after epoch:", start_epoch)

else:

    print("\nStarting new training session.")


# ==================================================
# 7. TRAINING LOOP
# ==================================================

print("\n========== TRAINING STARTED ==========")

for epoch in range(start_epoch, EPOCHS):

    model.train()

    running_loss = 0.0
    total_samples = 0

    for batch_number, (inputs, targets) in enumerate(
        loader, start=1
    ):

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Reset gradients.
        optimizer.zero_grad(set_to_none=True)

        # Predict noise residual.
        predicted_residual = model(inputs)

        # Calculate prediction error.
        loss = criterion(
            predicted_residual,
            targets
        )

        # Backpropagation.
        loss.backward()

        # Update model parameters.
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        total_samples += inputs.size(0)

        # Display progress.
        if batch_number % 100 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch_number}/{len(loader)}"
            )

    # Calculate average epoch loss.
    epoch_loss = running_loss / total_samples

    loss_history.append(epoch_loss)

    scheduler.step()

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {epoch_loss:.8f} "
        f"Learning Rate: {current_lr:.7f}"
    )

    # Save checkpoint after every completed epoch.
    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss_history": loss_history
        },
        CHECKPOINT_PATH
    )

    print("Checkpoint saved successfully.")

    # Save loss history.
    with open(CSV_PATH, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Epoch", "Training Loss"])

        for index, value in enumerate(
            loss_history, start=1
        ):
            writer.writerow([index, value])


# ==================================================
# 8. SAVE FINAL MODEL
# ==================================================

if len(loss_history) >= EPOCHS:

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "noise_percent": 5,
            "patch_size": 40,
            "input_channels": 5
        },
        MODEL_PATH
    )

    print("\nFinal trained model saved:")
    print(MODEL_PATH)


# ==================================================
# 9. SAVE TRAINING LOSS GRAPH
# ==================================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, len(loss_history) + 1),
    loss_history,
    marker="o"
)

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("MCDnCNN Training Loss - 5% Rician Noise")

plt.grid(True)
plt.tight_layout()

plt.savefig(LOSS_PATH, dpi=150)
plt.close()

print("\nLoss graph saved:", LOSS_PATH)
print("Training history saved:", CSV_PATH)

print("\n========== TRAINING FINISHED ==========")
