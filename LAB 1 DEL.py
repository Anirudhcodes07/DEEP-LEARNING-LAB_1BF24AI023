import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset
from huggingface_hub import DatasetCard, ModelCard, model_info
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

print("Device:", device)

raw = load_dataset("uoft-cs/cifar10")
print(raw)
print(raw["train"].features)

class_names = raw["train"].features["label"].names
image_col = "img" if "img" in raw["train"].column_names else "image"

try:
    dataset_card = DatasetCard.load("uoft-cs/cifar10")
    print("Dataset License:", dataset_card.data.license)
    print("Dataset Tasks:", dataset_card.data.task_categories)
    print(dataset_card.text[:800])

    info = model_info("microsoft/resnet-18")
    print("Model:", info.id)
    print("Task:", info.pipeline_tag)
    print("Library:", info.library_name)

    model_card = ModelCard.load("microsoft/resnet-18")
    print(model_card.text[:800])

except Exception as e:
    print("Hub documentation not available:", e)


def conv2d(x, kernel, stride=1, padding=0):
    x = np.pad(x, padding)
    kh, kw = kernel.shape

    oh = (x.shape[0] - kh) // stride + 1
    ow = (x.shape[1] - kw) // stride + 1

    output = np.zeros((oh, ow), dtype=np.float32)

    for i in range(oh):
        for j in range(ow):
            region = x[
                i * stride:i * stride + kh,
                j * stride:j * stride + kw
            ]
            output[i, j] = np.sum(region * kernel)

    return output


def maxpool(x, size=2, stride=2):
    oh = (x.shape[0] - size) // stride + 1
    ow = (x.shape[1] - size) // stride + 1

    output = np.zeros((oh, ow), dtype=np.float32)

    for i in range(oh):
        for j in range(ow):
            region = x[
                i * stride:i * stride + size,
                j * stride:j * stride + size
            ]
            output[i, j] = np.max(region)

    return output


X = np.array([
    [1, 2, 3, 0, 1, 2],
    [4, 5, 6, 1, 0, 3],
    [7, 8, 9, 2, 1, 0],
    [1, 0, 1, 5, 4, 3],
    [2, 1, 0, 6, 5, 4],
    [3, 2, 1, 7, 6, 5]
], dtype=np.float32)

K = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
], dtype=np.float32)

conv_out = conv2d(X, K)
pool_out = maxpool(conv_out)

print("Convolution Output:\n", conv_out)
print("Max-Pooling Output:\n", pool_out)

xt = torch.tensor(X)[None, None]
kt = torch.tensor(K)[None, None]

ref_conv = F.conv2d(xt, kt)
ref_pool = F.max_pool2d(ref_conv, 2)

print(
    "Convolution matches PyTorch:",
    np.allclose(conv_out, ref_conv[0, 0].numpy())
)

print(
    "Max-Pooling matches PyTorch:",
    np.allclose(pool_out, ref_pool[0, 0].numpy())
)


N = 32
img = np.random.rand(N, N).astype(np.float32)

print(f"\n{'K':>2} {'S':>2} {'P':>2} | Predicted | NumPy | PyTorch | Match")

for k, s, p in [
    (3, 1, 0),
    (3, 1, 1),
    (5, 1, 2),
    (3, 2, 1),
    (7, 1, 0),
    (7, 2, 3)
]:
    predicted = (N + 2 * p - k) // s + 1

    kernel = np.ones((k, k), dtype=np.float32)

    numpy_size = conv2d(img, kernel, s, p).shape[0]

    layer = nn.Conv2d(1, 1, k, s, p)

    pytorch_size = layer(
        torch.randn(1, 1, N, N)
    ).shape[-1]

    match = predicted == numpy_size == pytorch_size

    print(
        f"{k:>2} {s:>2} {p:>2} | "
        f"{predicted:>9} | {numpy_size:>5} | "
        f"{pytorch_size:>7} | {match}"
    )

print(
    "Kernel size: Larger kernels cover a larger area and usually reduce output size.\n"
    "Stride: Larger strides reduce output size.\n"
    "Padding: Adding zeros around the border can preserve spatial dimensions."
)


def to_tensors(dataset):
    images = np.stack([
        np.array(image.convert("RGB"), dtype=np.float32)
        for image in dataset[image_col]
    ]) / 255.0

    images = (images - 0.5) / 0.5

    images = torch.from_numpy(images).permute(
        0, 3, 1, 2
    ).contiguous()

    labels = torch.tensor(
        dataset["label"],
        dtype=torch.long
    )

    return TensorDataset(images, labels)


train_data = to_tensors(
    raw["train"].select(range(10000))
)

val_data = to_tensors(
    raw["train"].select(range(10000, 12000))
)

test_data = to_tensors(
    raw["test"].select(range(2000))
)

print("Image Tensor Shape:", tuple(train_data[0][0].shape))
print(
    "Dataset Sizes:",
    len(train_data),
    len(val_data),
    len(test_data)
)

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=64
)

test_loader = DataLoader(
    test_data,
    batch_size=64
)


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )


model = nn.Sequential(
    block(3, 32),
    block(32, 64),
    block(64, 128),
    nn.Flatten(),
    nn.Linear(128 * 4 * 4, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 10)
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


def run_epoch(loader, training=False):
    model.train(training)

    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * len(labels)

            correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            total += len(labels)

    return loss_sum / total, 100.0 * correct / total


epochs = 10

history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": []
}

for epoch in range(1, epochs + 1):
    train_loss, train_acc = run_epoch(
        train_loader,
        training=True
    )

    val_loss, val_acc = run_epoch(val_loader)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    print(
        f"Epoch {epoch:02d}/{epochs} | "
        f"Train Loss: {train_loss:.4f}, "
        f"Accuracy: {train_acc:.2f}% | "
        f"Validation Loss: {val_loss:.4f}, "
        f"Accuracy: {val_acc:.2f}%"
    )


test_loss, test_acc = run_epoch(test_loader)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.2f}%")


fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(
    history["train_loss"],
    label="Training"
)

axes[0].plot(
    history["val_loss"],
    label="Validation"
)

axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    history["train_acc"],
    label="Training"
)

axes[1].plot(
    history["val_acc"],
    label="Validation"
)

axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("learning_curves.png")
plt.show()


model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))

        all_predictions.extend(
            outputs.argmax(1).cpu().numpy()
        )

        all_labels.extend(labels.numpy())

predictions = np.array(all_predictions)
labels = np.array(all_labels)


fig, ax = plt.subplots(figsize=(9, 8))

ConfusionMatrixDisplay.from_predictions(
    labels,
    predictions,
    display_labels=class_names,
    xticks_rotation=45,
    cmap="Blues",
    ax=ax
)

plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

print(
    classification_report(
        labels,
        predictions,
        target_names=class_names,
        zero_division=0
    )
)


images = test_data.tensors[0][:12]
true_labels = test_data.tensors[1][:12]

with torch.no_grad():
    predicted_labels = model(
        images.to(device)
    ).argmax(1).cpu()

plt.figure(figsize=(12, 7))

for i in range(12):
    plt.subplot(3, 4, i + 1)

    image = (
        images[i] * 0.5 + 0.5
    ).permute(1, 2, 0).numpy()

    plt.imshow(image)

    correct = (
        predicted_labels[i].item()
        == true_labels[i].item()
    )

    plt.title(
        f"True: {class_names[true_labels[i]]}\n"
        f"Pred: {class_names[predicted_labels[i]]}",
        color="green" if correct else "red",
        fontsize=9
    )

    plt.axis("off")

plt.tight_layout()
plt.savefig("example_predictions.png")
plt.show()

torch.save(
    model.state_dict(),
    "basic_cnn_cifar10.pth"
)

print("Model saved successfully.")