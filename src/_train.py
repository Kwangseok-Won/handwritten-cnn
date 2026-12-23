from pathlib import Path

import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Digits, uppercase letters, lowercase letters: 62 classes.
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
CHAR_TO_ID = {char: i for i, char in enumerate(CLASSES)}

BATCH_SIZE = 64
EPOCHS = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_label(label_id, label_names):
    """Convert the dataset's class ID to its character."""
    name = label_names[int(label_id)]

    # AlphaNum's labels are ASCII values represented as strings,
    # such as "48" for "0". Some class names may already be characters.
    if len(name) == 1:
        return name

    try:
        return chr(int(name))
    except ValueError:
        return None


class CharacterDataset(Dataset):
    def __init__(self, split, label_names):
        self.split = split
        self.label_names = label_names

        # Keep only alphanumeric examples; drop punctuation and "null".
        self.indices = []
        for i, label_id in enumerate(split["label"]):
            char = decode_label(label_id, label_names)
            if char in CHAR_TO_ID:
                self.indices.append(i)

        self.transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5,), std=(0.5,)),
            ]
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.split[self.indices[index]]
        char = decode_label(row["label"], self.label_names)

        image = row["image"].convert("L")
        image = self.transform(image)
        label = CHAR_TO_ID[char]

        return image, label


class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.layers(x)


def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            total_loss += loss_fn(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main():
    print(f"Using device: {device}")
    data = load_dataset("louisraedisch/AlphaNum")

    label_names = data["train"].features["label"].names

    train_data = CharacterDataset(data["train"], label_names)
    val_data = CharacterDataset(data["validation"], label_names)
    test_data = CharacterDataset(data["test"], label_names)

    print(
        f"Alphanumeric examples — "
        f"train: {len(train_data)}, "
        f"validation: {len(val_data)}, "
        f"test: {len(test_data)}"
    )

    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model = SmallCNN(num_classes=len(CLASSES)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    best_val_accuracy = 0.0
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()

        val_loss, val_accuracy = evaluate(model, val_loader, loss_fn)
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"validation loss: {val_loss:.4f} | "
            f"validation accuracy: {val_accuracy:.3f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), checkpoint_dir / "best_model.pt")

    model.load_state_dict(
        torch.load(checkpoint_dir / "best_model.pt", map_location=device)
    )
    test_loss, test_accuracy = evaluate(model, test_loader, loss_fn)
    print(f"Test loss: {test_loss:.4f} | test accuracy: {test_accuracy:.3f}")


if __name__ == "__main__":
    main()
