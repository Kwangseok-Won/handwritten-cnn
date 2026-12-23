import torch
from datasets import load_dataset
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Get CPU or GPU device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")


# Download/load the dataset
data = load_dataset("louisraedisch/AlphaNum")
classes = data["train"].features["label"].names
print(f"Number of classes: {len(classes)}")


# Small adapter so a Hugging Face split works like a torchvision dataset
class CharacterDataset(Dataset):
    def __init__(self, split):
        self.data = split
        self.transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        image = item["image"].convert("L")
        image = self.transform(image)
        label = int(item["label"])
        return image, label


training_data = CharacterDataset(data["train"])
test_data = CharacterDataset(data["test"])


# Create data loaders
batch_size = 64

train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=batch_size)

for X, y in test_dataloader:
    print(f"Shape of X: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break


# A small CNN
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, len(classes)),
        )

    def forward(self, x):
        return self.cnn(x)


model = NeuralNetwork().to(device)
print(model)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)


def train(dataloader, model, loss_fn, optimizer):
    model.train()

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            print(f"loss: {loss.item():.4f}")


def test(dataloader, model, loss_fn):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)

            correct += (pred.argmax(1) == y).sum().item()
            total += y.size(0)

    accuracy = correct / total
    print(f"Test accuracy: {100 * accuracy:.1f}%")


# Train
epochs = 2

for epoch in range(epochs):
    print(f"Epoch {epoch + 1}\n----------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)

print("Done!")
