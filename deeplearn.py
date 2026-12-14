import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms    
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)


train_path = r'D:\PROJECTS\NEU SURFACE DATASET\NEU-DET\train\images'
test_path = r'D:\PROJECTS\NEU SURFACE DATASET\NEU-DET\validation\images'


train_transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.RandomHorizontalFlip(p = 0.5),
    transforms.RandomVerticalFlip(p = 0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])
])

test_transform = transforms.Compose([
    transforms.Resize((200, 200)),
    # transforms.RandomHorizontalFlip(p = 0.5),
    # transforms.RandomVerticalFlip(p = 0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])
])

train_dataset = datasets.ImageFolder(root = train_path, transform = train_transform)
test_dataset = datasets.ImageFolder(root = test_path, transform = test_transform)

train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True)
test_loader = DataLoader(test_dataset, batch_size = 32, shuffle = False)

print('Classes:', train_dataset.classes)
print('Trained images:', len(train_dataset), '|', 'Test images:', len(test_dataset))


class steeldefect(nn.Module):
    def __init__(self, num_classes = 6):
        super(steeldefect, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels = 3, out_channels = 16, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2),


            nn.Conv2d(in_channels = 16, out_channels = 32, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2),


            nn.Conv2d(in_channels = 32, out_channels = 64, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*25*25, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, X):
        X = self.features(X)
        X = self.classifier(X)
        return X



model = steeldefect().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

epochs = 5

for epoch in range(epochs):
    model.train()
    train_loss = 0
    train_correct = 0

    for images, labels in train_loader:
        images, labels = images.to(device),labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        train_correct += (predicted == labels).sum().item()

    model.eval()
    test_loss = 0
    test_correct = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)

            test_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            test_correct += (predicted == labels).sum().item()


    train_acc = (train_correct / len(train_dataset)) * 100
    test_acc = (test_correct / len(test_dataset)) * 100
    print(f'Epoch [{epoch + 1} / {epochs}] | Train accuracy: {train_acc:.2f}% | Test accuracy: {test_acc:.2f}%')


torch.save(model.state_dict(), 'deeplearn.pth')
print('Steel defect Model trained')
