import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

TRAIN_MODE = True 

# 前処理を学習用とテスト用に分割する

# 1.Data Aug
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1), 
    transforms.RandomHorizontalFlip(p=0.5), # 50%の確率で左右反転
    transforms.RandomRotation(degrees=15),  # -15度〜15度の範囲でランダムに回転
    transforms.Resize((224, 224)), 
    transforms.ToTensor(),
])

# 2. 検証・テスト用
val_test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1), 
    transforms.Resize((224, 224)), 
    transforms.ToTensor(),
])

# データセットの読み込み
dataset_path = '2_MedicalImageClassification/Dataset' 

# それぞれ適切なtransformを適用する
train_dataset = ImageFolder(root=f'{dataset_path}/train', transform=train_transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

val_dataset = ImageFolder(root=f'{dataset_path}/val', transform=val_test_transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

test_dataset = ImageFolder(root=f'{dataset_path}/test', transform=val_test_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.fc = nn.Linear(32 * 56 * 56, 2) 

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        
        x = torch.flatten(x, 1) 
        x = self.fc(x)
        return x
    
# テストコード
model = SimpleCNN()

if TRAIN_MODE:
    print("学習モードで実行します...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # how many times 
    num_epochs = 10
    print("学習を開始します...")

    # learning loop
    for epoch in range(num_epochs):
        model.train() 
        running_loss = 0.0
        
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        epoch_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")

    print("学習が完了しました！")

    torch.save(model.state_dict(), 'simple_cnn_weights.pth')
    print("モデルの重みを 'simple_cnn_weights.pth' として保存しました。")
else:
    print("テストモードで実行します。学習済みモデルを読み込みます...")
    model.load_state_dict(torch.load('simple_cnn_weights.pth'))

model.eval() 

all_preds = []
all_labels = []
misclassified_info = [] 

with torch.no_grad(): 
    start_idx = 0 
    
    for images, labels in test_loader:
        outputs = model(images)
        _, preds = torch.max(outputs, 1) 
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        for i in range(len(labels)):
            if preds[i] != labels[i]:
                global_idx = start_idx + i
                file_path, _ = test_dataset.samples[global_idx]
                misclassified_info.append({
                    'path': file_path,
                    'true_label': labels[i].item(),
                    'predicted': preds[i].item()
                })
        start_idx += len(labels)

accuracy = np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
print(f"\nテストデータの認識率: {accuracy * 100:.2f}%")

cm = confusion_matrix(all_labels, all_preds)
print("\n混同行列:")
print(cm)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Tumor (0)', 'Tumor (1)'], 
            yticklabels=['No Tumor (0)', 'Tumor (1)'])
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.title('Confusion Matrix - SimpleCNN')
plt.savefig('confusion_matrix3.png')
print("混同行列の画像を 'confusion_matrix3.png' として保存しました。")

print(f"\n間違えた画像の総数: {len(misclassified_info)}枚")
print("間違えた画像のパス（最初の10枚を表示）:")
for info in misclassified_info[:10]:
    print(f"ファイル: {info['path']} | 正解: {info['true_label']} -> 予測: {info['predicted']}")