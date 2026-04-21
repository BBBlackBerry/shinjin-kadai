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

# 画像のサイズを統一し、テンソルに変換する基本の前処理
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1), 
    transforms.Resize((224, 224)), 
    transforms.ToTensor(),
])

# データセットの読み込み
dataset_path = '2_MedicalImageClassification/Dataset' 


train_dataset = ImageFolder(root=f'{dataset_path}/train', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

#あとで見つけるためfalsee
val_dataset = ImageFolder(root=f'{dataset_path}/val', transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

test_dataset = ImageFolder(root=f'{dataset_path}/test', transform=transform)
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


model = SimpleCNN()

if TRAIN_MODE:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # アプローチ1：エポック数を増やし、ベストモデルを監視する
    num_epochs = 20
    best_val_loss = float('inf') # 過去最低の検証Lossを記録する変数
    
    print("学習と検証を開始します...")

    for epoch in range(num_epochs):
        model.train() 
        train_loss = 0.0
        
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # 検証
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad(): # 検証時は勾配計算をオフ
            for images, labels in val_loader:
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # 正解率の計算
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = 100 * correct / total
        
        print(f"Epoch {epoch+1:2d}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.2f}%")

        # ベストモデルの自動保存

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            
            torch.save(model.state_dict(), 'best_simple_cnn_weights.pth')
            print("  => 最高性能を更新！ベストモデルを保存しました。")

    print("学習が完了しました！")

else:
    print("テストモードで実行します。学習済みベストモデルを読み込みます...")
    # 一番賢かった瞬間のモデルを読み込む
    model.load_state_dict(torch.load('best_simple_cnn_weights.pth'))


# 評価
print("\nテストデータでの評価を開始します...")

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
plt.savefig('confusion_matrix2.png')
print("混同行列の画像を 'confusion_matrix2.png' として保存しました。")

print(f"\n間違えた画像の総数: {len(misclassified_info)}枚")
print("間違えた画像のパス（最初の10枚を表示）:")
for info in misclassified_info[:10]:
    print(f"ファイル: {info['path']} | 正解: {info['true_label']} -> 予測: {info['predicted']}")