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

TRAIN_MODE = True # Trueなら学習から実行、Falseなら保存したモデルを読み込んでテストのみ

# 画像のサイズを統一し、テンソルに変換する基本の前処理
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1), 
    transforms.Resize((224, 224)), 
    transforms.ToTensor(),
])

# データセットの読み込み
dataset_path = '2_MedicalImageClassification/Dataset' 

#画像とファイルパスの対応関係を追跡するためにshuffle=Falseに設定している。学習の際はshuffle=Trueにすることが一般的

train_dataset = ImageFolder(root=f'{dataset_path}/train', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

val_dataset = ImageFolder(root=f'{dataset_path}/val', transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=True)

test_dataset = ImageFolder(root=f'{dataset_path}/test', transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 入力チャンネル(RGBなら3, グレーなら1), 出力チャンネル, カーネルサイズ
        #kernel_size  Size of the convolving kernel
        #padding all four sides of the input
        
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.fc = nn.Linear(32 * 56 * 56, 2) # 32チャンネル、56x56の特徴マップから2クラスへ

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        
        # # x.shape で[バッチサイズ, 32, 56, 56]
        # バッチサイズ(インデックス0)の次元は残し、インデックス1以降を1列に潰す
        x = torch.flatten(x, 1) 
        
        # 全結合層に通して予測値を出力
        x = self.fc(x)
        return x
    
"""
pytorchの学習ループの基本的な流れ

勾配のリセット (zero_grad)：前回の計算結果を掃除する。
順伝播 (forward)：画像を入力し、腫瘍の有無（0か1）を予測する。
損失計算 (loss)：予測と実際の正解ラベルとの「ズレ（Loss）」を計算する。
逆伝播 (backward)：ズレの原因がネットワークのどこにあるかを計算する。
パラメータ更新 (step)：ズレが小さくなるように、モデル内の数値を微調整する。
"""

# テストコード
model = SimpleCNN()

if TRAIN_MODE:
    print("学習モードで実行します...")
    #学習のための設定
    # 損失関数（正解とのズレを測る）
    criterion = nn.CrossEntropyLoss()

    # 最適化手法（ズレをどう修正していくかのアルゴリズム）
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # how many times 
    num_epochs = 10
    print("学習を開始します...")

    # learning loop
    for epoch in range(num_epochs):
        model.train() 
        running_loss = 0.0
        
        # train_loaderからバッチサイズ(32枚)ごとに画像と正解ラベルを取り出す
        for images, labels in train_loader:
            
            # 1. 勾配をゼロにリセット
            optimizer.zero_grad()
            
            # 2. 予測（順伝播）
            outputs = model(images)
            
            # 3. loss
            loss = criterion(outputs, labels)
            
            # 4. 誤差逆伝播
            loss.backward()
            
            # 5. パラメータの更新
            optimizer.step()
            
            running_loss += loss.item()
            
        # 1エポック終わるごとに平均Lossを表示
        epoch_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")

    print("学習が完了しました！")

    # 学習したモデルのパラメータ（重み）をファイルに保存する
    torch.save(model.state_dict(), 'simple_cnn_weights.pth')
    print("モデルの重みを 'simple_cnn_weights.pth' として保存しました。")
else:
    print("テストモードで実行します。学習済みモデルを読み込みます...")
    model.load_state_dict(torch.load('simple_cnn_weights.pth'))


# 評価
model.eval() 

all_preds = []
all_labels = []
misclassified_info = [] # 間違えた画像の情報を保存するリスト

# 評価時は勾配計算をしない
with torch.no_grad(): 
    start_idx = 0 # データセット内の絶対インデックスを追跡
    
    for images, labels in test_loader:
        outputs = model(images)
        # 予測確率が最も高いクラス(0 or 1)を取得
        _, preds = torch.max(outputs, 1) 
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # 間違えた画像を特定する処理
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

# 1. Accuracy
accuracy = np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
print(f"\nテストデータの認識率: {accuracy * 100:.2f}%")

# 2. 
cm = confusion_matrix(all_labels, all_preds)
print("\n混同行列:")
print(cm)

# 混同行列
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Tumor (0)', 'Tumor (1)'], 
            yticklabels=['No Tumor (0)', 'Tumor (1)'])
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.title('Confusion Matrix - SimpleCNN')
plt.savefig('confusion_matrix.png')
print("混同行列の画像を 'confusion_matrix.png' として保存しました。")

# 3. 間違えた画像のリスト
print(f"\n間違えた画像の総数: {len(misclassified_info)}枚")
print("間違えた画像のパス（最初の10枚を表示）:")
for info in misclassified_info[:10]:
    print(f"ファイル: {info['path']} | 正解: {info['true_label']} -> 予測: {info['predicted']}")