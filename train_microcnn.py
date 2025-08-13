import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from MicroCNN import MicroCNN  # 确保这个 py 文件和 MicroCNN.py 同级目录

# 超参数设置
batch_size = 32
num_epochs = 40
learning_rate = 0.001
num_classes = 53  # 改成你数据集的类别数

# 选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)

# 数据增强和预处理
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),     # 轻微随机裁剪到224
    transforms.RandomHorizontalFlip(p=0.5),                  # 50% 概率水平翻转
    transforms.RandomRotation(12),                           # 轻微旋转
    transforms.ColorJitter(                                   # 微调颜色亮度、对比度、饱和度
        brightness=0.08, 
        contrast=0.08, 
        saturation=0.08
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 验证集和测试集保持简单，不做增强
transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
# 加载数据集
train_dataset = datasets.ImageFolder(root=r'D:\学习\嵌入式招新\学习历程\code+dataset 1 part 4\splitted_dataset\train', transform=transform_train)
val_dataset = datasets.ImageFolder(root=r'D:\学习\嵌入式招新\学习历程\code+dataset 1 part 4\splitted_dataset\val', transform=transform_val)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# 初始化模型
model = MicroCNN(num_classes=num_classes).to(device)

# 损失函数 & 优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 训练循环
best_acc = 0.0
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in tqdm(train_loader, desc=f"训练 Epoch {epoch+1}/{num_epochs}"):
        images, labels = images.to(device), labels.to(device)

        # 正向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {avg_loss:.4f}")

    # 验证
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"Validation Accuracy: {acc:.2f}%")

    # 保存最佳模型
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "best_microcnn.pt")
        print("📦 最佳模型已保存！")

print("训练结束。最高准确率：", best_acc)
