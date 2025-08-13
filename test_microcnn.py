import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch import nn
from tqdm import tqdm
from MicroCNN import MicroCNN

# 路径（建议换成纯英文）
dataset_path = r"D:\学习\嵌入式招新\学习历程\code+dataset 1 part 4\splitted_dataset\test"
PATH = "best_microcnn.pt"

# 数据预处理（测试集不加随机增强）
transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 数据加载
testset = datasets.ImageFolder(root=dataset_path, transform=transform_test)
test_loader = DataLoader(testset, batch_size=32, shuffle=False)

# 加载模型
net = MicroCNN(num_classes=53)
net.load_state_dict(torch.load(PATH, map_location="cuda"))
net.to("cuda")
net.eval()

# 测试
correct = 0
total = 0
with torch.no_grad():
    test_iterator = tqdm(test_loader, desc="Testing")
    for images, labels in test_iterator:
        images, labels = images.to("cuda"), labels.to("cuda")
        outputs = net(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        test_iterator.set_postfix(accuracy=(correct / total))

print(f"Accuracy on test set: {100 * correct / total:.2f}%")
