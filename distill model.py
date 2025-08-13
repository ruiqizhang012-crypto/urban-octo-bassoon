import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.AlexNet import alexnet  # 假设你已经在models.py中定义了这两个模型
from models.MicroCNN import MicroCNN # 假设你已经在models.py中定义了这两个模型
import os
import logging
from tqdm import tqdm
import torch.nn.functional as F

teacher_model_path = r'D:/学习/嵌入式招新/学习历程/code+dataset 1 part 4/tiny_cnn.pt'
student_model_path = r'D:/学习/嵌入式招新/学习历程/code+dataset 1 part 4/best_microcnn.pt'

# 配置日志
logging.basicConfig(filename='distill.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 定义图像转换
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    #transforms.RandomHorizontalFlip(),
    #transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # 将图像转换为Tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
])

train_dataset = datasets.ImageFolder(root=r'D:\学习\嵌入式招新\学习历程\code+dataset 1 part 4\splitted_dataset\train', transform=transform_train)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

testset = datasets.ImageFolder(root=r'D:\学习\嵌入式招新\学习历程\code+dataset 1 part 4\splitted_dataset\test', transform=transform_test)
test_loader = DataLoader(testset, batch_size=128, shuffle=False)

# 初始化模型
teacher_model = alexnet()
student_model = MicroCNN()

teacher_model.to('cuda')
# net.to('cuda')
PATH = teacher_model_path
if os.path.exists(PATH):
    logging.info("加载教师模型...")
    model_obj = torch.load(PATH, map_location='cuda')
    state_dict = model_obj.state_dict()
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    teacher_model.load_state_dict(new_state_dict)
else:
    logging.info("教师模型文件不存在，从头开始训练。")

    student_model.to('cuda')
    # 使用 nn.DataParallel 包装模型以在多个 GPU 上训练
    if torch.cuda.device_count() > 1:
        logging.info(f"使用 {torch.cuda.device_count()} 个 GPU 进行训练")
        teacher_model = nn.DataParallel(teacher_model)




student_model.to('cuda')
# net.to('cuda')
PATH = student_model_path
if os.path.exists(PATH):
    logging.info("加载学生模型...")
    state_dict = torch.load(PATH, map_location='cuda')
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    student_model.load_state_dict(new_state_dict)
else:
    logging.info("学生模型文件不存在，从头开始训练。")
    student_model.to('cuda')
    # 使用 nn.DataParallel 包装模型以在多个 GPU 上训练
    if torch.cuda.device_count() > 1:
        logging.info(f"使用 {torch.cuda.device_count()} 个 GPU 进行训练")
        student_model = nn.DataParallel(student_model)

# 冻结教师模型的参数
for param in teacher_model.parameters():
    param.requires_grad = False

teacher_model.to('cuda')
student_model.to('cuda')

# 蒸馏温度参数
temperature = 3.0

# 损失函数
def distillation_loss(output_student, output_teacher, temperature):
    # 1. 都先除以 T
    log_p_student = F.log_softmax(output_student / temperature, dim=1)
    p_teacher = F.softmax(output_teacher / temperature, dim=1)

    # 2. KL 散度 + 温度缩放
    loss = F.kl_div(log_p_student, p_teacher, reduction='batchmean') * (temperature ** 2)
    return loss
# 优化器
optimizer = optim.SGD(student_model.parameters(), lr=0.0005, momentum=0.9, weight_decay=0.005, nesterov=True)

# 训练过程
def train(model, loader, optimizer, device,epoch):
    model.train()
    total_loss = 0
    train_total = 0
    train_correct = 0
    for i, (inputs, labels) in tqdm(enumerate(loader), total=len(loader), desc='Train'):  # 正确调用tqdm
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs_teacher = teacher_model(inputs)
        outputs_student = model(inputs)
        _, predicted = torch.max(outputs_student.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item() # 计算测试集准确率
        

        loss = distillation_loss(outputs_student, outputs_teacher, temperature)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    train_accuracy = 100 * train_correct / train_total
    logging.info(f'[{epoch + 1}] Train Acc: {train_accuracy:.2f}%')

    return total_loss / len(loader)
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_model.to(device)
    student_model.to(device)
    num_epochs = 10
    for epoch in range(num_epochs):
        train_loss = train(student_model, train_loader, optimizer, device,epoch)
        print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}")