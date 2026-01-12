# train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import time

from config import Config
from dataset import NeuronDataset
from model import DBNN


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for batch_idx, batch_data in enumerate(loader):
        # 1. 搬运数据
        inputs = batch_data['inputs'].to(device)  # (B, N, T)
        target_reg = batch_data['target_reg'].to(device)  # (B, T, 1)
        gt_mask = batch_data['gt_spike_mask'].to(device)  # (B, T, 1) - 教师信号

        # 2. 前向传播 (Teacher Forcing Mode)
        # 传入 gt_mask，模型会强制在真实脉冲位置叠加复位电流
        preds = model(inputs, gt_spike_mask=gt_mask)  # (B, T, 1)

        # 3. 计算 Loss
        loss = criterion(preds, target_reg)

        # 4. 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch_data in loader:
            inputs = batch_data['inputs'].to(device)
            target_reg = batch_data['target_reg'].to(device)
            gt_mask = batch_data['gt_spike_mask'].to(device)

            # 验证阶段同样使用 Teacher Forcing 计算纯电压拟合误差
            preds = model(inputs, gt_spike_mask=gt_mask)

            loss = criterion(preds, target_reg)
            total_loss += loss.item()

    return total_loss / len(loader)


def main():
    # 0. 初始化配置与环境
    Config.mkdir_checkpoints()
    device = torch.device(Config.DEVICE)
    print(f"Start training on {device}...")

    # 1. 准备数据
    # num_workers > 0 时建议开启 pin_memory
    train_ds = NeuronDataset(split='train')
    val_ds = NeuronDataset(split='val')

    train_loader = DataLoader(
        train_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )

    # 动态获取突触数量 (从第一个样本)
    sample_synapses = train_ds[0]['inputs'].shape[0]
    print(f"Detected {sample_synapses} synapses.")

    # 2. 初始化模型
    model = DBNN(num_synapses=sample_synapses, dt=train_ds.dt).to(device)

    # 3. 优化器与损失
    # 论文原文引用 [32] 为 Backprop 经典论文，通常指代标准 SGD。
    # 为了保证收敛速度，这里加了 momentum，这在复现中是常规操作。
    optimizer = optim.SGD(model.parameters(), lr=Config.LEARNING_RATE, momentum=0.9)
    criterion = nn.MSELoss()

    # 4. 训练循环
    best_val_loss = float('inf')

    for epoch in range(Config.NUM_EPOCHS):
        start_time = time.time()

        # Train & Val
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)

        epoch_time = time.time() - start_time

        # 打印进度
        print(f"Epoch [{epoch + 1}/{Config.NUM_EPOCHS}] "
              f"Time: {epoch_time:.1f}s | "
              f"Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(Config.CHECKPOINT_DIR, Config.BEST_MODEL_NAME)
            torch.save(model.state_dict(), save_path)
            print(f"  >>> Best model saved at {save_path}")

    print("Training finished.")


if __name__ == "__main__":
    main()