# debug_vis.py
import torch
import matplotlib.pyplot as plt
import numpy as np
from config import Config
from dataset import NeuronDataset
from model import DBNN


def plot_sample():
    device = torch.device(Config.DEVICE)

    # 1. 加载一个样本
    ds = NeuronDataset(split='val')  # 用验证集
    sample = ds[4]  # 取第一个有脉冲的样本

    inputs = sample['inputs'].unsqueeze(0).to(device)  # (1, N, T)
    target_raw = sample['target_raw'].numpy().flatten()
    target_reg = sample['target_reg'].numpy().flatten()

    # 2. 加载模型
    synapses = inputs.shape[1]
    model = DBNN(num_synapses=synapses, dt=ds.dt).to(device)

    ckpt_path = f"{Config.CHECKPOINT_DIR}/{Config.BEST_MODEL_NAME}"
    print(f"Loading {ckpt_path}...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # 3. 推理 (无 Teacher Forcing)
    with torch.no_grad():
        # 这里只看 Free Voltage，不加复位，看看这一层到底有没有学到东西
        pred_v_free = model(inputs, gt_spike_mask=None)
        pred_v = pred_v_free.cpu().numpy().flatten()

    # 4. 绘图
    plt.figure(figsize=(12, 6))

    # 画真实电压 (灰色背景)
    plt.plot(target_raw, color='gray', alpha=0.5, label='Ground Truth (Raw)')
    # 画钳制后的回归目标 (蓝色)
    plt.plot(target_reg, color='blue', alpha=0.6, linestyle='--', label='Target Reg (Clamped)')
    # 画模型预测 (红色)
    plt.plot(pred_v, color='red', linewidth=1.5, label='DBNN Prediction')

    plt.axhline(y=-50, color='k', linestyle=':', label='Threshold -50mV')

    plt.title(f"Diagnosis: Ground Truth vs Prediction\nVE on this sample might be low")
    plt.xlabel("Time (ms)")
    plt.ylabel("Membrane Potential (mV)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_path = "debug_plot.png"
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}. Please check it.")


if __name__ == "__main__":
    plot_sample()