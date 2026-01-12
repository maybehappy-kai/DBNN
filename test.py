# test.py

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from dataset import NeuronDataset
from model import DBNN


def calculate_ve(pred_v, target_v):
    """
    计算方差解释率 (Variance Explained)
    VE = 1 - Var(Error) / Var(Data)
    """
    # 展平计算
    y_true = target_v.cpu().numpy().flatten()
    y_pred = pred_v.cpu().numpy().flatten()

    # 避免除以零
    var_true = np.var(y_true)
    if var_true < 1e-6:
        return 0.0

    mse = np.mean((y_true - y_pred) ** 2)
    ve = 1 - (mse / var_true)
    return ve


def match_spikes(pred_indices, gt_indices, tolerance_steps):
    """
    计算 TP, False Positives (用于 Precision), False Negatives (用于 Recall)
    基于容错窗口匹配
    """
    # 1. 计算 Precision 相关的 TP
    # 对于每个预测脉冲，如果窗口内有真实脉冲，则算命中
    tp_for_prec = 0
    for p in pred_indices:
        # 检查 [p - tol, p + tol] 范围内是否有 gt
        # 使用 searchsorted 快速查找
        left = p - tolerance_steps
        right = p + tolerance_steps

        # 在 gt 中查找插入位置
        idx = np.searchsorted(gt_indices, left)
        if idx < len(gt_indices) and gt_indices[idx] <= right:
            tp_for_prec += 1

    # 2. 计算 Recall 相关的 Hit
    # 对于每个真实脉冲，如果窗口内有预测脉冲，则算被召回
    hit_for_rec = 0
    for g in gt_indices:
        left = g - tolerance_steps
        right = g + tolerance_steps

        idx = np.searchsorted(pred_indices, left)
        if idx < len(pred_indices) and pred_indices[idx] <= right:
            hit_for_rec += 1

    return tp_for_prec, hit_for_rec


@torch.no_grad()
def infer_voltage_and_spikes(model, inputs, threshold, device):
    """
    自回归推理核心逻辑
    Returns:
        final_voltage: (B, T, 1)
        spike_indices_list: list of np.array, 这里的每个 array 存储该样本的脉冲时刻索引
    """
    B, N, T = inputs.shape

    # 1. 获取自由膜电位 (无复位) - 并行计算
    # (B, T, 1)
    v_free = model(inputs, gt_spike_mask=None)

    # 2. 获取复位核
    # (1, 1, K) -> (K,)
    reset_kernel = model._get_reset_kernel().view(-1)
    kernel_len = reset_kernel.shape[0]

    # 准备输出容器 (Clone 一份用于叠加复位)
    v_final = v_free.clone()

    # 记录脉冲时刻 (List of lists)
    all_spikes = [[] for _ in range(B)]

    # 记录每个样本上一次脉冲的时间 (用于不应期)
    last_spike_time = np.full(B, -99999)
    refractory_steps = int(Config.T_REFRACTORY / model.dt)

    # 3. 时间步循环 (这是必要的，因为复位依赖于之前的脉冲)
    # 优化: 尽量在 Batch 维度并行操作
    # 为了速度，这里我们逐时间步扫描，但只在检测到脉冲时执行 Tensor 加法

    # 注意: v_final 在循环中会被修改 (叠加复位)
    # 我们需要在 CPU/GPU 之间权衡。
    # 由于逻辑包含条件判断，且 step 依赖，我们在 GPU 上直接操作 Tensor 比较方便

    # 预先获取数据到 Loop 中
    # 为了避免每次索引的开销，我们可以不做复杂的向量化，
    # 而是简单地遍历时间步。对于 6000 步，GPU 上循环稍微慢点但可接受。

    # 更好的策略：检测阈值穿越 -> mask -> 叠加
    for t in range(1, T):  # 从 1 开始以便比较 t-1
        # 获取当前电压 (可能已被之前的复位修改)
        v_curr = v_final[:, t, 0]  # (B,)
        v_prev = v_final[:, t - 1, 0]  # (B,)

        # 判定条件:
        # 1. 上穿阈值 (v_t >= th and v_t-1 < th)
        # 2. 不在不应期

        # 这是一个 bool tensor (B,)
        is_crossing = (v_curr >= threshold) & (v_prev < threshold)

        # 检查不应期 (CPU numpy 操作比较快，因为需要索引)
        # 这里为了保持 tensor流，我们可以维护一个 tensor last_spike
        # 但为了实现简单，且 B 通常不大 (128)，我们把 crossing 转为 indices 处理

        crossing_indices = torch.nonzero(is_crossing).squeeze(1)  # tensor indices

        if len(crossing_indices) > 0:
            for b in crossing_indices:
                b = b.item()
                if t - last_spike_time[b] > refractory_steps:
                    # 确认发放脉冲
                    last_spike_time[b] = t
                    all_spikes[b].append(t)

                    # 叠加复位核
                    # 范围: [t, t + kernel_len]
                    end_t = min(t + kernel_len, T)
                    valid_len = end_t - t

                    # In-place add
                    v_final[b, t:end_t, 0] += reset_kernel[:valid_len]

    return v_final, all_spikes


def evaluate_dataset(model, loader, threshold, device):
    """
    在整个数据集上评估
    """
    model.eval()

    ve_list = []
    total_tp_prec = 0  # 分子: 命中的预测脉冲
    total_pred = 0  # 分母: 总预测脉冲

    total_hit_rec = 0  # 分子: 被召回的真脉冲
    total_gt = 0  # 分母: 总真脉冲

    tolerance_steps = int(Config.T_TOLERANCE / loader.dataset.dt)

    with torch.no_grad():
        for batch in loader:
            inputs = batch['inputs'].to(device)
            target_reg = batch['target_reg'].to(device)  # 用于 VE
            gt_mask = batch['gt_spike_mask']  # 用于 F1 (保持 CPU 或 GPU 均可，这里我们需要 indices)

            # 1. 推理
            pred_v, pred_spikes_list = infer_voltage_and_spikes(model, inputs, threshold, device)

            # 2. 计算 VE (基于 target_reg 和 预测电压)
            # 注意: 预测电压在脉冲时刻可能很高或被复位，
            # 这里的 target_reg 是钳制在 -40 的。
            # 为了公平对比，我们也可以把 pred_v 钳制一下再算 VE
            pred_v_clamped = torch.clamp(pred_v, max=Config.V_REG_CLAMP)
            batch_ve = calculate_ve(pred_v_clamped, target_reg)
            ve_list.append(batch_ve)

            # 3. 计算 Pre/Rec
            # 需要把 gt_mask 转为 indices list
            batch_size = inputs.shape[0]
            for i in range(batch_size):
                # 提取当前样本的 GT 索引
                gt_indices = torch.nonzero(gt_mask[i]).flatten().cpu().numpy()
                pred_indices = np.array(pred_spikes_list[i])

                # 统计
                tp, hit = match_spikes(pred_indices, gt_indices, tolerance_steps)

                total_tp_prec += tp
                total_pred += len(pred_indices)

                total_hit_rec += hit
                total_gt += len(gt_indices)

    # 汇总指标
    avg_ve = np.mean(ve_list)

    precision = total_tp_prec / total_pred if total_pred > 0 else 0.0
    recall = total_hit_rec / total_gt if total_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        'VE': avg_ve,
        'Precision': precision,
        'Recall': recall,
        'F1': f1
    }


def main():
    device = torch.device(Config.DEVICE)
    print(f"Running Inference on {device}...")

    # 1. 加载数据
    val_ds = NeuronDataset(split='val')
    test_ds = NeuronDataset(split='test')

    val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    # 2. 加载模型
    synapses = val_ds[0]['inputs'].shape[0]
    model = DBNN(num_synapses=synapses, dt=val_ds.dt).to(device)

    ckpt_path = f"{Config.CHECKPOINT_DIR}/{Config.BEST_MODEL_NAME}"
    print(f"Loading weights from {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    # 3. 搜索最佳阈值 (在 Validation Set 上)
    print("\n>>> Searching for best threshold on VALIDATION set...")
    best_f1 = -1.0
    best_thresh = Config.V_PRED_DEFAULT_THRESH

    # 生成搜索区间: -50 到 -40，步长 0.1
    thresholds = np.arange(Config.SEARCH_START, Config.SEARCH_END + 0.01, Config.SEARCH_STEP)

    for th in tqdm(thresholds):
        metrics = evaluate_dataset(model, val_loader, threshold=th, device=device)
        if metrics['F1'] > best_f1:
            best_f1 = metrics['F1']
            best_thresh = th

    print(f"\nBest Threshold found: {best_thresh:.2f} mV (Val F1: {best_f1:.4f})")

    # 4. 最终测试 (在 Test Set 上使用最佳阈值)
    print(f"\n>>> Running Final Evaluation on TEST set with threshold {best_thresh:.2f} mV...")
    final_metrics = evaluate_dataset(model, test_loader, threshold=best_thresh, device=device)

    print("\n" + "=" * 30)
    print("FINAL RESULTS")
    print("=" * 30)
    print(f"Variance Explained (Sub-threshold): {final_metrics['VE']:.4f}")
    print(f"Spike Prediction Precision:         {final_metrics['Precision']:.4f}")
    print(f"Spike Prediction Recall:            {final_metrics['Recall']:.4f}")
    print(f"Spike Prediction F1-Score:          {final_metrics['F1']:.4f}")
    print("=" * 30)


if __name__ == "__main__":
    main()