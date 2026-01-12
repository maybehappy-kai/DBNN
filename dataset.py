# dataset.py

import torch
import h5py
import numpy as np
from torch.utils.data import Dataset
from scipy.signal import find_peaks
from config import Config


class NeuronDataset(Dataset):
    def __init__(self, split='train'):
        """
        Args:
            split (str): 'train', 'val', or 'test'
        """
        self.h5_path = Config.DATA_PATH
        self.split = split
        self.h5_file = None  # 句柄延迟初始化

        # 预读取元数据 (Metadata)
        # 注意：这里只读取一次用于确定长度和基本信息，不持久持有文件句柄
        with h5py.File(self.h5_path, 'r') as f:
            # 校验 split 是否存在
            if split not in f['dataset']:
                raise ValueError(f"Split '{split}' not found in {self.h5_path}")

            # 读取样本总量
            # Shape: (Sample_Count, Time_Steps, Num_Synapses)
            self.length = f['dataset'][split]['inputs'].shape[0]

            # 读取时间步长 (dt)
            self.dt = f.attrs.get('dt', 1.0)  # 默认为1.0ms

            # 读取突触类型 (E=1, I=-1)
            # Shape: (Num_Synapses,)
            if 'static_info' in f and 'synapse_types' in f['static_info']:
                self.synapse_types = f['static_info']['synapse_types'][:]
            else:
                # 如果没有，默认为全部兴奋性或不做处理，这里留空后续处理
                self.synapse_types = None

    def __len__(self):
        return self.length

    def _ensure_file_open(self):
        """确保当前进程已打开 HDF5 文件"""
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, 'r')

    def _detect_gt_spikes(self, voltage_trace):
        """
        根据用户定义的规则提取真实脉冲时刻 (Ground Truth Spikes)
        规则: 局部最大值 且 峰值 > -25mV
        """
        # voltage_trace shape: (Time_Steps,)
        # find_peaks 返回的是索引 (indices)
        peaks, _ = find_peaks(
            voltage_trace,
            height=Config.V_GT_SPIKE_THRESH,
            distance=Config.T_REFRACTORY / self.dt  # 最小间隔对应的步数
        )
        return peaks

    def __getitem__(self, idx):
        self._ensure_file_open()

        # 1. 读取输入 (Inputs)
        # 原始 Shape: (Time_Steps, Num_Synapses) -> 转置为 (Num_Synapses, Time_Steps) 以适配 Conv1d
        # dtype: uint8 -> float32
        inputs_raw = self.h5_file['dataset'][self.split]['inputs'][idx]
        inputs_tensor = torch.from_numpy(inputs_raw.transpose(1, 0)).float()

        # 2. 读取原始目标电压 (Raw Targets)
        # Shape: (Time_Steps, 1) -> Flatten to (Time_Steps,)
        target_raw = self.h5_file['dataset'][self.split]['targets'][idx]
        target_np = target_raw.flatten()  # 保持 numpy 用于 find_peaks

        # 3. 生成回归目标 (Regression Target)
        # 逻辑: 硬钳制在 -40mV，消除动作电位非线性
        target_reg_np = np.minimum(target_np, Config.V_REG_CLAMP)
        target_reg_tensor = torch.from_numpy(target_reg_np).float().unsqueeze(-1)  # (Time, 1)

        # 4. 生成教师信号 (Teacher Spike Mask)
        # 逻辑: 找到脉冲时刻，生成与 Time_Steps 等长的 0/1 掩码
        gt_spike_indices = self._detect_gt_spikes(target_np)

        spike_mask = torch.zeros(target_np.shape[0], 1)
        if len(gt_spike_indices) > 0:
            # 将 numpy 索引转为 tensor 索引
            spike_mask[gt_spike_indices, 0] = 1.0

        # 返回字典，方便扩展
        return {
            'inputs': inputs_tensor,  # (Synapses, Time)
            'target_reg': target_reg_tensor,  # (Time, 1) - 用于 MSE Loss
            'gt_spike_mask': spike_mask,  # (Time, 1) - 用于 Teacher Forcing
            'target_raw': torch.from_numpy(target_np).float().unsqueeze(-1)  # (Time, 1) - 用于后续绘图或分析(可选)
        }

    def __del__(self):
        """析构时关闭文件句柄"""
        if self.h5_file is not None:
            self.h5_file.close()


# 简单测试代码
if __name__ == "__main__":
    # 假设你已经有了 data/L5PC.h5，否则这里会报错
    try:
        ds = NeuronDataset(split='train')
        sample = ds[0]
        print(f"Dataset Length: {len(ds)}")
        print(f"Inputs Shape: {sample['inputs'].shape} (Synapses, Time)")
        print(f"Target Reg Shape: {sample['target_reg'].shape} (Time, 1)")
        print(f"GT Spike Mask Sum: {sample['gt_spike_mask'].sum()} (Spike Count)")
    except Exception as e:
        print(f"Dataset test skipped or failed: {e}")