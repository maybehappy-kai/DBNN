# model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import Config


class DBNN(nn.Module):
    def __init__(self, num_synapses, dt=1.0):
        super(DBNN, self).__init__()
        self.num_synapses = num_synapses
        self.dt = dt

        # ================================
        # 1. 突触滤波层参数 (Synaptic Filter Layer)
        # ================================
        # 使用 log 确保时间常数为正数
        # kernel 公式: w * (1 - exp(-t/tau_r)) * exp(-t/tau_d)

        # tau_r: 上升时间常数，初始化为 Config 建议值 (5ms)
        self.log_tau_r = nn.Parameter(
            torch.log(torch.ones(num_synapses) * Config.TAU_R_INIT)
        )

        # tau_d: 衰减时间常数，初始化为稍大的值 (例如 20ms)
        self.log_tau_d = nn.Parameter(
            torch.log(torch.ones(num_synapses) * Config.TAU_D_INIT)
        )

        # w: 突触权重 (PSP幅度)
        self.w = nn.Parameter(torch.randn(num_synapses) * 0.1)

        # 卷积核长度：为了覆盖 PSP 的拖尾，我们需要一个足够长的窗口
        # 假设 200ms 足够覆盖大多数 PSP 的衰减 (20ms * 5 ~ 100ms)
        self.kernel_size = int(200 / dt)

        # ================================
        # 2. 树突整合层参数 (Dendritic Integration Layer)
        # ================================
        # 双线性项系数矩阵 A (只用下三角)
        # Shape: (N, N)
        self.bilinear_weights = nn.Parameter(torch.randn(num_synapses, num_synapses) * 0.01)

        # 静态偏置 v0
        self.v0 = nn.Parameter(torch.tensor(-65.0))  # 初始设为静息电位附近

        # ================================
        # 3. 复位机制参数 (Reset Mechanism)
        # ================================
        # 复位电流形式: -w_reset * exp(-t/tau_reset)
        self.reset_w = nn.Parameter(torch.tensor(10.0))  # 复位幅度
        self.log_tau_reset = nn.Parameter(torch.log(torch.tensor(Config.T_RESET_WINDOW)))

    def _get_synaptic_kernels(self):
        """
        根据当前 tau_r, tau_d, w 动态生成双指数卷积核
        Returns: (N, 1, Kernel_Size)
        """
        # 确保 tau > 0
        tau_r = torch.exp(self.log_tau_r).view(-1, 1, 1)
        tau_d = torch.exp(self.log_tau_d).view(-1, 1, 1)
        w = self.w.view(-1, 1, 1)

        # 时间轴 t: [0, dt, 2*dt, ...]
        t = torch.arange(self.kernel_size, device=self.w.device).float() * self.dt
        t = t.view(1, 1, -1)

        # 论文公式 (1): w * (1 - e^{-t/tau_r}) * e^{-t/tau_d}
        # = w * (e^{-t/tau_d} - e^{-t(1/tau_d + 1/tau_r)})
        k = w * (torch.exp(-t / tau_d) - torch.exp(-t * (1 / tau_d + 1 / tau_r)))

        return k

    def _get_reset_kernel(self):
        """
        生成复位电流的卷积核
        Returns: (1, 1, Kernel_Size)
        """
        tau_reset = torch.exp(self.log_tau_reset)
        t = torch.arange(self.kernel_size, device=self.w.device).float() * self.dt
        t = t.view(1, 1, -1)

        # 复位电流通常是负的，叠加在膜电位上
        k_reset = -torch.abs(self.reset_w) * torch.exp(-t / tau_reset)
        return k_reset

    def forward(self, inputs, gt_spike_mask=None):
        """
        Args:
            inputs: (Batch, Synapses, Time)
            gt_spike_mask: (Batch, Time, 1) or None. 
                           如果提供，则执行 Teacher Forcing (用于训练)。
                           如果不提供，则仅返回自由膜电位 (用于推理时的自回归)。
        """
        batch_size, num_synapses, seq_len = inputs.shape

        # ---------------------------
        # Step 1: 突触滤波 (Layer 1)
        # ---------------------------
        kernels = self._get_synaptic_kernels()  # (N, 1, K)

        # 使用 groups=N 实现 Depthwise Conv，即每个突触通过自己的核
        # padding 设为 kernel_size-1 保证因果性 (Causal Convolution)
        # 输出截取前 seq_len 长度
        v_dend = F.conv1d(
            inputs,
            kernels,
            padding=self.kernel_size - 1,
            groups=num_synapses
        )[:, :, :seq_len]  # (Batch, N, Time)

        # ---------------------------
        # Step 2: 树突整合 (Layer 2)
        # ---------------------------
        # 2.1 线性项 (Linear Sum)
        # v_linear = sum(v_i)
        v_linear = torch.sum(v_dend, dim=1, keepdim=True).transpose(1, 2)  # (Batch, Time, 1)

        # 2.2 双线性项 (Bilinear / Quadratic)
        # 公式: sum_{j} sum_{k<j} a_{jk} * v_j * v_k
        # 强制下三角掩码 (不包含对角线 k=j)
        mask = torch.tril(torch.ones_like(self.bilinear_weights), diagonal=-1)
        A_masked = self.bilinear_weights * mask

        # 高效计算: Z = (V^T @ A @ V) 的对角线部分
        # 这里的 V 是 (Batch, Time, Synapse)
        V_T = v_dend.transpose(1, 2)  # (Batch, Time, N)

        # 1. 先计算 A @ V (对每个时刻 t) -> Shape (Batch, Time, N)
        #    利用 Linear 层的逻辑: x @ A.T
        processed_V = F.linear(V_T, A_masked)

        # 2. 再计算 v_j * (sum a_jk v_k)
        #    Element-wise 乘法后求和
        v_quad = torch.sum(V_T * processed_V, dim=2, keepdim=True)  # (Batch, Time, 1)

        # 2.3 自由膜电位 (Free Membrane Potential)
        v_soma_free = v_linear + v_quad + self.v0

        # ---------------------------
        # Step 3: 复位机制 (Reset)
        # ---------------------------
        if gt_spike_mask is not None:
            # === Training Mode (Teacher Forcing) ===
            # 将真实的脉冲序列卷积复位核，直接叠加
            k_reset = self._get_reset_kernel()  # (1, 1, K)

            # gt_spike_mask: (Batch, Time, 1) -> (Batch, 1, Time)
            mask_in = gt_spike_mask.transpose(1, 2)

            v_reset_trace = F.conv1d(
                mask_in,
                k_reset,
                padding=self.kernel_size - 1
            )[:, :, :seq_len]

            v_final = v_soma_free + v_reset_trace.transpose(1, 2)
            return v_final
        else:
            # === Inference Mode ===
            # 仅返回无复位的电压，复位逻辑交由外部循环处理
            return v_soma_free


# 简单测试代码
if __name__ == "__main__":
    N = 10
    T = 100
    model = DBNN(num_synapses=N)
    dummy_input = torch.randn(2, N, T)  # (Batch, N, T)
    dummy_mask = torch.zeros(2, T, 1)
    dummy_mask[:, 50, :] = 1.0  # 在 t=50 处有一个脉冲

    # Test Train Mode
    out_train = model(dummy_input, gt_spike_mask=dummy_mask)
    print(f"Output Train Shape: {out_train.shape} (Batch, Time, 1)")

    # Test Inference Mode
    out_infer = model(dummy_input, gt_spike_mask=None)
    print(f"Output Infer Shape: {out_infer.shape} (Batch, Time, 1)")

    # 验证下三角
    print("Mask check (Lower Triangular):")
    mask = torch.tril(torch.ones(N, N), diagonal=-1)
    print(mask[:3, :3])