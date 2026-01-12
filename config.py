# config.py

import os
import torch


class Config:
    # ==============================
    # 1. 文件路径配置 (File Paths)
    # ==============================
    # 数据文件路径 (请修改为你实际的 .h5 文件路径)
    DATA_PATH = "data/L5PC.h5"

    # 模型保存目录
    CHECKPOINT_DIR = "checkpoints"
    # 最佳模型文件名
    BEST_MODEL_NAME = "dbnn_best.pth"

    # ==============================
    # 2. 硬件与训练超参数 (Hardware & Training)
    # ==============================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 论文参数
    BATCH_SIZE = 128
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 1000

    # 数据加载器并行数 (根据你的CPU核心数调整)
    NUM_WORKERS = 4

    # ==============================
    # 3. 物理约束与数据预处理参数 (Physics & Preprocessing)
    # ==============================
    # 核心原则：这里不定义 num_synapses 或 seq_len，这些从 HDF5 动态读取

    # 电压回归任务的目标钳制值 (mV)
    # 解释：用于计算 MSE Loss，抹除动作电位的大幅值非线性
    V_REG_CLAMP = -40.0

    # 真实脉冲(Ground Truth)判定阈值 (mV)
    # 解释：在原始数据中提取 teacher signal 用的阈值，需配合局部最大值判断
    V_GT_SPIKE_THRESH = -25.0

    # 不应期 (ms)
    # 解释：分析得相邻脉冲最小间隔6ms，故设不应期为5ms
    T_REFRACTORY = 5.0

    # 复位窗口 (ms)
    # 解释：脉冲后模型强制复位/衰减的时间窗口长度 (通常与不应期一致或略长，此处暂设一致)
    T_RESET_WINDOW = 5.0

    # ==============================
    # 4. 推理与评估参数 (Inference & Evaluation)
    # ==============================
    # 默认预测判定阈值 (mV)
    # 解释：模型推理时，默认从下往上穿越此值即认为发放脉冲
    V_PRED_DEFAULT_THRESH = -45.0

    # 容错窗口 (ms)
    # 解释：计算 F1/Pre/Rec 时，允许预测点与真实点的时间偏差 [cite: 142]
    T_TOLERANCE = 10.0

    # 最佳阈值搜索范围 (Validation阶段使用)
    SEARCH_START = -50.0
    SEARCH_END = -40.0
    SEARCH_STEP = 0.1

    # ==============================
    # 5. 模型初始化参数 (Model Init)
    # ==============================
    # 论文建议初始化：rising time const (ms) [cite: 246]
    TAU_R_INIT = 5.0
    # decay time const 通常比 rising 大，可设一个初始值 (如 20ms)，后续让模型自己学
    TAU_D_INIT = 20.0

    @staticmethod
    def mkdir_checkpoints():
        """辅助函数：确保保存目录存在"""
        if not os.path.exists(Config.CHECKPOINT_DIR):
            os.makedirs(Config.CHECKPOINT_DIR)


# 简单测试一下路径
if __name__ == "__main__":
    Config.mkdir_checkpoints()
    print(f"Config loaded. Device: {Config.DEVICE}")