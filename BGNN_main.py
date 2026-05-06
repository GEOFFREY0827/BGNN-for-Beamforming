import numpy as np
import random
import torch
import math
from BGNN_generate_channel import *
from BGNN_global_value import *
from BGNN_graph_F_1 import *
#from BGNN_graph_F_2 import *
#from BGNN_graph_ZF import *
# from BGNN_graph_CNN import *
from BGNN_Train import *
#from BGNN_train_1 import *
import matplotlib.pyplot as plt
import time
from torch.nn.parallel import DataParallel
# import scipy.io as io

# dir = './BGNN_performance_codebook'
dir = './BGNN_performance'
device_num = device_num_get()

# 随机图训练：显式传入 user_range / rf_range（每个 mini-batch 采样 K、RF）
RUN_TAG = 'Baseline'
USER_RANGE = (2, 8)
RF_RANGE = (3, 8)
# 每个验证 SNR 上使用的 mini-batch 数（仅在不使用文献式独立验证集时用于每 epoch MC）
NUM_VAL_BATCHES = 100
# 文献式验证：训练前一次性生成 N 个独立 (拓扑, H) 样本，与训练 batch 无关；每 epoch 算 U_Val，U_Val≥U_Best 则存盘。设为 None 关闭
VAL_NUM_INDEPENDENT_SAMPLES = 5000
# 独立验证集评估时同拓扑拼 batch 大小（加速）
VAL_EVAL_MICROBATCH = 32
# False：每 epoch 验证重新采样信道（蒙特卡洛）。True：固定池（与 VAL_NUM_INDEPENDENT_SAMPLES 二选一优先用后者）
VAL_USE_FIXED_BATCHES = False
VAL_SEED = 42
# 仅当 VAL_USE_FIXED_BATCHES=True 时生效：每若干 epoch 换新池
VAL_REFRESH_EVERY_EPOCHS = None
# 仅当固定池开启时影响选模：'fixed' 用池内指标；'unbiased' 每 epoch 另跑全量重采样做 best/早停
VAL_CHECKPOINT_METRIC = 'fixed'
# >0 且 CHECKPOINT_METRIC 为 fixed 时，额外打印一次无偏蒙特卡洛均值（不参与选模），便于对照
VAL_REPORT_UNBIASED_BATCHES = 0
# 对 epoch 验证均值做指数平滑（0 关闭）；如 0.85 可减轻尖峰对 best 权重与早停的影响
VAL_METRIC_EMA_DECAY = 0.0
SAVE_BEST_VAL = True
# 验证指标连续若干 epoch 无严格提升则停止；None 表示不早停
EARLY_STOP_PATIENCE = 20
# 验证时在多个 SNR（dB）上分别评估；best 模型以各 SNR 验证均值的算术平均为准（覆盖 -10～10 dB）
VAL_SNR_DB_LIST = [-10, -5, 0, 5, 10]

num_Epoch, num_batch, batch_size = 100, 100, 32
# num_Epoch, num_batch, batch_size = 2, 2, 8
# 参考 SNR（dB）：构造 DNN 初值 P_pow；若未设 val_snr_db_list 则验证也用该值。多 SNR 训练时常取区间中点。
SNR = 0
# 每个 mini-batch 在 [low, high] dB 上均匀随机；None 表示全程固定用 SNR
SNR_DB_RANGE = (-10, 10)
# 训练时 SNR：'batch' 每个 mini-batch 独立抽 SNR（和速率 batch 间极差极大）；'epoch' 每个 epoch 共用一个 SNR（强烈推荐）
TRAIN_SNR_SAMPLING_MODE = 'epoch'
# 随机图：'batch' 每步抽 K、RF；'epoch' 每个 epoch 固定一组 K、RF（降低当 epoch 内抖动，但削弱单 epoch 内规模多样性）
TRAIN_GRAPH_SAMPLING_MODE = 'batch'
# 对 epoch 平均训练 sum rate 做跨 epoch EMA（0 关闭）；仅影响打印
TRAIN_RATE_EMA_DECAY = 0.0
P_pow = 10**(SNR/10)
num_cl, num_ray,  = 5, 2

torch.cuda.empty_cache()
num_iter = 5
num_ant_per_chain = 4
num_M = num_ant_per_chain * 1

num_user = 4
num_rf = 5
num_ant = num_ant_per_chain * num_rf

codebook = DFT_codebook_generate(num_ant_per_chain).to(device = device_num)

# batch_size_1 = 3000
# temp_channel = channel_generate(batch_size_1, num_user, num_ant, num_cl, num_ray).to(device = device_num)
# F_opt = FD_MMSE_1(temp_channel, P_pow)
# F_RF, F_BB = SSP_Mul_Precoding(F_opt, codebook, num_rf)
# Rate_SSP = torch.mean(Sum_rate(temp_channel, F_RF, F_BB))

# hidden_channel = hidden_channel_generate_1(num_ant_per_chain, num_M).to(device=device_num)
# DNN = BiGraph_net_F_2(num_ant_per_chain, num_M, num_iter, P_pow, hidden_channel, codebook).to(device=device_num)
# loss_all = Update_Codebook(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, SNR, codebook)
hidden_channel = hidden_channel_generate_1(num_ant_per_chain, num_M).to(device=device_num)
DNN = BiGraph_net_F_1(num_ant_per_chain, num_M, num_iter, P_pow, hidden_channel).to(device=device_num)
# hidden_channel = hidden_channel_generate_ZF(num_ant_per_chain, num_M).to(device=device_num)
# DNN = BiGraph_net_ZF(num_ant_per_chain, num_M, num_iter, P_pow, hidden_channel).to(device=device_num)
# hidden_channel = hidden_channel_generate_CNN(num_ant_per_chain, num_M).to(device=device_num)
# DNN = BiGraph_CNN(num_ant_per_chain, num_M, num_iter, P_pow, hidden_channel).to(device=device_num)
# loss_all = Update_Various_RF_chain(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, SNR, num_iter)
# loss_all = Update_Various_User(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, SNR, num_iter)
loss_all = Update(
    DNN,
    num_Epoch,
    num_batch,
    batch_size,
    SNR,
    user_range=USER_RANGE,
    rf_range=RF_RANGE,
    snr_db_range=SNR_DB_RANGE,
    val_snr_db_list=VAL_SNR_DB_LIST,
    num_val_batches=NUM_VAL_BATCHES,
    val_num_independent_samples=VAL_NUM_INDEPENDENT_SAMPLES,
    val_eval_microbatch=VAL_EVAL_MICROBATCH,
    val_use_fixed_batches=VAL_USE_FIXED_BATCHES,
    val_seed=VAL_SEED,
    val_refresh_every_epochs=VAL_REFRESH_EVERY_EPOCHS,
    val_checkpoint_metric=VAL_CHECKPOINT_METRIC,
    val_report_unbiased_batches=VAL_REPORT_UNBIASED_BATCHES,
    val_metric_ema_decay=VAL_METRIC_EMA_DECAY,
    train_snr_sampling_mode=TRAIN_SNR_SAMPLING_MODE,
    train_graph_sampling_mode=TRAIN_GRAPH_SAMPLING_MODE,
    train_rate_ema_decay=TRAIN_RATE_EMA_DECAY,
    save_best_val=SAVE_BEST_VAL,
    early_stop_patience=EARLY_STOP_PATIENCE,
)

# torch.cuda.empty_cache()
# num_iter = 2
# num_user = 4
# num_rf = 5
# num_ant = 40
# num_ant_per_chain = int(num_ant / num_rf)
# num_M = num_ant_per_chain
# hidden_channel = hidden_channel_generate_Nt(num_M).cuda()
# DNN = BiGraph_net_F_Nt(num_rf, num_M, num_iter, P_pow, hidden_channel).cuda()
# loss_all = Update(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, P_pow)
# torch.save(DNN.state_dict(), dir + '/BGNN_F_Nt_numAntennaPerChain_%d_numM_%d_numIter_%d_User_%d_RFChain_%d_Power_%d.pth' % (num_ant_per_chain, num_M, num_iter, num_user, num_rf, P_pow))

loss_epoch = torch.mean(loss_all, dim=1)
n_ep_trained = loss_all.shape[0]
x = torch.linspace(1, n_ep_trained, n_ep_trained)

plt.figure(1)
plt.plot(x, loss_epoch.cpu().detach().numpy(), label='%s BGNN' % RUN_TAG)
plt.xlabel('Epoch number')
plt.ylabel('Sum Rate(bps/Hz)')
plt.legend(loc = 'best')
plt.show()

x = x + 1
