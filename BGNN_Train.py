import numpy as np
import random
import torch
import math
from collections import defaultdict
from BGNN_global_value import *
# from scipy.io import savemat
from BGNN_generate_channel import *
# from BGNN_graph import *
#from BGNN_bentchmark import *

device_num = device_num_get()
dir = './BGNN_performance'

def F_init_generate(H, num_rf):
    batch_size, num_user, num_ant_2 = H.shape
    num_ant = int(num_ant_2 / 2)
    num_ant_per_chain = int(num_ant / num_rf)

    F_init = torch.zeros([batch_size, num_ant, num_rf], dtype=torch.complex128).to(device=device_num)
    H_complex = H[:, :, 0:num_ant] + 1j * H[:, :, num_ant:num_ant_2]
    H_equal = torch.sum(H_complex, dim=1)
    for nr in np.arange(0, num_rf):
        # h_k = H_equal[:, np.arange(num_ant_per_chain*nr, num_ant_per_chain*(nr+1))]
        h_k = torch.conj(H_equal[:, np.arange(num_ant_per_chain*nr, num_ant_per_chain*(nr+1))])
        F_init[:, num_ant_per_chain * nr : num_ant_per_chain * (nr + 1), nr] = h_k / torch.abs(h_k)

    return F_init
def Sum_rate(H, F, V):

    temp = torch.abs(torch.matmul(torch.matmul(H, F), V)) ** 2
    signal_power = torch.diagonal(temp, dim1=-2, dim2=-1)
    signal_noise_power = temp.sum(dim=-1)
    denom = (signal_noise_power - signal_power + 1).clamp_min(1e-30)
    per_user = torch.log2(1.0 + signal_power / denom)
    Rate = per_user.sum(dim=-1, keepdim=True)
    return Rate

def FD_Sum_rate(H, V):

    temp = torch.abs(torch.matmul(H, V)) ** 2
    signal_power = torch.diagonal(temp, dim1=-2, dim2=-1)
    signal_noise_power = temp.sum(dim=-1)
    denom = (signal_noise_power - signal_power + 1).clamp_min(1e-30)
    per_user = torch.log2(1.0 + signal_power / denom)
    Rate = per_user.sum(dim=-1, keepdim=True)
    return Rate

# def Loss(Rate_iter):
#
#     num_iter = Rate_iter.shape[1]
#
#     loss_temp = Rate_iter[:, num_iter, 1]
#     loss = torch.mean(loss_temp)
#
#     return loss

def Loss_1(Rate):

    num_iter = Rate.shape[2]
    ## max \sum_{t=1}^{T} Rate^{t}
    loss_iter = - torch.mean(Rate, dim=0)
    loss_iter_2 = torch.mean(loss_iter, dim=0)
    # loss_iter_2 = loss_iter[1, :]
    loss = (1/num_iter) * torch.sum(loss_iter_2)
    ## max Rate^{T}
    # loss = -torch.mean(Rate[:, num_iter-1])

    return loss

def Update_FCCNN(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, SNR):

    torch.cuda.empty_cache()
    DNN.train()
    Rate_all = torch.zeros([num_Epoch, num_batch])
    Opt = torch.optim.Adam(DNN.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(Opt, T_max=100)
    P_pow = 10**(SNR/10)
    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        for nb in np.arange(0, num_batch):
            loss = 0
            temp_channel = channel_generate(batch_size, num_user, num_ant, num_cl = 5, num_ray = 2).to(device =device_num)

            Opt.zero_grad()  # 对每个batch训练时，将梯度设为零
            V, Rate = DNN.forward(temp_channel)
            loss = -torch.mean(Rate)
            loss.backward()

            Rate_temp = torch.mean(Rate)
            Rate_all[ne, nb] = Rate_temp.detach().cpu()
            Opt.step()
            torch.cuda.empty_cache()
        scheduler.step()
        rate_epoch = torch.mean(Rate_all[ne, :])
        print('The Sum Rate in this Epoch is :', rate_epoch.cpu().detach().numpy())
        if (ne % 1 == 0):
            torch.save(DNN.state_dict(), dir + '/FCCNN_DB_User_%d_Antenna_%d_SNR_%d_dB.pth' % (num_user, num_ant, SNR))
        torch.cuda.empty_cache()
    return Rate_all

def Update_FCMLP(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, SNR):

    torch.cuda.empty_cache()
    DNN.train()
    Rate_all = torch.zeros([num_Epoch, num_batch])
    Opt = torch.optim.Adam(DNN.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(Opt, T_max=100)
    num_ant_per_chain = int(num_ant / num_rf)
    P_pow = 10**(SNR/10)
    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        for nb in np.arange(0, num_batch):
            loss = 0
            temp_channel = channel_generate(batch_size, num_user, num_ant, num_cl = 5, num_ray = 2).to(device =device_num)

            Opt.zero_grad()  # 对每个batch训练时，将梯度设为零
            F, V, Rate = DNN.forward(temp_channel)
            loss = -torch.mean(Rate)
            loss.backward()

            Rate_temp = torch.mean(Rate)
            Rate_all[ne, nb] = Rate_temp.detach().cpu()
            Opt.step()
            torch.cuda.empty_cache()
        scheduler.step()
        rate_epoch = torch.mean(Rate_all[ne, :])
        print('The Sum Rate in this Epoch is :', rate_epoch.cpu().detach().numpy())
        if (ne % 1 == 0):
            torch.save(DNN.state_dict(), dir + '/FCMLP_HB_numAntennaPerChain_%d_User_%d_RFChain_%d_SNR_%d_dB.pth' % (num_ant_per_chain, num_user, num_rf, SNR))
        torch.cuda.empty_cache()
    return Rate_all

def Test_FCMLP(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, P_pow):

    torch.cuda.empty_cache()
    DNN.eval()
    Rate_all = torch.zeros([num_Epoch, num_batch])
    num_ant_per_chain = int(num_ant / num_rf)
    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        for nb in np.arange(0, num_batch):
            temp_channel = channel_generate(batch_size, num_user, num_ant, num_cl = 5, num_ray = 2).to(device =device_num)

            F, V, Rate = DNN.forward(temp_channel)
            Rate_temp = torch.mean(Rate)

            Rate_all[ne, nb] = Rate_temp.detach().cpu()
            torch.cuda.empty_cache()
    return Rate_all


########################################################################################################################BGNN的训练和测试########################################################################################
def sample_random_graph_config(num_ant_per_chain, user_range, rf_range):
    """均匀随机用户数 K 与 RF 链数，总天线数 N = num_ant_per_chain * num_rf。"""
    num_user = random.randint(int(user_range[0]), int(user_range[1]))
    num_rf = random.randint(int(rf_range[0]), int(rf_range[1]))
    num_ant = int(num_ant_per_chain * num_rf)
    return num_user, num_ant, num_rf


def build_fixed_val_batches(
    num_val_batches,
    batch_size,
    num_ant_per_chain,
    user_range,
    rf_range,
    use_random_graph,
    num_user,
    num_ant,
    num_rf,
    num_cl,
    num_ray,
    seed,
):
    """
    一次性生成固定验证 batch：信道存 CPU，各 epoch、各验证 SNR 共用同一批样本，
    避免「每 epoch 重采样」带来的验证曲线抖动；构建完后恢复 RNG 状态，不影响后续训练随机性。
    返回 list[(temp_channel_cpu, nrf), ...]，temp_channel 与训练时一致为 complex。
    """
    rng_py = random.getstate()
    rng_np = np.random.get_state()
    rng_torch = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        random.seed(seed)
        np.random.seed(int(seed) & 0xFFFFFFFF)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        batches = []
        for _ in range(num_val_batches):
            if use_random_graph:
                nu, na, nrf = sample_random_graph_config(num_ant_per_chain, user_range, rf_range)
            else:
                nu, na, nrf = num_user, num_ant, num_rf
            temp_channel = channel_generate(batch_size, nu, na, num_cl=num_cl, num_ray=num_ray).cpu()
            batches.append((temp_channel, int(nrf)))
        return batches
    finally:
        random.setstate(rng_py)
        np.random.set_state(rng_np)
        torch.set_rng_state(rng_torch)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)


def build_independent_val_dataset(
    num_samples,
    num_ant_per_chain,
    user_range,
    rf_range,
    use_random_graph,
    num_user,
    num_ant,
    num_rf,
    num_cl,
    num_ray,
    seed,
):
    """
    文献式验证集：在训练开始前一次性生成 num_samples 个独立样本（与训练 mini-batch 无关），
    每个样本随机 (K, N_RF)（若 use_random_graph）并由 channel_generate 独立采样信道 H；存 CPU。
    返回 list[(H_cpu, nrf), ...]，H 形状 [1, K, N_ant]（complex128）。
    """
    rng_py = random.getstate()
    rng_np = np.random.get_state()
    rng_torch = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        random.seed(seed)
        np.random.seed(int(seed) & 0xFFFFFFFF)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        out = []
        for _ in range(int(num_samples)):
            if use_random_graph:
                nu, na, nrf = sample_random_graph_config(num_ant_per_chain, user_range, rf_range)
            else:
                nu, na, nrf = num_user, num_ant, num_rf
            h = channel_generate(1, nu, na, num_cl=num_cl, num_ray=num_ray).cpu()
            out.append((h, int(nrf)))
        return out
    finally:
        random.setstate(rng_py)
        np.random.set_state(rng_np)
        torch.set_rng_state(rng_torch)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)


def _evaluate_independent_val_dataset_at_snr(DNN, val_dataset, val_snr_db, eval_microbatch=32):
    """
    在给定固定验证集上计算单个验证 SNR（dB）下的平均系统和速率 U_Val（对所有样本等权平均）。
    按 (K, N_ant, nrf) 分组再 micro-batch 前向，避免 5000 次单样本循环过慢。
    """
    DNN.eval()
    P_pow_val = float(10.0 ** (val_snr_db / 10.0))
    groups = defaultdict(list)
    for h_cpu, nrf in val_dataset:
        nu, na = int(h_cpu.shape[1]), int(h_cpu.shape[2])
        groups[(nu, na, int(nrf))].append(h_cpu)
    total_sum = 0.0
    total_cnt = 0
    mb = max(1, int(eval_microbatch))
    with torch.no_grad():
        for (_nu, _na, nrf), lst in groups.items():
            cat = torch.cat(lst, dim=0)
            B = int(cat.shape[0])
            for s in range(0, B, mb):
                chunk = cat[s : s + mb].to(device=device_num)
                chunk_float = torch.cat([chunk.real, chunk.imag], dim=2)
                f0 = F_init_generate(chunk_float, nrf)
                F, V, _, _ = DNN.forward(chunk_float, f0, nrf, P_pow=P_pow_val)
                sr = Sum_rate(chunk, F, V)
                total_sum += float(sr.sum().detach().cpu())
                total_cnt += int(sr.shape[0])
    DNN.train()
    if total_cnt <= 0:
        return torch.tensor(0.0, dtype=torch.float64)
    return torch.tensor(total_sum / total_cnt, dtype=torch.float64)


def _validate_bgnn_at_snr(
    DNN, num_val_batches, batch_size, val_snr_db, num_ant_per_chain, user_range, rf_range,
    use_random_graph, num_user, num_ant, num_rf, num_cl, num_ray
):
    """单个验证 SNR（dB）下，对 num_val_batches 个 batch 求平均和速率（每调用重新随机信道，方差较大）。"""
    DNN.eval()
    val_rates = []
    P_pow_val = float(10.0 ** (val_snr_db / 10.0))
    with torch.no_grad():
        for _ in range(num_val_batches):
            if use_random_graph:
                nu, na, nrf = sample_random_graph_config(num_ant_per_chain, user_range, rf_range)
            else:
                nu, na, nrf = num_user, num_ant, num_rf
            temp_channel = channel_generate(batch_size, nu, na, num_cl=num_cl, num_ray=num_ray).to(device=device_num)
            temp_channel_float = torch.cat([temp_channel.real, temp_channel.imag], dim=2)
            F_target_temp_2 = F_init_generate(temp_channel_float, nrf)
            F, V, Rate_iter, D = DNN.forward(temp_channel_float, F_target_temp_2, nrf, P_pow=P_pow_val)
            Rate_temp = torch.mean(Sum_rate(temp_channel, F, V))
            val_rates.append(Rate_temp.detach().cpu())
    DNN.train()
    return torch.stack(val_rates).mean()


def _validate_bgnn_at_snr_fixed_batches(DNN, val_batches, val_snr_db):
    """在固定验证 batch 上评估单个 SNR（dB）；信道与射频数来自 build_fixed_val_batches。"""
    DNN.eval()
    val_rates = []
    P_pow_val = float(10.0 ** (val_snr_db / 10.0))
    with torch.no_grad():
        for temp_channel_cpu, nrf in val_batches:
            temp_channel = temp_channel_cpu.to(device=device_num)
            temp_channel_float = torch.cat([temp_channel.real, temp_channel.imag], dim=2)
            F_target_temp_2 = F_init_generate(temp_channel_float, nrf)
            F, V, Rate_iter, D = DNN.forward(temp_channel_float, F_target_temp_2, nrf, P_pow=P_pow_val)
            Rate_temp = torch.mean(Sum_rate(temp_channel, F, V))
            val_rates.append(Rate_temp.detach().cpu())
    DNN.train()
    return torch.stack(val_rates).mean()


def _validate_bgnn(
    DNN,
    num_val_batches,
    batch_size,
    val_snr_db_list,
    num_ant_per_chain,
    user_range,
    rf_range,
    use_random_graph,
    num_user,
    num_ant,
    num_rf,
    num_cl,
    num_ray,
    val_batches=None,
):
    """
    在多个 SNR（dB）上分别做验证；返回 (各 SNR 均值的整体平均, 各 SNR 均值的一维张量)。
    若提供 val_batches（固定信道列表），各 SNR 共用同一批信道，仅改变 P_pow，验证方差远小于每 SNR 重采样。
    若 val_batches 为 None，则退回旧逻辑（每 SNR、每 batch 均重新随机生成信道）。
    """
    if val_batches is not None:
        per_snr = [
            _validate_bgnn_at_snr_fixed_batches(DNN, val_batches, float(s_db))
            for s_db in val_snr_db_list
        ]
        stacked = torch.stack(per_snr)
        return stacked.mean(), stacked
    per_snr = []
    for s_db in val_snr_db_list:
        m = _validate_bgnn_at_snr(
            DNN, num_val_batches, batch_size, float(s_db), num_ant_per_chain,
            user_range, rf_range, use_random_graph, num_user, num_ant, num_rf, num_cl, num_ray,
        )
        per_snr.append(m)
    stacked = torch.stack(per_snr)
    return stacked.mean(), stacked


def Update(
    DNN,
    num_Epoch,
    num_batch,
    batch_size,
    SNR,
    num_user=None,
    num_ant=None,
    num_rf=None,
    user_range=None,
    rf_range=None,
    snr_db_range=None,
    val_snr_db=None,
    val_snr_db_list=None,
    num_val_batches=40,
    val_use_fixed_batches=False,
    val_seed=42,
    val_refresh_every_epochs=None,
    val_checkpoint_metric="fixed",
    val_report_unbiased_batches=0,
    val_num_independent_samples=None,
    val_eval_microbatch=32,
    val_metric_ema_decay=0.0,
    train_snr_sampling_mode="batch",
    train_graph_sampling_mode="batch",
    train_rate_ema_decay=0.0,
    save_best_val=True,
    early_stop_patience=None,
    num_cl=5,
    num_ray=2,
):
    """
    训练 BGNN。
    - 若提供 user_range 与 rf_range（例如 (2,8) 与 (3,8)），则每个 mini-batch 随机采样 K、RF 链数（从而 N 可变）。
    - 否则使用固定的 num_user、num_ant、num_rf（三者均需传入）。
    - snr_db_range：若为 (low, high)，默认每个 mini-batch 独立均匀随机 SNR（train_snr_sampling_mode='batch'），和速率 batch 间方差很大；
      若设为 train_snr_sampling_mode='epoch'，则每个 epoch 只采样一次 SNR，该 epoch 内各 batch 共用同一 P_pow，曲线平滑得多。
    - train_graph_sampling_mode：随机图时 'batch' 每个 mini-batch 重新采样 (K, RF)；'epoch' 则每个 epoch 固定一组 (K, RF)，
      降低同一 epoch 内因图规模跳变带来的和速率抖动（但每个 epoch 见到的图规模多样性下降）。
    - train_rate_ema_decay：对「epoch 平均训练 sum rate」做跨 epoch 的指数平滑（0 关闭），仅影响打印。
    - val_snr_db：单个验证 SNR（dB）；仅当 val_snr_db_list 为 None 时生效，默认与 SNR 相同。
    - val_snr_db_list：多个验证 SNR（dB），如 [-10, -5, 0, 5]；若提供则忽略 val_snr_db。
      每个 SNR 各跑 num_val_batches；打印各点均值；选 best 的指标由 val_checkpoint_metric 决定。
    - val_use_fixed_batches：默认 False，每 epoch 验证重新蒙特卡洛采样信道（对期望和速率无偏，方差随 num_val_batches 增大而减小）。
      True 时用固定池（曲线平滑，选模可能对有限样本有偏）；与 val_checkpoint_metric 配合使用。
    - val_refresh_every_epochs：若为正整数且 val_use_fixed_batches，则每隔该 epoch 数用新种子重建验证池，减轻「长期盯着同一有限样本」带来的选模偏差。
    - val_checkpoint_metric：'fixed' 使用固定池上的均值做 best/早停（低方差、可能有有限样本偏差）；'unbiased' 每 epoch 完全重采样 num_val_batches
      次估计期望性能再做 best/早停（更接近无偏、曲线更抖）。亦可固定池仅作监控，另设 val_report_unbiased_batches 打印无偏估计。
    - val_report_unbiased_batches：>0 且选模为 fixed 时，每个 epoch 额外用这么多 batch/SNR 做一次无偏估计并打印（不参与选模，除非 val_checkpoint_metric='unbiased'）。
    - val_num_independent_samples：若为正整数（如 5000），则训练开始前生成固定数量的独立验证样本（随机图规模 + 信道），与训练数据流隔离；
      每个 epoch 在该集合上计算各 SNR 的平均系统和速率 U_Val，并以「各 SNR 均值的算术平均」与历史 U_Best 比较保存模型（文献常用流程）。
      为 None 时不启用，仍走 num_val_batches 的蒙特卡洛验证逻辑。
    - val_eval_microbatch：独立验证集评估时，同拓扑样本拼 batch 的上限，用于加速前向。
    - val_metric_ema_decay：位于 [0,1)。为 0 时选 best/早停使用原始 epoch 验证均值；例如 0.85 时对验证均值做 EMA。
    - early_stop_patience：正整数时启用早停；None 表示不早停。
    验证集与训练使用相同的图规模分布；验证更好时保存 best_val 权重。
    """
    torch.cuda.empty_cache()
    DNN.train()
    Rate_all = torch.zeros([num_Epoch, num_batch])
    Opt = torch.optim.Adam(DNN.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(Opt, T_max=max(100, num_Epoch))
    num_ant_per_chain = int(DNN.num_ant_per_chain)
    num_iter = int(DNN.num_iter)

    use_random_graph = user_range is not None and rf_range is not None
    if not use_random_graph:
        if num_user is None or num_ant is None or num_rf is None:
            raise ValueError("固定图训练时需传入 num_user, num_ant, num_rf；随机图训练时需传入 user_range, rf_range")
        if int(num_ant / num_rf) != num_ant_per_chain:
            raise ValueError("num_ant / num_rf 必须等于模型的 num_ant_per_chain")

    ref_user = num_user if num_user is not None else user_range[1]
    ref_rf = num_rf if num_rf is not None else rf_range[1]
    if val_snr_db_list is not None:
        val_snr_list = [float(x) for x in val_snr_db_list]
    elif val_snr_db is not None:
        val_snr_list = [float(val_snr_db)]
    else:
        val_snr_list = [float(SNR)]
    if snr_db_range is not None:
        if float(snr_db_range[0]) > float(snr_db_range[1]):
            raise ValueError("snr_db_range 应为 (low, high) 且 low <= high（单位 dB）")
        snr_ckpt_tag = "mix_%g_%g" % (float(snr_db_range[0]), float(snr_db_range[1]))
    else:
        snr_ckpt_tag = "%g" % float(SNR)

    paper_val_dataset = None
    val_N_tag = ""
    if val_num_independent_samples is not None and int(val_num_independent_samples) > 0:
        ns = int(val_num_independent_samples)
        paper_val_dataset = build_independent_val_dataset(
            ns,
            num_ant_per_chain,
            user_range if use_random_graph else (num_user, num_user),
            rf_range if use_random_graph else (num_rf, num_rf),
            use_random_graph,
            num_user,
            num_ant,
            num_rf,
            num_cl,
            num_ray,
            int(val_seed),
        )
        val_N_tag = "Nval%d_" % ns
        print(
            "Validation (paper-style): %d independent (topology, H) samples built once (seed=%s); "
            "each epoch U_Val = mean sum-rate on this set (disjoint from training batches). eval_microbatch=%d."
            % (ns, val_seed, int(val_eval_microbatch))
        )

    ckpt_snr_part = val_N_tag + snr_ckpt_tag.replace(".", "p")

    use_early_stop = (
        early_stop_patience is not None
        and int(early_stop_patience) > 0
        and save_best_val
    )
    if early_stop_patience is not None and int(early_stop_patience) > 0 and not save_best_val:
        print("Warning: early_stop_patience ignored because save_best_val is False.")
        use_early_stop = False
    epochs_no_improve = 0
    last_epoch = num_Epoch

    ckpt_metric = val_checkpoint_metric.strip().lower()
    if ckpt_metric not in ("fixed", "unbiased"):
        raise ValueError("val_checkpoint_metric must be 'fixed' or 'unbiased'")

    val_batches = None
    if paper_val_dataset is not None:
        pass
    elif val_use_fixed_batches:
        val_batches = build_fixed_val_batches(
            num_val_batches,
            batch_size,
            num_ant_per_chain,
            user_range if use_random_graph else (num_user, num_user),
            rf_range if use_random_graph else (num_rf, num_rf),
            use_random_graph,
            num_user,
            num_ant,
            num_rf,
            num_cl,
            num_ray,
            int(val_seed),
        )
        extra = ""
        if val_refresh_every_epochs is not None and int(val_refresh_every_epochs) > 0:
            extra = " Pool refreshes every %d epochs (new seed) to limit finite-set bias." % int(
                val_refresh_every_epochs
            )
        print(
            "Validation: fixed %d batches (seed=%s), shared across epochs & SNR; checkpoint_metric=%s.%s"
            % (num_val_batches, val_seed, ckpt_metric, extra)
        )
    elif not (val_num_independent_samples is not None and int(val_num_independent_samples) > 0):
        print(
            "Validation: resampling each epoch (unbiased MC; high variance). checkpoint_metric=%s."
            % ckpt_metric
        )

    ema_decay = float(val_metric_ema_decay)
    if ema_decay < 0 or ema_decay >= 1:
        raise ValueError("val_metric_ema_decay must be in [0, 1).")
    val_ema = None
    best_metric = float("-inf")

    snr_mode = train_snr_sampling_mode.strip().lower()
    graph_mode = train_graph_sampling_mode.strip().lower()
    if snr_mode not in ("batch", "epoch"):
        raise ValueError("train_snr_sampling_mode must be 'batch' or 'epoch'")
    if graph_mode not in ("batch", "epoch"):
        raise ValueError("train_graph_sampling_mode must be 'batch' or 'epoch'")
    train_r_ema_decay = float(train_rate_ema_decay)
    if train_r_ema_decay < 0 or train_r_ema_decay >= 1:
        raise ValueError("train_rate_ema_decay must be in [0, 1).")
    train_rate_ema_val = None

    if snr_db_range is not None:
        print(
            "Train SNR sampling: %s (epoch = one SNR per epoch when using snr_db_range)."
            % snr_mode
        )
    if use_random_graph:
        print(
            "Train random graph sampling: %s (epoch = one (K, RF, N) per epoch)."
            % graph_mode
        )

    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        if (
            paper_val_dataset is None
            and val_use_fixed_batches
            and val_refresh_every_epochs is not None
            and int(val_refresh_every_epochs) > 0
            and ne > 0
            and ne % int(val_refresh_every_epochs) == 0
        ):
            block = ne // int(val_refresh_every_epochs)
            new_seed = int(val_seed) + block * 1000003
            val_batches = build_fixed_val_batches(
                num_val_batches,
                batch_size,
                num_ant_per_chain,
                user_range if use_random_graph else (num_user, num_user),
                rf_range if use_random_graph else (num_rf, num_rf),
                use_random_graph,
                num_user,
                num_ant,
                num_rf,
                num_cl,
                num_ray,
                new_seed,
            )
            print(
                "Refreshed fixed val batches (period=%d epochs, block=%d, seed=%d)"
                % (int(val_refresh_every_epochs), block, new_seed)
            )

        P_pow_epoch = None
        if snr_db_range is not None and snr_mode == "epoch":
            snr_ep = random.uniform(float(snr_db_range[0]), float(snr_db_range[1]))
            P_pow_epoch = float(10.0 ** (snr_ep / 10.0))

        graph_epoch = None
        if use_random_graph and graph_mode == "epoch":
            graph_epoch = sample_random_graph_config(
                num_ant_per_chain, user_range, rf_range
            )

        for nb in np.arange(0, num_batch):
            if use_random_graph:
                if graph_mode == "epoch":
                    num_user_b, num_ant_b, num_rf_b = graph_epoch
                else:
                    num_user_b, num_ant_b, num_rf_b = sample_random_graph_config(
                        num_ant_per_chain, user_range, rf_range
                    )
            else:
                num_user_b, num_ant_b, num_rf_b = num_user, num_ant, num_rf

            temp_channel = channel_generate(
                batch_size, num_user_b, num_ant_b, num_cl=num_cl, num_ray=num_ray
            ).to(device=device_num)
            temp_channel_float = torch.cat([temp_channel.real, temp_channel.imag], dim=2)
            F_target_temp_2 = F_init_generate(temp_channel_float, num_rf_b)

            if snr_db_range is not None:
                if snr_mode == "epoch":
                    P_pow_b = P_pow_epoch
                else:
                    snr_b = random.uniform(float(snr_db_range[0]), float(snr_db_range[1]))
                    P_pow_b = float(10.0 ** (snr_b / 10.0))
            else:
                P_pow_b = float(10.0 ** (SNR / 10.0))

            Opt.zero_grad()
            F, V, Rate_iter, D = DNN.forward(temp_channel_float, F_target_temp_2, num_rf_b, P_pow=P_pow_b)
            loss = Loss_1(Rate_iter)
            Rate_temp = torch.mean(Sum_rate(temp_channel, F, V))
            Rate_all[ne, nb] = Rate_temp.detach().cpu()

            loss.backward()
            Opt.step()
            torch.cuda.empty_cache()

        scheduler.step()
        rate_epoch = torch.mean(Rate_all[ne, :])
        if train_r_ema_decay > 0:
            re = float(rate_epoch.detach().cpu())
            if train_rate_ema_val is None:
                train_rate_ema_val = re
            else:
                train_rate_ema_val = (
                    train_r_ema_decay * train_rate_ema_val
                    + (1.0 - train_r_ema_decay) * re
                )
            print(
                "Train Sum Rate (epoch mean): %s  EMA(%.4f): %.6f"
                % (
                    rate_epoch.cpu().detach().numpy(),
                    train_r_ema_decay,
                    train_rate_ema_val,
                )
            )
        else:
            print("Train Sum Rate (epoch mean):", rate_epoch.cpu().detach().numpy())

        ur_low = user_range if use_random_graph else (num_user, num_user)
        rf_low = rf_range if use_random_graph else (num_rf, num_rf)

        if paper_val_dataset is not None:
            per_paper = [
                _evaluate_independent_val_dataset_at_snr(
                    DNN,
                    paper_val_dataset,
                    float(s_db),
                    int(val_eval_microbatch),
                )
                for s_db in val_snr_list
            ]
            val_per_paper = torch.stack(per_paper)
            val_mean_paper = val_per_paper.mean()
            for i, s_db in enumerate(val_snr_list):
                print(
                    "Validation U_Val @ SNR %g dB (mean over %d samples): %s"
                    % (s_db, len(paper_val_dataset), val_per_paper[i].numpy())
                )
            print(
                "Validation U_Val (mean over SNR points, used for U_Best / save):",
                val_mean_paper.numpy(),
            )
            val_scalar = val_mean_paper.item()
        elif val_use_fixed_batches and val_batches is not None:
            val_mean_fixed, val_per_fixed = _validate_bgnn(
                DNN,
                num_val_batches,
                batch_size,
                val_snr_list,
                num_ant_per_chain,
                ur_low,
                rf_low,
                use_random_graph,
                num_user,
                num_ant,
                num_rf,
                num_cl,
                num_ray,
                val_batches=val_batches,
            )
            for i, s_db in enumerate(val_snr_list):
                print(
                    "Validation [fixed pool] SNR %g dB mean Sum Rate: %s"
                    % (s_db, val_per_fixed[i].numpy())
                )
            print("Validation [fixed pool] mean over SNR (raw):", val_mean_fixed.numpy())
        else:
            val_mean_fixed, val_per_fixed = None, None

        if paper_val_dataset is None:
            if ckpt_metric == "unbiased":
                val_mean_sel, val_per_sel = _validate_bgnn(
                    DNN,
                    num_val_batches,
                    batch_size,
                    val_snr_list,
                    num_ant_per_chain,
                    ur_low,
                    rf_low,
                    use_random_graph,
                    num_user,
                    num_ant,
                    num_rf,
                    num_cl,
                    num_ray,
                    val_batches=None,
                )
                for i, s_db in enumerate(val_snr_list):
                    print(
                        "Validation [unbiased MC, used for ckpt] SNR %g dB mean Sum Rate: %s"
                        % (s_db, val_per_sel[i].numpy())
                    )
                print(
                    "Validation [unbiased MC] mean over SNR (raw, used for best ckpt):",
                    val_mean_sel.numpy(),
                )
                val_scalar = val_mean_sel.item()
            elif val_use_fixed_batches and val_batches is not None:
                val_scalar = val_mean_fixed.item()
            else:
                val_mean_sel, val_per_sel = _validate_bgnn(
                    DNN,
                    num_val_batches,
                    batch_size,
                    val_snr_list,
                    num_ant_per_chain,
                    ur_low,
                    rf_low,
                    use_random_graph,
                    num_user,
                    num_ant,
                    num_rf,
                    num_cl,
                    num_ray,
                    val_batches=None,
                )
                for i, s_db in enumerate(val_snr_list):
                    print("Validation SNR %g dB mean Sum Rate: %s" % (s_db, val_per_sel[i].numpy()))
                print("Validation mean over SNR points (raw):", val_mean_sel.numpy())
                val_scalar = val_mean_sel.item()

        rep_n = int(val_report_unbiased_batches)
        if (
            paper_val_dataset is None
            and ckpt_metric == "fixed"
            and rep_n > 0
            and val_use_fixed_batches
            and val_batches is not None
        ):
            val_mean_rep, _ = _validate_bgnn(
                DNN,
                rep_n,
                batch_size,
                val_snr_list,
                num_ant_per_chain,
                ur_low,
                rf_low,
                use_random_graph,
                num_user,
                num_ant,
                num_rf,
                num_cl,
                num_ray,
                val_batches=None,
            )
            print(
                "Validation [unbiased MC, monitor only, %d batches/SNR]: mean over SNR = %s"
                % (rep_n, val_mean_rep.numpy())
            )
        if ema_decay > 0:
            if val_ema is None:
                val_ema = val_scalar
            else:
                val_ema = ema_decay * val_ema + (1.0 - ema_decay) * val_scalar
            metric_for_selection = val_ema
            print(
                "Validation EMA (decay=%.4f, used for U_Best / early stop if enabled): %.6f"
                % (ema_decay, val_ema)
            )
        else:
            metric_for_selection = val_scalar

        strictly_better = metric_for_selection > best_metric
        if save_best_val and metric_for_selection >= best_metric:
            best_metric = metric_for_selection
            torch.save(
                DNN.state_dict(),
                dir
                + "/best_val_Without_BN_BGNN_MLP_numAntennaPerChain_%d_numM_%d_numIter_%d_SNR_%s_dB.pth"
                % (num_ant_per_chain, num_ant_per_chain, num_iter, ckpt_snr_part),
            )
            if ema_decay > 0:
                print(
                    "Saved new best checkpoint (selection EMA=%.6f, epoch raw mean=%.6f)"
                    % (best_metric, val_scalar)
                )
            else:
                print("Saved new best U_Best checkpoint (U_Val=%.6f)" % val_scalar)

        torch.save(
            DNN.state_dict(),
            dir
            + "/Without_BN_BGNN_MLP_Opt_Simple_numAntennaPerChain_%d_numM_%d_numIter_%d_User_%d_RFChain_%d_SNR_%s_dB.pth"
            % (num_ant_per_chain, num_ant_per_chain, num_iter, ref_user, ref_rf, ckpt_snr_part),
        )
        torch.cuda.empty_cache()

        if use_early_stop:
            if strictly_better:
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            if epochs_no_improve >= int(early_stop_patience):
                last_epoch = ne + 1
                print(
                    "Early stopping: no strict improvement on selection metric for %d epochs (stopped after epoch %d, best metric %.6f)."
                    % (int(early_stop_patience), ne, best_metric)
                )
                break
    return Rate_all[:last_epoch, :]

def Test(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, P_pow):

    torch.cuda.empty_cache()
    DNN.eval()
    Rate_all = torch.zeros([num_Epoch, num_batch])
    num_ant_per_chain = int(num_ant / num_rf)
    # model_paramter = DNN.named_parameters()
    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        for nb in np.arange(0, num_batch):
            temp_channel = channel_generate(batch_size, num_user, num_ant, num_cl = 5, num_ray = 2).to(device =device_num)
            temp_channel_float = torch.cat([temp_channel.real, temp_channel.imag], dim=2)

            # F_target_temp, iter_num = Wei_Yu_Analogue_Precoding(temp_channel, num_rf, P_pow)
            # F_target_temp, D_temp, iter_num = Wei_Yu_ZF_Precoding(temp_channel, P_pow, num_rf)
            # rate_target = torch.mean(Sum_rate(temp_channel, F_target_temp, D_temp))
            # F_target_temp_1, D_temp_1, iter_num_1 = Wei_Yu_MMSE_Precoding(temp_channel, P_pow, num_rf)
            # rate_target_1 = torch.mean(Sum_rate(temp_channel, F_target_temp_1, D_temp_1))
            #
            F_target_temp_2 = F_init_generate(temp_channel_float, num_rf)
            # V_target_temp_2 = FD_ZF_1(temp_channel@F_target_temp_2, P_pow/num_ant_per_chain)
            # V_target_temp_3 = FD_MMSE_1(temp_channel@F_target_temp_2, P_pow/num_ant_per_chain)
            # rate_target_2 = torch.mean(Sum_rate(temp_channel, F_target_temp_2, V_target_temp_2))
            # rate_target_3 = torch.mean(Sum_rate(temp_channel, F_target_temp_2, V_target_temp_3))

            F, V, Rate_iter, D = DNN.forward(temp_channel_float, F_target_temp_2, num_rf)
            Rate_temp = torch.mean(Sum_rate(temp_channel, F, V))
            # V_1 = FD_ZF_1(temp_channel@F, P_pow/num_ant_per_chain)
            # V_2 = FD_MMSE_1(temp_channel@F, P_pow/num_ant_per_chain)
            # rate_1 = torch.mean(Sum_rate(temp_channel, F, V_1))
            # rate_2 = torch.mean(Sum_rate(temp_channel, F, V_2))

            Rate_all[ne, nb] = Rate_temp.detach().cpu()
            torch.cuda.empty_cache()
        # rate_epoch = torch.mean(Rate_all[ne, :])
        # print('The Sum Rate in this Epoch is :', rate_epoch.cpu().detach().numpy())
    return Rate_all

########################################################################################################################给定通信信道和analog_precoding初始值，直接对比两个BGNN的性能表现################################
def Test_Compare(DNN, DNN_1, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, P_pow):

    torch.cuda.empty_cache()
    DNN.eval()
    DNN_1.eval()
    Rate_all = torch.zeros([num_Epoch, num_batch])
    Rate_all_1 = torch.zeros([num_Epoch, num_batch])
    num_ant_per_chain = int(num_ant / num_rf)
    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        for nb in np.arange(0, num_batch):
            temp_channel = channel_generate(batch_size, num_user, num_ant, num_cl = 5, num_ray = 2).to(device =device_num)
            temp_channel_float = torch.cat([temp_channel.real, temp_channel.imag], dim=2)

            # F_target_temp, iter_num = Wei_Yu_Analogue_Precoding(temp_channel, num_rf, P_pow)
            # F_target_temp, D_temp, iter_num = Wei_Yu_ZF_Precoding(temp_channel, P_pow, num_rf)
            # rate_target = torch.mean(Sum_rate(temp_channel, F_target_temp, D_temp))
            # F_target_temp_1, D_temp_1, iter_num_1 = Wei_Yu_MMSE_Precoding(temp_channel, P_pow, num_rf)
            # rate_target_1 = torch.mean(Sum_rate(temp_channel, F_target_temp_1, D_temp_1))
            #
            F_target_temp_2 = F_init_generate(temp_channel_float, num_rf)
            # V_target_temp_2 = FD_ZF_1(temp_channel@F_target_temp_2, P_pow/num_ant_per_chain)
            # V_target_temp_3 = FD_MMSE_1(temp_channel@F_target_temp_2, P_pow/num_ant_per_chain)
            # rate_target_2 = torch.mean(Sum_rate(temp_channel, F_target_temp_2, V_target_temp_2))
            # rate_target_3 = torch.mean(Sum_rate(temp_channel, F_target_temp_2, V_target_temp_3))

            F, V, Rate_iter, D = DNN.forward(temp_channel_float, F_target_temp_2, num_rf)
            Rate_temp = torch.mean(Sum_rate(temp_channel, F, V))
            # V_1 = FD_ZF_1(temp_channel@F, P_pow/num_ant_per_chain)
            # V_2 = FD_MMSE_1(temp_channel@F, P_pow/num_ant_per_chain)
            # rate_1 = torch.mean(Sum_rate(temp_channel, F, V_1))
            # rate_2 = torch.mean(Sum_rate(temp_channel, F, V_2))

            F_1, V_1, Rate_iter_1, D_1 = DNN_1.forward(temp_channel_float, F_target_temp_2, num_rf)
            Rate_temp_1 = torch.mean(Sum_rate(temp_channel, F_1, V_1))

            Rate_all[ne, nb] = Rate_temp.detach().cpu()
            Rate_all_1[ne, nb] = Rate_temp_1
            torch.cuda.empty_cache()
        # rate_epoch = torch.mean(Rate_all[ne, :])
        # print('The Sum Rate in this Epoch is :', rate_epoch.cpu().detach().numpy())
    return Rate_all, Rate_all_1


########################################################################################################################基于codebook的BGNN的训练和测试####################################################
def Update_Codebook(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, SNR, codebook):

    torch.cuda.empty_cache()
    DNN.train()
    Rate_all = torch.zeros([num_Epoch, num_batch])
    Opt = torch.optim.Adam(DNN.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(Opt, T_max=100)
    num_ant_per_chain = int(num_ant / num_rf)
    P_pow = 10**(SNR/10)
    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        for nb in np.arange(0, num_batch):
            loss = 0
            temp_channel = channel_generate(batch_size, num_user, num_ant, num_cl = 5, num_ray = 2).to(device =device_num)
            temp_channel_float = torch.cat([temp_channel.real, temp_channel.imag], dim=2)

            F_target_temp_2 = F_init_generate(temp_channel_float, num_rf)
            F_opt = FD_MMSE_1(temp_channel, P_pow)
            F_RF, F_BB, Index_SSP = SSP_Mul_Precoding(F_opt, codebook, num_rf)
            Rate_SSP = torch.mean(Sum_rate(temp_channel, F_RF, F_BB))
            # F_target_temp_2 = F_RF

            Opt.zero_grad()  # 对每个batch训练时，将梯度设为零
            F, V, Index_BGNN, D, loss = DNN.forward(temp_channel_float, F_target_temp_2, num_rf, Index_SSP)                   ### BGNN_graph_F
            # loss = Loss_1(Rate_iter)

            Rate_temp = torch.mean(Sum_rate(temp_channel, F, V))
            Rate_all[ne, nb] = Rate_temp.detach().cpu()

            loss.backward()
            Opt.step()
            torch.cuda.empty_cache()
        scheduler.step()
        rate_epoch = torch.mean(Rate_all[ne, :])
        print('The Sum Rate in this Epoch is :', rate_epoch.cpu().detach().numpy())
        if (ne % 1 == 0):
            torch.save(DNN.state_dict(), dir + '/Supervised_SSP_BGNN_MLP_Opt_Codebook_numAntennaPerChain_%d_numM_%d_numIter_%d_User_%d_RFChain_%d_SNR_%d_dB.pth' % (num_ant_per_chain, num_ant_per_chain, 2, num_user, num_rf, SNR))
        torch.cuda.empty_cache()
    return Rate_all

def Test_Codebook(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, SNR, codebook):

    torch.cuda.empty_cache()
    DNN.eval()
    Rate_all = torch.zeros([num_Epoch, num_batch])
    num_ant_per_chain = int(num_ant / num_rf)
    P_pow = 10**(SNR/10)
    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        for nb in np.arange(0, num_batch):
            loss = 0
            temp_channel = channel_generate(batch_size, num_user, num_ant, num_cl = 5, num_ray = 2).to(device =device_num)
            temp_channel_float = torch.cat([temp_channel.real, temp_channel.imag], dim=2)

            F_target_temp_2 = F_init_generate(temp_channel_float, num_rf)

            F, V, Rate_iter, D = DNN.forward(temp_channel_float, F_target_temp_2, num_rf)                   ### BGNN_graph_F

            Rate_temp = torch.mean(Sum_rate(temp_channel, F, V))
            Rate_all[ne, nb] = Rate_temp.detach().cpu()
            torch.cuda.empty_cache()
        rate_epoch = torch.mean(Rate_all[ne, :])
        torch.cuda.empty_cache()
    return Rate_all
