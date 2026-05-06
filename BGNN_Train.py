import numpy as np
import random
import torch
import math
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


def _validate_bgnn_at_snr(
    DNN, num_val_batches, batch_size, val_snr_db, num_ant_per_chain, user_range, rf_range,
    use_random_graph, num_user, num_ant, num_rf, num_cl, num_ray
):
    """单个验证 SNR（dB）下，对 num_val_batches 个 batch 求平均和速率。"""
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


def _validate_bgnn(
    DNN, num_val_batches, batch_size, val_snr_db_list, num_ant_per_chain, user_range, rf_range,
    use_random_graph, num_user, num_ant, num_rf, num_cl, num_ray
):
    """
    在多个 SNR（dB）上分别做验证；返回 (各 SNR 均值的整体平均, 各 SNR 均值的一维张量)。
    best checkpoint 可用前者作为标量指标。
    """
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
    save_best_val=True,
    early_stop_patience=None,
    num_cl=5,
    num_ray=2,
):
    """
    训练 BGNN。
    - 若提供 user_range 与 rf_range（例如 (2,8) 与 (3,8)），则每个 mini-batch 随机采样 K、RF 链数（从而 N 可变）。
    - 否则使用固定的 num_user、num_ant、num_rf（三者均需传入）。
    - snr_db_range：若为 (low, high)，每个 mini-batch 在 [low, high] 上均匀随机 SNR（dB），对应 P_pow=10^(SNR/10)；
      若为 None，则全程使用 SNR（dB）对应的固定功率。
    - val_snr_db：单个验证 SNR（dB）；仅当 val_snr_db_list 为 None 时生效，默认与 SNR 相同。
    - val_snr_db_list：多个验证 SNR（dB），如 [-10, -5, 0, 5]；若提供则忽略 val_snr_db。
      每个 SNR 各跑 num_val_batches；打印各点均值，并以「各 SNR 均值的算术平均」作为 best_val。
    - early_stop_patience：正整数时启用早停——若 save_best_val 为 True，验证指标「Validation mean over SNR points」
      连续若干 epoch **未严格超过**历史最优则终止训练；None 表示不早停。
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
    best_val = float("-inf")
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

    for ne in np.arange(0, num_Epoch):
        print("Epoch number:", ne)
        for nb in np.arange(0, num_batch):
            if use_random_graph:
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
        print("The Sum Rate in this Epoch is :", rate_epoch.cpu().detach().numpy())

        val_mean, val_per_snr = _validate_bgnn(
            DNN,
            num_val_batches,
            batch_size,
            val_snr_list,
            num_ant_per_chain,
            user_range if use_random_graph else (num_user, num_user),
            rf_range if use_random_graph else (num_rf, num_rf),
            use_random_graph,
            num_user,
            num_ant,
            num_rf,
            num_cl,
            num_ray,
        )
        for i, s_db in enumerate(val_snr_list):
            print("Validation SNR %g dB mean Sum Rate: %s" % (s_db, val_per_snr[i].numpy()))
        print("Validation mean over SNR points (for best checkpoint):", val_mean.numpy())

        val_scalar = val_mean.item()
        strictly_better = val_scalar > best_val
        if save_best_val and val_scalar >= best_val:
            best_val = val_scalar
            torch.save(
                DNN.state_dict(),
                dir
                + "/best_val_Without_BN_BGNN_MLP_numAntennaPerChain_%d_numM_%d_numIter_%d_SNR_%s_dB.pth"
                % (num_ant_per_chain, num_ant_per_chain, num_iter, snr_ckpt_tag.replace(".", "p")),
            )
            print("Saved new best validation checkpoint (%.6f)" % best_val)

        torch.save(
            DNN.state_dict(),
            dir
            + "/Without_BN_BGNN_MLP_Opt_Simple_numAntennaPerChain_%d_numM_%d_numIter_%d_User_%d_RFChain_%d_SNR_%s_dB.pth"
            % (num_ant_per_chain, num_ant_per_chain, num_iter, ref_user, ref_rf, snr_ckpt_tag.replace(".", "p")),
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
                    "Early stopping: no strict validation improvement for %d epochs (stopped after epoch %d, best val %.6f)."
                    % (int(early_stop_patience), ne, best_val)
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
