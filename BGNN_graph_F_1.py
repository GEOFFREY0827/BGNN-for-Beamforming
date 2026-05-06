import numpy as np
import random
import torch
import math
import torch.nn as nn
from torch.nn import Sequential as Seq, Linear as Lin, ReLU, Sigmoid, Tanh, BatchNorm1d as BN, ReLU6 as ReLU6, Softmax as Soft
from BGNN_global_value import *

########################################################################################################################digital precoding采取optimal solution structure############################################
device_num = device_num_get()

def MLP(channels, batch_norm=True):
    return Seq(*[
        Seq(Lin(channels[i - 1], channels[i]).double().to(device =device_num), ReLU().double().to(device =device_num))
        for i in range(1, len(channels))
    ])

class User_message_generate(nn.Module):                                                                                 # 2*num_ant_per_chain + num_M + 2 -> M
    def __init__(self, num_ant_per_chain, user_channel, num_M, operation = 'mean'):
        super(User_message_generate, self).__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.user_channel = user_channel
        self.mlp = MLP(user_channel)
        self.mlp = Seq(*[self.mlp, Seq(Lin(user_channel[len(user_channel) - 1], num_M).double().to(device =device_num), Tanh().double().to(device =device_num))])

    def forward(self, D, B, H):
        batch_size, num_user, num_ant_2 = H.size()
        num_ant = int(num_ant_2 / 2)
        num_rf = B.shape[1]
        apc = self.num_ant_per_chain
        B_norm = torch.sum(B, dim=1)
        H_r = H[:, :, :num_ant].reshape(batch_size, num_user, num_rf, apc)
        H_i = H[:, :, num_ant:num_ant_2].reshape(batch_size, num_user, num_rf, apc)
        D_exp = D.unsqueeze(2).expand(batch_size, num_user, num_rf, 2).permute(1, 2, 0, 3).reshape(
            num_user * num_rf * batch_size, 2
        )
        B_exp = B_norm.unsqueeze(2).expand(batch_size, num_user, num_rf, self.num_M).permute(1, 2, 0, 3).reshape(
            num_user * num_rf * batch_size, self.num_M
        )
        H_r_exp = H_r.permute(1, 2, 0, 3).reshape(num_user * num_rf * batch_size, apc)
        H_i_exp = H_i.permute(1, 2, 0, 3).reshape(num_user * num_rf * batch_size, apc)
        data_input = torch.cat([D_exp, B_exp, H_r_exp, H_i_exp], dim=1)
        data_output = self.mlp(data_input)
        output = data_output.view(num_user, num_rf, batch_size, self.num_M).permute(2, 0, 1, 3)
        return output



class Antenna_message_generate(nn.Module):                                                                              #4*num_ant_per_chain + num_M -> num_M
    def __init__(self, num_ant_per_chain, antenna_channel, num_M, operation = 'mean'):
        super(Antenna_message_generate, self).__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.antenna_channel = antenna_channel
        self.mlp = MLP(antenna_channel)
        self.mlp = Seq(*[self.mlp, Seq(Lin(antenna_channel[len(antenna_channel) - 1], num_M).double().to(device =device_num), Tanh().double().to(device =device_num))])

    def forward(self, C, F, H):
        batch_size, num_user, num_ant_2 = H.size()
        num_ant = int(num_ant_2/2)
        num_rf = F.shape[2]
        apc = self.num_ant_per_chain
        C_norm = torch.sum(C, dim=1)
        H_r = H[:, :, :num_ant].reshape(batch_size, num_user, num_rf, apc)
        H_i = H[:, :, num_ant:num_ant_2].reshape(batch_size, num_user, num_rf, apc)
        F_blk = F.permute(0, 2, 1).unsqueeze(2).expand(batch_size, num_rf, num_user, 2 * apc)
        C_blk = C_norm.unsqueeze(2).expand(batch_size, num_rf, num_user, self.num_M)
        F_sn = F_blk.permute(1, 2, 0, 3).reshape(num_rf * num_user * batch_size, 2 * apc)
        C_sn = C_blk.permute(1, 2, 0, 3).reshape(num_rf * num_user * batch_size, self.num_M)
        H_r_sn = H_r.permute(2, 1, 0, 3).reshape(num_rf * num_user * batch_size, apc)
        H_i_sn = H_i.permute(2, 1, 0, 3).reshape(num_rf * num_user * batch_size, apc)
        data_input = torch.cat([F_sn, C_sn, H_r_sn, H_i_sn], dim=1)
        data_output = self.mlp(data_input)
        output = data_output.view(num_rf, num_user, batch_size, self.num_M).permute(2, 0, 1, 3)
        return output

class Analogue_update(nn.Module):                                                                                       #2*num_M -> 2*num_ant_per_chain
    def __init__(self, num_ant_per_chain, analogue_channel, num_M, operation = 'mean'):
        super(Analogue_update, self).__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.analogue_channel = analogue_channel
        self.mlp = MLP(analogue_channel)
        self.mlp = Seq(*[self.mlp, Seq(Lin(analogue_channel[len(analogue_channel) - 1], 2 * num_ant_per_chain).double().to(device =device_num), Tanh().double().to(device =device_num))])
        self.weight_1 = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.weight_1.data.fill_(1.0)

    def forward(self, C, F, F_0):
        batch_size = C.shape[0]
        num_rf = C.shape[2]
        C_norm = torch.sum(C, dim=1)
        data_input = torch.cat([C_norm, F.permute(0, 2, 1)], dim=-1).reshape(batch_size * num_rf, self.analogue_channel[0])
        data_output = self.mlp(data_input)
        F_temp_1 = data_output.view(batch_size, num_rf, 2 * self.num_ant_per_chain).permute(0, 2, 1)
        w = self.weight_1.to(dtype=F_temp_1.dtype, device=F_temp_1.device)
        F_temp = F_temp_1 + w * F_0
        F_2 = torch.abs(F_temp[:, np.arange(0, self.num_ant_per_chain), :] + 1j * F_temp[:, np.arange(0, self.num_ant_per_chain) + self.num_ant_per_chain, :])
        F_3 = torch.cat([F_2, F_2], dim=1)
        F_4 = F_temp / F_3
        return F_4

class Digital_update(nn.Module):                                                                                        #2*num_M -> 2
    def __init__(self, digital_channel, num_M, operation = 'mean'):
        super(Digital_update, self).__init__()
        self.num_M = num_M
        self.digital_channel = digital_channel
        self.mlp = MLP(digital_channel)
        self.mlp = Seq(*[self.mlp, Seq(Lin(digital_channel[len(digital_channel) - 1], 2).double().to(device =device_num), Sigmoid().double().to(device =device_num))])

    def forward(self, D, B, P_pow_normalized, D_0):
        batch_size = B.shape[0]
        num_user = B.shape[2]
        B_norm = torch.sum(B, dim=1)
        data_input = torch.cat([D, B_norm], dim=-1).reshape(batch_size * num_user, self.digital_channel[0])
        dat_output = self.mlp(data_input)
        D_temp = dat_output.view(batch_size, num_user, 2)
        D_sum = torch.sum(D_temp, dim=1, keepdim=True)
        D_out = P_pow_normalized * (D_temp / D_sum)
        return D_out

def W_generate(C):                                                                                                      #to generate W and M from C and B, respectively

    batch_size, size_1, size_2, num_M = C.size()
    sum_rf = torch.sum(C, dim=2)
    W = torch.cat([C, sum_rf.unsqueeze(2) - C], dim=-1)

    return W

def generalBF_generate(D, H, F_1, num_ant_per_chain):                                                                                         #to generate digital beamforming matrix from D

    batch_size, num_user, num_ant = H.shape
    num_rf = F_1.shape[2]
    apc = num_ant_per_chain
    device = H.device
    dtype_c = torch.complex128
    F = torch.zeros(batch_size, num_ant, num_rf, dtype=dtype_c, device=device)
    for nr in range(num_rf):
        F[:, nr * apc : (nr + 1) * apc, nr] = F_1[:, :, nr]

    temp_H = torch.bmm(H, F)
    L = num_rf
    eye = torch.eye(L, dtype=dtype_c, device=device).unsqueeze(0).expand(batch_size, L, L)
    wq = D[:, :, 1]
    rank_sum = torch.einsum('bk,bkl,bkm->blm', wq, temp_H.conj(), temp_H)
    noise_mat = eye + rank_sum
    rhs = temp_H.conj().permute(0, 2, 1)
    upper_all = torch.linalg.solve(noise_mat, rhs)
    norms = torch.linalg.vector_norm(upper_all, dim=1)
    scale = torch.sqrt(D[:, :, 0]) / norms
    V_1 = upper_all * scale.unsqueeze(1)

    return F, V_1

class BiGraph_net_F_1(nn.Module):
    def __init__(self, num_ant_per_chain, num_M, num_iter, P_pow, channel):                                            #__init__()写成__int__()会报错多余参数
        super(BiGraph_net_F_1, self).__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.P_pow = P_pow
        self.num_iter = num_iter
        self.user_channel = channel[0, :]
        self.antenna_channel = channel[1, :]
        self.analogue_channel = channel[2, :]
        self.digital_channel = channel[3, :]
        self.C_func = User_message_generate(self.num_ant_per_chain, self.user_channel, num_M)
        self.B_func = Antenna_message_generate(self.num_ant_per_chain, self.antenna_channel, num_M)
        self.F_func = Analogue_update(num_ant_per_chain, self.analogue_channel, num_M)
        self.D_func = Digital_update(self.digital_channel, num_M)

    def forward(self, H, F_1, num_rf, P_pow=None):
        """
        P_pow: 可选发射功率（线性域，与 10^(SNR_dB/10) 一致）。若为 None 则使用构造时的 self.P_pow。
        """
        batch_size, num_user, num_ant_2 = H.shape
        num_ant = int(num_ant_2/2)
        apc = self.num_ant_per_chain
        P = float(self.P_pow if P_pow is None else P_pow)

        D = (P/(num_user*self.num_ant_per_chain)) * torch.ones([batch_size, num_user, 2]).to(device =device_num)
        D_0 = D
        F_init = torch.stack([F_1[:, nr * apc : (nr + 1) * apc, nr] for nr in range(num_rf)], dim=2)
        F = torch.cat([F_init.real, F_init.imag], dim=1)

        F_0 = F
        B = torch.randn([batch_size, num_rf, num_user, self.num_M]).to(device =device_num)
        Rate_iter = torch.zeros([batch_size, 2, self.num_iter]).to(device =device_num)
        for ni in np.arange(0, self.num_iter):
            C = self.C_func(D, B, H)
            F = self.F_func(C, F, F_0)
            Rate_1 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)[2]
            Rate_iter[:, 0, ni] = Rate_1.squeeze()
            B = self.B_func(C, F, H)
            D = self.D_func(D, B, P/self.num_ant_per_chain, D_0)
            F_2, V, Rate_2 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)
            Rate_iter[:, 1, ni] = Rate_2.squeeze()
        return F_2, V, Rate_iter, D

def Sum_rate_cal(H, F, D, num_ant_per_chain, num_ant, num_ant_2):

    F_c = F[:, np.arange(0, num_ant_per_chain), :] + 1j * F[:, np.arange(0, num_ant_per_chain) + num_ant_per_chain,:]
    F_temp = F_c.type(torch.complex128)
    H_1 = H[:, :, 0:num_ant] + 1j * H[:, :, num_ant:num_ant_2]
    F_1, V = generalBF_generate(D, H_1, F_temp, num_ant_per_chain)
    a = Sum_rate(H_1, F_1, V)

    return F_1, V, a


def Sum_rate(H, F, V):

    temp = torch.abs(torch.matmul(torch.matmul(H, F), V)) ** 2
    signal_power = torch.diagonal(temp, dim1=-2, dim2=-1)
    signal_noise_power = temp.sum(dim=-1)
    denom = (signal_noise_power - signal_power + 1).clamp_min(1e-30)
    per_user = torch.log2(1.0 + signal_power / denom)
    Rate = per_user.sum(dim=-1, keepdim=True)
    return Rate
