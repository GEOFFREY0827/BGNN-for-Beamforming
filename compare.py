#!/usr/bin/env python3
"""
在 Baseline（BiGraph_net_F_1）下对比两个 .pth 权重。

对网格中的每个 (SNR_dB, K, M)：
  - K = num_user（用户数）
  - M = num_rf（RF 链数）；总发射天线数 N = num_ant_per_chain * M

同一批随机信道与 F_init 同时送入两个网络，保证公平对比。
需在 Baseline 目录下运行，或保证工作目录使 `BGNN_*` 模块可导入：

  cd Final_BGNN/Baseline
  python compare.py --pth_a PATH1 --pth_b PATH2 ...
  # SNR 含负数时可写 --snr-db=-10,-5,0,5,10；或 --snr-db -10,...（脚本会合并）
  # Bash 续行：行末的反斜杠后不能有空格，否则续行失败并可能产生空参数
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys

import numpy as np
import torch

# 以脚本所在目录为工作目录，便于导入 Baseline 内模块
_BASE = os.path.dirname(os.path.abspath(__file__))
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)
os.chdir(_BASE)

from BGNN_generate_channel import channel_generate, hidden_channel_generate_1
from BGNN_global_value import device_num_get
from BGNN_graph_F_1 import BiGraph_net_F_1
from BGNN_Train import F_init_generate, Sum_rate

device_num = device_num_get()


def _torch_map_location():
    """torch.load 的 map_location 不能传裸 int（如 0），需 device / 字符串。"""
    dn = device_num
    if isinstance(dn, int):
        if torch.cuda.is_available():
            return torch.device("cuda", dn)
        return torch.device("cpu")
    if isinstance(dn, str):
        return dn
    return dn


def _parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _drop_blank_argv_tokens(argv: list[str]) -> list[str]:
    """去掉空串或全空白项（常见于反斜杠续行后多余空格导致传入空 token）。"""
    if not argv:
        return argv
    return [argv[0]] + [a for a in argv[1:] if a.strip()]


def _fix_snr_db_argv(argv: list[str]) -> list[str]:
    """
    允许 `--snr-db -10,-5,0,5,10`：否则 argparse 会把以 `-` 开头的值当成新选项，
    从而报 `argument --snr-db: expected one argument`。
    """
    if not argv:
        return argv
    out = [argv[0]]
    i = 1
    while i < len(argv):
        if argv[i] == "--snr-db" and i + 1 < len(argv):
            nxt = argv[i + 1]
            if not nxt.startswith("--"):
                out.append(f"--snr-db={nxt}")
                i += 2
                continue
        out.append(argv[i])
        i += 1
    return out


def _preprocess_argv(argv: list[str]) -> list[str]:
    return _fix_snr_db_argv(_drop_blank_argv_tokens(argv))


def _try_parse_arch_from_pth_path(path: str) -> dict | None:
    """
    从常见文件名解析 numAntennaPerChain / numM / numIter，例如：
    ..._numAntennaPerChain_4_numM_4_numIter_5_...
    """
    base = os.path.basename(path)
    out = {}
    m1 = re.search(r"numAntennaPerChain_(\d+)", base)
    m2 = re.search(r"numM_(\d+)", base)
    m3 = re.search(r"numIter_(\d+)", base)
    if m1:
        out["num_ant_per_chain"] = int(m1.group(1))
    if m2:
        out["num_M"] = int(m2.group(1))
    if m3:
        out["num_iter"] = int(m3.group(1))
    return out if out else None


def _build_net(
    num_ant_per_chain: int,
    num_M: int,
    num_iter: int,
    P_pow_ref: float,
) -> BiGraph_net_F_1:
    hidden_channel = hidden_channel_generate_1(num_ant_per_chain, num_M).to(device=device_num)
    net = BiGraph_net_F_1(num_ant_per_chain, num_M, num_iter, P_pow_ref, hidden_channel)
    return net.to(device=device_num)


def _load_state(net: BiGraph_net_F_1, pth: str) -> None:
    loc = _torch_map_location()
    try:
        state = torch.load(pth, map_location=loc, weights_only=True)
    except TypeError:
        state = torch.load(pth, map_location=loc)
    except Exception:
        state = torch.load(pth, map_location=loc, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("load_state_dict 提示 — missing:", missing, "unexpected:", unexpected, file=sys.stderr)


@torch.no_grad()
def _eval_pair_same_channel(
    net_a: BiGraph_net_F_1,
    net_b: BiGraph_net_F_1,
    snr_db: float,
    num_user: int,
    num_ant: int,
    num_rf: int,
    batch_size: int,
    num_batches: int,
    seed0: int,
    num_cl: int,
    num_ray: int,
) -> tuple[float, float]:
    """返回 (mean_rate_a, mean_rate_b)，对 num_batches 个 batch 平均；每 batch 两网共用同一 H、F_init。"""
    P_pow = float(10.0 ** (snr_db / 10.0))
    ra_list = []
    rb_list = []
    net_a.eval()
    net_b.eval()
    for b in range(num_batches):
        s = int(seed0 + b)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
        H = channel_generate(batch_size, num_user, num_ant, num_cl=num_cl, num_ray=num_ray).to(
            device=device_num
        )
        Hf = torch.cat([H.real, H.imag], dim=2)
        F0 = F_init_generate(Hf, num_rf)
        Fa, Va, _, _ = net_a.forward(Hf, F0, num_rf, P_pow=P_pow)
        Fb, Vb, _, _ = net_b.forward(Hf, F0, num_rf, P_pow=P_pow)
        ra_list.append(torch.mean(Sum_rate(H, Fa, Va)).item())
        rb_list.append(torch.mean(Sum_rate(H, Fb, Vb)).item())
    return float(np.mean(ra_list)), float(np.mean(rb_list))


def main() -> None:
    ap = argparse.ArgumentParser(description="对比两个 Baseline BiGraph_net_F_1 权重（SNR × K × M）")
    ap.add_argument("--pth_a", required=True, help="第一个权重路径")
    ap.add_argument("--pth_b", required=True, help="第二个权重路径")
    ap.add_argument(
        "--tag_a",
        default="A",
        help="表格中模型 A 名称",
    )
    ap.add_argument("--tag_b", default="B", help="表格中模型 B 名称")
    ap.add_argument(
        "--snr-db",
        default="-10,-5,0,5,10",
        help="SNR（dB）列表，逗号分隔；含负数时建议 --snr-db=-10,-5,0,5,10",
    )
    ap.add_argument(
        "--k",
        default="4",
        help="用户数 K（num_user）列表，逗号分隔",
    )
    ap.add_argument(
        "--m",
        default="5",
        help="RF 链数 M（num_rf）列表，逗号分隔；N = num_ant_per_chain × M",
    )
    ap.add_argument("--num-ant-per-chain", type=int, default=None, help="每链天线数；默认从 pth 文件名推断或 4")
    ap.add_argument("--num-m", type=int, default=None, help="MLP 宽度 num_M；默认与 num_ant_per_chain 相同或从文件名推断")
    ap.add_argument("--num-iter", type=int, default=None, help="展开迭代次数；默认从文件名推断或 5")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-batches", type=int, default=40, help="每个设置下蒙特卡洛 batch 数")
    ap.add_argument("--seed", type=int, default=0, help="第一个 batch 的随机种子基值")
    ap.add_argument("--num-cl", type=int, default=5)
    ap.add_argument("--num-ray", type=int, default=2)
    ap.add_argument("--csv", default="", help="若给出路径，则写入 CSV")
    ap.add_argument(
        "--infer-arch-from",
        default="a",
        choices=("a", "b", "none"),
        help="从哪个 pth 文件名推断 num_ant_per_chain / num_M / num_iter（当对应参数未显式给出时）",
    )
    args = ap.parse_args(_preprocess_argv(sys.argv)[1:])

    inferred = None
    if args.infer_arch_from == "a":
        inferred = _try_parse_arch_from_pth_path(args.pth_a)
    elif args.infer_arch_from == "b":
        inferred = _try_parse_arch_from_pth_path(args.pth_b)

    num_ant_per_chain = args.num_ant_per_chain
    if num_ant_per_chain is None:
        if inferred and "num_ant_per_chain" in inferred:
            num_ant_per_chain = inferred["num_ant_per_chain"]
        else:
            num_ant_per_chain = 4

    num_M = args.num_m
    if num_M is None:
        if inferred and "num_M" in inferred:
            num_M = inferred["num_M"]
        else:
            num_M = num_ant_per_chain

    num_iter = args.num_iter
    if num_iter is None:
        if inferred and "num_iter" in inferred:
            num_iter = inferred["num_iter"]
        else:
            num_iter = 5

    P_pow_ref = 1.0
    net_a = _build_net(num_ant_per_chain, num_M, num_iter, P_pow_ref)
    net_b = _build_net(num_ant_per_chain, num_M, num_iter, P_pow_ref)
    _load_state(net_a, args.pth_a)
    _load_state(net_b, args.pth_b)

    snr_list = _parse_float_list(args.snr_db)
    k_list = _parse_int_list(args.k)
    m_list = _parse_int_list(args.m)

    rows = []
    print(
        f"架构: num_ant_per_chain={num_ant_per_chain}, num_M={num_M}, num_iter={num_iter} | "
        f"batch_size={args.batch_size}, num_batches={args.num_batches}"
    )
    print(f"{args.tag_a}: {args.pth_a}")
    print(f"{args.tag_b}: {args.pth_b}")
    print("SNR_dB\tK\tM(N_rf)\tN_ant\tR_A\tR_B\tR_A-R_B")

    for snr_db in snr_list:
        for K in k_list:
            for M in m_list:
                num_ant = num_ant_per_chain * M
                if num_ant % num_ant_per_chain != 0:
                    raise SystemExit("内部错误: N 应整除 num_ant_per_chain")
                ra, rb = _eval_pair_same_channel(
                    net_a,
                    net_b,
                    snr_db,
                    K,
                    num_ant,
                    M,
                    args.batch_size,
                    args.num_batches,
                    args.seed,
                    args.num_cl,
                    args.num_ray,
                )
                row = {
                    "snr_db": snr_db,
                    "K": K,
                    "M_rf": M,
                    "N_ant": num_ant,
                    "R_A": ra,
                    "R_B": rb,
                    "delta": ra - rb,
                }
                rows.append(row)
                print(
                    f"{snr_db:g}\t{K}\t{M}\t{num_ant}\t{ra:.6f}\t{rb:.6f}\t{ra - rb:+.6f}"
                )

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["snr_db", "K", "M_rf", "N_ant", "R_A", "R_B", "delta"],
            )
            w.writeheader()
            w.writerows(rows)
        print("已写入:", args.csv)


if __name__ == "__main__":
    main()
