#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
遍历 ISCXVPN2016 数据集下所有 NonVPN-PCAPs 与 VPN-PCAPs，
提取每个 pcap 的 flow 统计，并生成对应的 MFR 图像，
保存到 flow/ 和 MFR/ 目录下，子目录名与原始类别一一对应。
"""

import argparse
import binascii
from glob import glob
import logging
import pickle
from collections import Counter, defaultdict
from pathlib import Path
import os
import numpy as np
import pandas as pd
from PIL import Image
from scapy.layers.dns import DNS
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.utils import PcapNgReader, PcapReader
from tqdm import tqdm

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# 单文件处理 & 遍历
# -----------------------------------------------------------------------------

def find_pcaps(root: Path):
    """在 NonVPN-PCAPs 与 VPN-PCAPs 下递归查找所有 pcap/pcapng"""
    paths = []
    for sub in ("NonVPN-PCAPs", "VPN-PCAPs"):
        base = root / sub
        if not base.exists():
            continue
        paths += list(base.rglob("*.pcap*"))
    return paths


def compute_flow_features(flows: dict,
                          label_map: dict,
                          iat_thresh: float = 1.0  # s，定义 active/idle 切分阈值
                         ) -> pd.DataFrame:
    """  
    flows: {flow_key: [pkt, ...]}  
    label_map: { flow_key: label }（可选，用于给每个 flow 打标）  
    返回 DataFrame，每行一个 flow 的特征向量。  
    """
    records = []
    for flow_key, pkts in flows.items():
        # 提取五元组和原始标签
        src, dst, sport, dport, proto = flow_key
        label = label_map.get(flow_key, None) if label_map else None

        # === 时间和包长 ===
        times = np.array([float(pkt.time) for pkt in pkts], dtype=np.float64)
        sizes = np.array([len(pkt) for pkt in pkts], dtype=np.float32)
        duration = float(times.max() - times.min())
        avg_pkt_size = float(sizes.mean())

        # === 方向划分：forward/backward ===
        fwd_mask = np.array([
            (pkt.haslayer(IP) and pkt[IP].src == src and pkt[IP].dst == dst) or
            (pkt.haslayer(IPv6) and pkt[IPv6].src == src and pkt[IPv6].dst == dst)
            for pkt in pkts
        ])
        bwd_mask = ~fwd_mask



        # === IAT 计算 ===
        # 对两方向分别排序时间，算差分
        def compute_iat(mask):
            t = np.sort(times[mask])
            if len(t) < 2:
                return np.array([0.0])
            return np.diff(t)
        fiat = compute_iat(fwd_mask)   # forward IAT
        biat = compute_iat(bwd_mask)   # backward IAT
        flow_iat = np.diff(np.sort(times))  # 全部包的 IAT

        # === 统计量工具 ===
        def stats(x: np.ndarray):
            if len(x) == 0:
                return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "total": 0.0}
            return {
                "min": float(np.min(x)),
                "max": float(np.max(x)),
                "mean": float(np.mean(x)),
                "std":  float(np.std(x)),
                "total": float(np.sum(x))
            }

        s_f = stats(fiat)
        s_b = stats(biat)
        s_all = stats(flow_iat)

        # === 速率 ===
        pkts_per_s = len(pkts) / duration if duration>0 else 0.0
        bytes_per_s = sizes.sum() / duration if duration>0 else 0.0

        # === Active / Idle 计算 ===
        # 把 flow_iat 与阈值比较，连续小于阈值段为“active”，连续大于阈值段为“idle”
        segments = flow_iat > iat_thresh
        if len(segments) == 0:
            active_durs = []
            idle_durs = []
        else:
            changes = np.flatnonzero(segments[1:] != segments[:-1]) + 1
            bounds = np.concatenate(([0], changes, [len(flow_iat)]))
            active_durs = []
            idle_durs = []
            for i in range(len(bounds)-1):
                seg = flow_iat[bounds[i]:bounds[i+1]]
                seg_dur = np.sum(seg)
                # 防止 bounds[i] 越界
                if bounds[i] >= len(segments):
                    continue
                if segments[bounds[i]]:  # True 表示 idle 段
                    idle_durs.append(seg_dur)
                else:
                    active_durs.append(seg_dur)

        sa = stats(np.array(active_durs) if active_durs else np.array([0.0]))
        si = stats(np.array(idle_durs)   if idle_durs   else np.array([0.0]))

        # === 额外特征 ===
        cov_iat = float(s_all["std"] / s_all["mean"]) if s_all["mean"]>0 else 0.0
        active_idle_ratio = (np.sum(active_durs) / np.sum(idle_durs)
                             if np.sum(idle_durs)>0 else 0.0)
        burstiness_rate = len(active_durs) / duration if duration>0 else 0.0

        # === 汇总一行 ===
        row = {
            "src": src, "dst": dst, "sport": sport, "dport": dport, "proto": proto,
            "duration": duration,
            "total_fiat": s_f["total"], "min_fiat": s_f["min"], "max_fiat": s_f["max"],
            "mean_fiat": s_f["mean"],   "std_fiat":  s_f["std"],
            "total_biat": s_b["total"], "min_biat": s_b["min"], "max_biat": s_b["max"],
            "mean_biat": s_b["mean"],   "std_biat":  s_b["std"],
            "min_flowiat": s_all["min"], "max_flowiat": s_all["max"],
            "mean_flowiat": s_all["mean"], "std_flowiat": s_all["std"],
            "flowPktsPerSecond": pkts_per_s,
            "flowBytesPerSecond": bytes_per_s,
            "min_active": sa["min"], "mean_active": sa["mean"],
            "max_active": sa["max"], "std_active": sa["std"],
            "min_idle":   si["min"], "mean_idle":   si["mean"],
            "max_idle":   si["max"], "std_idle":   si["std"],
            "average_pkt_size": avg_pkt_size,
            "cov_iat": cov_iat,
            "active_idle_ratio": active_idle_ratio,
            "burstiness_rate": burstiness_rate,
            "label": label
        }
        records.append(row)

    df = pd.DataFrame.from_records(records)
    return df


# -----------------------------------------------------------------------------
# Flow & MFR 处理函数
# -----------------------------------------------------------------------------


def is_browsing(flow_key):
    """官方定义：HTTPS（TCP + 443）即为浏览流"""
    _, _, sport, dport, proto = flow_key
    return proto == "TCP" and 443 in (sport, dport)

def extract_flows(pcap_path: Path) -> dict:
    """从一个 pcap/pcapng 文件提取五元组 flow → [Packet,…]"""
    try:
        reader = PcapReader(str(pcap_path))
        packets = reader.read_all()
    except Exception:
        reader = PcapNgReader(str(pcap_path))
        packets = reader.read_all()

    flows = defaultdict(list)
    for pkt in packets:
        if pkt.haslayer(IP):
            src, dst = pkt[IP].src, pkt[IP].dst
        elif pkt.haslayer(IPv6):
            src, dst = pkt[IPv6].src, pkt[IPv6].dst
        else:
            continue

        if pkt.haslayer(TCP) and getattr(pkt[TCP], "load", None) is not None:
            sport, dport, proto = pkt[TCP].sport, pkt[TCP].dport, "TCP"
        elif pkt.haslayer(UDP) and not pkt.haslayer(DNS):
            sport, dport, proto = pkt[UDP].sport, pkt[UDP].dport, "UDP"
        else:
            continue

        flows[(src, dst, sport, dport, proto)].append(pkt)
    return flows

def flow_to_mfr_image(packets, max_pkts=5):
    """把一个 flow 的前 max_pkts 包编码成 40×40 灰度图"""
    data = []
    for pkt in packets[:max_pkts]:
        if pkt.haslayer(IP):
            hdr = bytes(pkt[IP])
        elif pkt.haslayer(IPv6):
            hdr = bytes(pkt[IPv6])
        else:
            continue

        hdr_hex = binascii.hexlify(hdr).decode()
        try:
            raw_hex = binascii.hexlify(bytes(pkt['Raw'])).decode()
            hdr_hex = hdr_hex.replace(raw_hex, "")
        except Exception:
            raw_hex = ""

        hdr_hex    = hdr_hex.ljust(160, '0')[:160]
        payload_hex = raw_hex.ljust(480, '0')[:480]
        data.append(hdr_hex + payload_hex)

    while len(data) < max_pkts:
        data.append('0' * 640)

    full_hex = ''.join(data)
    arr = np.fromiter((int(full_hex[i:i+2], 16)
                       for i in range(0, len(full_hex), 2)), dtype=np.uint8)
    return Image.fromarray(arr.reshape((40, 40)))

def process_pcap(pcap_path: Path, out_flow: Path, out_mfr: Path):
    """
    对单个 pcap 文件：
      1) 拆分出所有 HTTPS 浏览流，保存到 flow/[VPN-]Browsing 与 MFR/[VPN-]Browsing
      2) 其余流，按原始目录保存到 flow/[VPN-]<Category> 与 MFR/[VPN-]<Category>
    """
    # 判断是否 VPN
    is_vpn = "VPN-PCAPs" in pcap_path.parts

    # 1. 读取所有流
    flows = extract_flows(pcap_path)

    # 2. 拆分浏览流（HTTPS）和其它流
    browse = {k: v for k, v in flows.items() if is_browsing(k)}
    others = {k: v for k, v in flows.items() if k not in browse}

    # 3. 浏览流保存目录，带上 VPN 前缀
    browse_cat = f"{'VPN-' if is_vpn else ''}Browsing"
    b_flow_dir = out_flow / browse_cat
    b_mfr_dir  = out_mfr  / browse_cat / pcap_path.stem
    b_flow_dir.mkdir(parents=True, exist_ok=True)
    b_mfr_dir.mkdir(parents=True, exist_ok=True)

    # 保存浏览流的 flow pickle
    b_pickle = b_flow_dir / f"{pcap_path.stem}.p"
    if not b_pickle.exists():
        pickle.dump(Counter({k: len(v) for k, v in browse.items()}),
                    open(b_pickle, "wb"))

    # 4. 其余流按原文件夹分类保存
    subcat  = pcap_path.parent.name              # 原始子文件夹名
    cat     = f"{'VPN-' if is_vpn else ''}{subcat}"
    o_flow_dir = out_flow / cat
    o_mfr_dir  = out_mfr  / cat / pcap_path.stem
    o_flow_dir.mkdir(parents=True, exist_ok=True)
    o_mfr_dir.mkdir(parents=True, exist_ok=True)

    o_pickle = o_flow_dir / f"{pcap_path.stem}.p"
    if not o_pickle.exists():
        pickle.dump(Counter({k: len(v) for k, v in others.items()}),
                    open(o_pickle, "wb"))

    # ---------------------------------------------------------------------
    # Save exactly one image per flow, using the same global idx that
    # compute_flow_features() will see.  This keeps CSV rows and images aligned.
    # ---------------------------------------------------------------------
    for idx, (flow_key, pkts) in enumerate(flows.items()):
        dst_dir = b_mfr_dir if flow_key in browse else o_mfr_dir
        flow_to_mfr_image(pkts).save(dst_dir / f"flow_{idx}.png")

    logging.info(
        f"已处理 {pcap_path.name}，浏览流({browse_cat}) {len(browse)} 条，"
        f"其它流({cat}) {len(others)} 条"
    )

# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="生成数据集的 flow pickle 和 MFR 图像"
    )
    parser.add_argument(
        "--data_root", type=Path, default="/home/icdm/code/trafficCOOP/YaTC/data/ISCXVPN2016",
        help="根目录, 输出根目录 (default: <data_root>/flow & <data_root>/MFR)"
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="输出 DEBUG 日志"
    )
    args = parser.parse_args()

    # 日志配置
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    data_root = args.data_root.resolve()
    out_flow = args.data_root.resolve() /"OUT"/ "FLOW"
    out_mfr  = args.data_root.resolve() /"OUT"/ "MFR" 
    feature_out_dir = data_root /"OUT"/"vpn_csv"
    csv_files = glob(f"{feature_out_dir}/*.csv")
    if not os.path.exists(out_flow):
        pcaps = find_pcaps(data_root)
        logging.info(f"共发现 {len(pcaps)} 个 pcap 文件，开始处理…")

        for pcap_path in tqdm(pcaps, desc="总体进度"):
            process_pcap(pcap_path, out_flow, out_mfr)
            flows = extract_flows(pcap_path)
            # 拆分浏览流和其他流
            browse = {k: v for k, v in flows.items() if is_browsing(k)}
            others = {k: v for k, v in flows.items() if k not in browse}
            browse_cat = f"{'VPN-' if 'VPN-PCAPs' in pcap_path.parts else ''}Browsing"
            cat = f"{'VPN-' if 'VPN-PCAPs' in pcap_path.parts else ''}{pcap_path.parent.name}"
            # 构建 label_map，区分浏览流和其他流
            label_map = {}
            # 浏览流标签
            for flow_key in browse.keys():
                label_map[flow_key] = browse_cat
            # 其他流标签
            for flow_key in others.keys():
                label_map[flow_key] = cat
            df_features = compute_flow_features(flows, label_map)
            feature_out_dir.mkdir(exist_ok=True, parents=True)
            df_features.to_csv(feature_out_dir / f"{pcap_path.stem}_features.csv", index=False)

        logging.info("全部处理完毕！")

    dfs = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        pcap_stem = csv_path.split('/')[-1].replace('_features.csv', '')
        df['flow_id'] = [f"{pcap_stem}_{idx}" for idx in range(len(df))]
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)
    all_df.insert(0, 'flow_id', all_df.pop('flow_id'))
    all_df.to_csv(f'{feature_out_dir.parent}/vpn_data.csv', index=False) # 'vpn_data' 'nonvpn_data' 'all_data'
    print(all_df.info())
    print(set(all_df['label']))
if __name__ == "__main__":
    main()

