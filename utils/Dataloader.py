from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import os
import numpy as np

class MRFDataset(Dataset):
    """
    自定义数据集，用于从CSV文件和对应的图片文件夹加载数据。
    """
    def __init__(self, df: pd.DataFrame, mfr_root: str, transform=None, soft_labels: np.ndarray | None = None):
        self.df = df.reset_index(drop=True)
        self.mfr_root = Path(mfr_root)
        self.transform = transform
        self.soft_labels = soft_labels  # shape (N, K) or None
        # 从DataFrame动态创建 label -> index 的映射
        self.class_to_idx = {label: idx for idx, label in enumerate(sorted(self.df['label'].unique()))}
        self.classes = list(self.class_to_idx.keys())
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        label = row['label']
        flow_id = row['flow_id']
        
        # 根据规则拼接图片路径
        pcap_stem, img_idx = flow_id.rsplit('_', 1)
        img_path = self.mfr_root / label / pcap_stem / f"flow_{img_idx}.png"
        
        try:
            image = Image.open(img_path).convert("L")  # 转为灰度图
        except FileNotFoundError:
            print(f"Error: Image not found at {img_path}")
            # 返回一个占位符或抛出异常
            return torch.zeros(1, 40, 40), -1  # 假设尺寸为40x40

        if self.transform:
            image = self.transform(image)
            
        label_idx = self.class_to_idx[label]
        if self.soft_labels is not None:
            lam = torch.from_numpy(self.soft_labels[idx]).float()
            return image, label_idx, lam  # 3‐tuple
        return image, label_idx           # 2‐tuple


def prepare_dataloaders(args):
    """准备训练、验证和测试的数据加载器"""
    transform = T.Compose([T.Resize((args.input_size, args.input_size)), T.ToTensor(), T.Normalize([0.5], [0.5]) # 归一化到[-1, 1]
    ])
    if args.nonvpn:
        few_shot = str(args.shot) + '/nonvpn/'
    else:
        few_shot = str(args.shot)
    train_df = pd.read_csv(os.path.join(args.data_path, few_shot, "train.csv"))
    val_df = pd.read_csv(os.path.join(args.data_path, few_shot, "val.csv"))
    test_df = pd.read_csv(os.path.join(args.data_path, few_shot, "test.csv"))
    # --- vvvvvv  新增的核心筛选逻辑 vvvvvv ---
    if args.target_classes:
        # print(f"Filtering dataset to only include classes: {args.target_classes}")
        
        # 筛选每一个DataFrame，只保留标签在目标列表中的行
        train_df = train_df[train_df['label'].isin(args.target_classes)].reset_index(drop=True)
        val_df = val_df[val_df['label'].isin(args.target_classes)].reset_index(drop=True)
        test_df = test_df[test_df['label'].isin(args.target_classes)].reset_index(drop=True)
        
        # print("Filtering complete.")
        if len(train_df) == 0:
            raise ValueError("No samples left in the training set after filtering. Please check your class names.")
    # --- ^^^^^^ 筛选逻辑结束 ^^^^^^ ---
    # ----- load & align soft labels by flow_id -----
    soft_train = None
    if not args.disable_soft:
        soft_csv_path = os.path.join(args.data_path, few_shot, "soft_labels.csv")
        if os.path.exists(soft_csv_path):
            soft_df = pd.read_csv(soft_csv_path)

            if "flow_id" not in soft_df.columns:
                raise RuntimeError("soft_labels.csv 缺少 flow_id 列，无法对齐软标签")

            merged = train_df.merge(soft_df, on="flow_id", how="left")
            sl_cols = [c for c in merged.columns if c.startswith("sl_") or c in soft_df.columns.difference(["flow_id"])]
            
            missing_mask = merged[sl_cols].isna().any(axis=1)
            num_missing  = missing_mask.sum()
            if num_missing:
                print(f"[DEBUG] {num_missing} / {len(merged)} flows missing soft labels")
                print("Examples:", merged.loc[missing_mask, "flow_id"].head())

            train_classes = sorted(train_df["label"].unique())
            try:
                col_order = [sl_cols.index(c) for c in train_classes]
            except ValueError as e:
                miss = [c for c in train_classes if c not in sl_cols]
                raise RuntimeError(f"soft_labels.csv 缺少类别列 {miss}") from e

            soft_train = merged.iloc[:, [merged.columns.get_loc(sl_cols[i]) for i in col_order]].to_numpy(dtype=np.float32)

            # sanity
            if soft_train.shape[0] != len(train_df):
                raise RuntimeError("soft_labels 行数与 train_df 不一致（merge 之后仍缺失）")

    # Split train dataset into train and calibration subsets
    calib_ratio = args.calib
    train_len   = int((1 - calib_ratio) * len(train_df))
    calib_len   = len(train_df) - train_len
    train_idx, calib_idx = torch.utils.data.random_split(range(len(train_df)), [train_len, calib_len], generator=torch.Generator().manual_seed(args.seed))

    train_sub_df = train_df.iloc[train_idx.indices].reset_index(drop=True)
    calib_sub_df = train_df.iloc[calib_idx.indices].reset_index(drop=True)

    if soft_train is not None:
        soft_train_sub = soft_train[train_idx.indices]
        soft_calib_sub = soft_train[calib_idx.indices]
    else:
        soft_train_sub = None
        soft_calib_sub = None

    dataset_train = MRFDataset(df=train_sub_df, mfr_root=args.mfr_root, transform=transform, soft_labels=soft_train_sub)
    dataset_calib = MRFDataset(df=calib_sub_df, mfr_root=args.mfr_root, transform=transform, soft_labels=soft_calib_sub)
    dataset_val   = MRFDataset(df=val_df,   mfr_root=args.mfr_root, transform=transform)  # no λ
    dataset_test  = MRFDataset(df=test_df,  mfr_root=args.mfr_root, transform=transform)  # no λ
    
    print(f"Train dataset size: {len(dataset_train)}")
    print(f"Calibration dataset size: {len(dataset_calib)}")
    print(f"Validation dataset size: {len(dataset_val)}")
    print(f"Test dataset size: {len(dataset_test)}")


    data_loader_train = DataLoader(dataset_train, batch_size=args.batch_size, num_workers=16,
                                   pin_memory=True, drop_last=True, collate_fn=_collate_with_optional_soft)
    data_loader_calib = DataLoader(dataset_calib, batch_size=args.batch_size,
                                shuffle=False, num_workers=16, pin_memory=True,
                                collate_fn=_collate_with_optional_soft)
    data_loader_val = DataLoader(dataset_val, batch_size=args.batch_size, num_workers=16,
                                 pin_memory=True, drop_last=False, collate_fn=_collate_with_optional_soft)
    data_loader_test = DataLoader(dataset_test, batch_size=args.batch_size, num_workers=16,
                                  pin_memory=True, drop_last=False, collate_fn=_collate_with_optional_soft)
    
    # 从训练数据集中获取类别列表
    class_names = dataset_train.classes
    
    # ===== 修改 return 行 =====
    return (data_loader_train, data_loader_calib,
            data_loader_val, data_loader_test, class_names)

def _collate_with_optional_soft(batch):
    if len(batch[0]) == 3:
        images, labels, lams = zip(*batch)
        return torch.stack(images), torch.tensor(labels), torch.stack(lams)
    else:  # val/test without soft label
        images, labels = zip(*batch)
        return torch.stack(images), torch.tensor(labels)
