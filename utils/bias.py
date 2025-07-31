import pandas as pd
import numpy as np
import os

def feature_interpolation_contamination(df, target_class_label, source_class_label, contamination_ratio, mixup_alpha=0.5):
    """
    通过“特征插值法 (Mixup)”构造真正模糊的边界样本。

    此方法将一部分 target_class_label 样本的数值型特征，替换为它自身与一个
    source_class_label 样本特征的加权平均值。
    这能创造出在决策边界上的样本，以验证保形预测的性能。

    Args:
        df (pd.DataFrame): 原始 DataFrame。
        target_class_label (str): 目标类别。
        source_class_label (str): 来源类别。
        contamination_ratio (float): 污染比例。
        mixup_alpha (float): Mixup的alpha参数，控制混合程度。
                           alpha越大，混合越趋近于50/50，样本越模糊。
                           建议值：0.2 (轻微混合), 0.5 (中等), 2.0 (强烈混合)。

    Returns:
        pd.DataFrame: 一个包含模糊边界样本的新 DataFrame。
    """
    contaminated_df = df.copy()

    # 1. 识别数值型特征列，插值只能在这些列上进行
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    
    # 2. 获取A类和B类样本的索引
    indices_a = df.index[df['label'] == target_class_label]
    indices_b = df.index[df['label'] == source_class_label]

    if len(indices_a) == 0 or len(indices_b) == 0:
        print(f"警告: 类别 '{target_class_label}' 或 '{source_class_label}' 样本不足，跳过污染。")
        return contaminated_df

    # 3. 选择要进行插值污染的“受害者”
    n_to_contaminate = int(len(indices_a) * contamination_ratio)
    if n_to_contaminate == 0:
        return contaminated_df
    victim_indices = np.random.choice(indices_a, size=n_to_contaminate, replace=False)

    print(f"准备对 {len(victim_indices)} 个 '{target_class_label}' 样本进行特征插值污染...")

    # 4. 执行插值污染
    for victim_index in victim_indices:
        # 从B类中随机选择一个“源”样本
        source_index = np.random.choice(indices_b)
        
        # 从Beta分布中抽取混合系数lambda
        # alpha越大，lambda越倾向于0.5
        lmbda = np.random.beta(mixup_alpha, mixup_alpha)
        
        # 提取A和B的数值特征
        features_a = df.loc[victim_index, numeric_cols].values
        features_b = df.loc[source_index, numeric_cols].values
        
        # 计算插值后的新特征
        new_features = lmbda * features_a + (1 - lmbda) * features_b
        
        # 将新特征写回DataFrame
        contaminated_df.loc[victim_index, numeric_cols] = new_features
    
    print("特征插值污染完成。")
    return contaminated_df

# --- 主程序执行部分 ---
if __name__ == "__main__":
    name = "test"

    input_filepath = os.path.join('data', 'ISCXVPN', '1000',f'{name}.csv')

    output_filepath = os.path.join('data', 'ISCXVPN', '1000', f'{name}_bias.csv') # 新的输出文件名

    CLASS_A = 'VPN-traP2P'
    CLASS_B = 'VPN-Browse'
    CONTAMINATION_RATIO = 0.60
    # 设置Mixup的alpha参数，值越大混合越均匀（越模糊）
    MIXUP_ALPHA = 0.5

    print(f"--- 正在从 '{input_filepath}' 加载数据 ---")
    try:
        original_df = pd.read_csv(input_filepath)
        print("数据加载成功。")
    except FileNotFoundError:
        print(f"错误: 文件未找到 '{input_filepath}'。")
        exit()

    print("\n--- 开始执行特征插值污染 ---")
    final_polluted_df = feature_interpolation_contamination(
        df=original_df,
        target_class_label=CLASS_A,
        source_class_label=CLASS_B,
        contamination_ratio=CONTAMINATION_RATIO,
        mixup_alpha=MIXUP_ALPHA
    )

    if final_polluted_df is not None:
        print(f"\n--- 正在将插值污染后的数据保存到 '{output_filepath}' ---")
        final_polluted_df.to_csv(output_filepath, index=False)
        print("文件保存成功。")

        # 验证样本量和类别比例不变
        print("\n--- 数据一致性验证 ---")
        assert len(original_df) == len(final_polluted_df), "验证失败：总样本数不一致！"
        print("✅ 总样本数一致。")
        assert original_df['label'].value_counts().equals(final_polluted_df['label'].value_counts()), "验证失败：类别分布不一致！"
        print("✅ 类别分布一致。")
        print("\n实验设置成功，已生成真正的边界样本！")