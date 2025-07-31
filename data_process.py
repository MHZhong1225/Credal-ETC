import os
import pandas as pd

def train_val_test(df,sample_per_class=1000,splits=(0.4, 0.1, 0.5),output_prefix=''):
    # 1. 每类采样sample_per_class条，若不足自动全取
    def stratified_sample(x):
        n = min(len(x), sample_per_class)
        return x.sample(n=n, random_state=42)
    sampled_df = (
        df.groupby('label', group_keys=False)
          .apply(stratified_sample)
          .reset_index(drop=True)
    )
    print('各类别采样数：')
    print(sampled_df['label'].value_counts())

    # 2. 切分
    train_list, val_list, test_list = [], [], []
    s_train, s_val, s_test = splits
    for label, group in sampled_df.groupby('label'):
        group = group.sample(frac=1, random_state=42).reset_index(drop=True)
        n = len(group)
        n_train = int(n * s_train)
        n_val = int(n * s_val)
        n_test = n - n_train - n_val  # 剩下的
        train_list.append(group.iloc[:n_train])
        val_list.append(group.iloc[n_train:n_train + n_val])
        test_list.append(group.iloc[n_train + n_val:])

    train_df = pd.concat(train_list, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    val_df   = pd.concat(val_list, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    test_df  = pd.concat(test_list, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    print('\ntrain/val/test分布：')
    for name, df_ in zip(['Train', 'Val', 'Test'], [train_df, val_df, test_df]):
        print(f'{name}集样本数: {len(df_)}')
    save_path = f'{output_prefix}/{sample_per_class}'
    os.makedirs(save_path, exist_ok=True)
    train_df.to_csv(f'{save_path}/train.csv', index=False)
    val_df.to_csv(f'{save_path}/val.csv', index=False)
    test_df.to_csv(f'{save_path}/test.csv', index=False)

if __name__ == '__main__':
    datasets = "ISCXTor" #ISCXVPN ISCXnonVPN ISCXTor USTCTFC
    output_prefix = f'/home/icdm/code/Credal-ETC/data/{datasets}'
    df = pd.read_csv(f'{output_prefix}/CSVs/features.csv') # 'vpn_data' 'nonvpn_data' 'all_data'
    shot=3000
    print(f'总样本数: {len(df)}, 原始类别分布：')
    print(df['label'].value_counts())
    train_val_test(df, sample_per_class=shot, splits=(0.5,0.1,0.4),output_prefix=output_prefix)
