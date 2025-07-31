import math

import torch
import torch.nn.functional as F
from scipy.optimize import linprog
from itertools import chain, combinations
import numpy as np
import matplotlib.pyplot as plt
import time
def sharpen_lams(lams_raw: torch.Tensor, T: float, eps: float = 1e-9) -> torch.Tensor:
    """Uses temperature scaling to sharpen soft labels (lams)."""
    if T <= 0:
        raise ValueError("Temperature T must be a positive number.")
    if T == 1.0:
        return lams_raw
    lams_raw = lams_raw + eps
    logits = torch.log(lams_raw)
    scaled_logits = logits / T
    lams_sharp = F.softmax(scaled_logits, dim=-1)
    return lams_sharp

def compute_credal_region_bounds(p_vector: np.ndarray, prob_thresh: float):
    """
    Solve   p · λ ≥ prob_thresh ,  Σ λ = 1 ,  0 ≤ λ ≤ 1
    to get per-class lower / upper bounds (underline / overline).

    Parameters
    ----------
    p_vector : np.ndarray  shape (K,)
        Soft-max probabilities for one sample.
    prob_thresh : float
        Conformal threshold found on the calibration set.

    Returns
    -------
    underline : np.ndarray  shape (K,)
    overline  : np.ndarray  shape (K,)
    """
    K = len(p_vector)
    A_ub, b_ub = [-p_vector], [-prob_thresh]      #  p·λ ≥ τ  ⇔  -p·λ ≤ -τ
    A_eq, b_eq = [np.ones(K)], [1.0]
    bounds = (0.0, 1.0)

    underline = np.zeros(K)
    overline  = np.zeros(K)

    for k in range(K):
        # ----- minimise λ_k -----
        c_min = np.zeros(K)
        c_min[k] = 1.0
        res_min = linprog(c=c_min,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method="highs")
        if not res_min.success:
            raise ValueError("Infeasible credal LP (lower)")
        underline[k] = res_min.fun

        # ----- maximise λ_k  (⇒  minimise −λ_k) -----
        c_max = np.zeros(K)
        c_max[k] = -1.0
        res_max = linprog(c=c_max,
                          A_ub=A_ub, b_ub=b_ub,
                          A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds,
                          method="highs")
        if not res_max.success:
            raise ValueError("Infeasible credal LP (upper)")
        overline[k] = -res_max.fun

    return underline, overline

def compute_ihds_from_bounds(underline_lambdas, overline_lambdas, delta):
    """Computes the Imprecise Highest Density Set (IHDS) from probability bounds."""
    K = len(underline_lambdas)
    all_labels = np.arange(K)
    all_subsets = list(chain.from_iterable(combinations(all_labels, r) for r in range(1, K + 1)))

    valid_sets = []
    for subset in all_subsets:
        A = np.array(subset)
        A_complement = np.setdiff1d(all_labels, A)
        lower_prob_A = max(np.sum(underline_lambdas[A]), 1 - np.sum(overline_lambdas[A_complement]))
        if lower_prob_A >= 1 - delta:
            valid_sets.append(A)

    if not valid_sets:
        return np.array([np.argmax(underline_lambdas)])

    min_size = min(len(s) for s in valid_sets)
    smallest_valid_sets = [s for s in valid_sets if len(s) == min_size]

    best_set = None
    max_lower_prob = -1
    for s in smallest_valid_sets:
        s_complement = np.setdiff1d(all_labels, s)
        prob = max(np.sum(underline_lambdas[s]), 1 - np.sum(overline_lambdas[s_complement]))
        if prob > max_lower_prob:
            max_lower_prob = prob
            best_set = s
            
    return best_set


@torch.no_grad()
def compute_conformal_metrics_with_credal_region(model, args, calibration_loader, test_loader, device):
    """
    Credal-IHDS CP  —— 带二分阈值搜索，兼顾可行性与集合大小
    """
    model.eval()
    alpha, delta, T = args.alpha_cp, args.delta_ihds, args.sharpen

    # ---------- 1. 校准：先得到 e -------------
    e_list = []
    for x, _, lams_raw in calibration_loader:
        x = x.to(device)
        lams = sharpen_lams(lams_raw.float().to(device), T).cpu()
        # lams = 1
        p   = torch.softmax(model(x), dim=1).cpu()
        e_list.extend((p * lams).sum(dim=1).numpy())         # e = p·λ  (higher = better)

    # ---------- 2. 使用分位数 τ ----------
    e_arr = np.array(e_list)
    q = math.ceil((len(e_arr)+1)*(1-alpha))/len(e_arr)
    tau = np.quantile(e_arr, q, method="lower")
    prob_thresh = tau
    print(f"[calib] τ = {tau:.4f}  (prob_thresh = τ)")

    # ---------- 3. 测试集评估 ------------------
    total = n_cov = 0
    set_sizes = []
    all_psets, all_y, all_soft = [], [], []
    t=0
    n_dist_cov=0
    cpu_times_per_batch = [] 
    for x, y in test_loader:
        x = x.to(device)
        probs = torch.softmax(model(x), dim=1).cpu().numpy()
        y = y.cpu().numpy()
        s_t = time.time()

        for p_vec, y_true in zip(probs, y):
            # —— 确保每个样本都有可行阈值 ——
            thresh = prob_thresh
            # if p_vec.max() <= thresh:
            #     thresh = p_vec.max() - 1e-6        # 略低于 max(p)

            try:
                ul, ol = compute_credal_region_bounds(p_vec, thresh)
            except ValueError:                      # 极少再触发
                # 如果还是不可行，直接退到硬预测 {argmax}
                pred_set = {int(p_vec.argmax())}
                ul = ol = None
                t+=1
            else:
                pred_set = compute_ihds_from_bounds(ul, ol, delta)

            all_psets.append(pred_set)
            all_y.append(y_true)
            all_soft.append(p_vec)

            n_cov += (y_true in pred_set)
            set_sizes.append(len(pred_set))
            total += 1
        e_t = time.time()
        cpu_times_per_batch.append(e_t - s_t)
    total_cpu_time = sum(cpu_times_per_batch)
    avg_sample_time = total_cpu_time / total
    # 乘以1000换算成毫秒(ms)
    print(f"Average CPU ftime per SAMPLE: {avg_sample_time * 1000:.4f} ms")
    #     conformity_score_for_true_lam = np.dot(p_vec, p_vec*1)
    #     if conformity_score_for_true_lam >= thresh:
    #         n_dist_cov += 1
    # print(t)
    # print(n_dist_cov/total)
    res = {
        "empirical_coverage":        n_cov / total,
        "average_prediction_set_size": float(np.mean(set_sizes)),
        "all_pred_sets":             all_psets,
        "all_true_labels":           all_y,
        "all_soft_labels":           all_soft,
    }
    theo = (1 - alpha) * (1 - delta)
    print(f"Theoretical (1-alpha)(1-delta): {theo:.3f} | Empirical: {res['empirical_coverage']:.3f} "
          f"| Avg |S|: {res['average_prediction_set_size']:.2f}")
    return res

def get_hds(probs, confidence_level):
    """
    为一个单一的概率分布计算其最高密度集 (Highest Density Set)。
    
    参数:
    probs (np.array): 概率分布向量。
    confidence_level (float): 置信度水平 (例如 1-delta)。
    
    返回:
    set: 包含类别索引的最高密度集。
    """
    sorted_indices = np.argsort(probs)[::-1]
    cum_prob = 0.0
    hds = set()
    for idx in sorted_indices:
        hds.add(idx)
        cum_prob += probs[idx]
        if cum_prob >= confidence_level:
            break
    return hds

@torch.no_grad()
def compute_prps_approximation(model, args, calibration_data_loader, test_data_loader, device):
    prob_thresh = calibrate_ihds_threshold(
        model,
        calibration_data_loader,
        target_coverage=(1 - args.alpha_cp),
        args=args
    )
    print(f"[Calibrated] Using robustly calibrated prob_thresh = {prob_thresh:.4f} for PRPS Fast")
    
    all_pred_sets = []
    all_true_labels_list = []
    all_soft_labels_list = [] # 这里依然是收集模型的softmax输出

    K = args.nb_classes
    delta = args.delta_ihds
    confidence_level = 1 - delta

    for batch in test_data_loader:
        # 确保测试加载器返回 lams 以便计算加权指标
        # if len(batch) < 3:
        #     raise ValueError("Test data loader must provide (samples, targets, lams).")
        samples, targets = batch[0], batch[1]
        
        test_probs_np = torch.softmax(model(samples.to(device)), dim=1).cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        for i in range(len(samples)):
            p_vector = test_probs_np[i]
            y = targets_np[i]
            
            # --- PRPS高效近似算法核心 ---
            final_prps_set = set()
            
            # 找到p_vector中最小值的索引，用于解析计算
            # 我们需要为每个k找到一个不同的j_min
            # p_sorted_indices = np.argsort(p_vector)

            for k in range(K):
                # 找到除k以外的最小p_j对应的索引j_min
                p_others = np.delete(p_vector, k)
                j_min_temp = np.argmin(p_others)
                # 调整索引以匹配原始p_vector
                j_min = j_min_temp if j_min_temp < k else j_min_temp + 1

                pk, p_jmin = p_vector[k], p_vector[j_min]
                
                # 解析法直接计算λ_k的最大值
                # 求解方程组: λ_k + λ_j = 1  和  p_k*λ_k + p_j*λ_j = τ
                if abs(pk - p_jmin) < 1e-9: # 避免除以零
                    overline_lambda_k = 1.0 if pk >= prob_thresh else 0.0
                else:
                    overline_lambda_k = (prob_thresh - p_jmin) / (pk - p_jmin)
                
                # 将结果限制在[0, 1]范围内
                overline_lambda_k = np.clip(overline_lambda_k, 0, 1)

                # 构建这个极端的概率分布
                extreme_dist = np.zeros(K)
                extreme_dist[k] = overline_lambda_k
                # 只有当k和j_min不同时才设置，否则概率已满
                if k != j_min:
                    extreme_dist[j_min] = 1 - overline_lambda_k
                
                # 计算这个极端分布的HDS并加入并集
                hds_k = get_hds(extreme_dist, confidence_level)
                final_prps_set.update(hds_k)
            
            all_pred_sets.append(list(final_prps_set))
            all_true_labels_list.append(y)

    # --- 计算并返回所有指标 ---
    n_total = len(all_true_labels_list)
    n_cov = sum(1 for ps, y in zip(all_pred_sets, all_true_labels_list) if y in ps)
    
    res = {
        "empirical_coverage": n_cov / n_total if n_total > 0 else 0,
        "average_prediction_set_size": np.mean([len(ps) for ps in all_pred_sets]) if all_pred_sets else 0,
        "all_pred_sets": all_pred_sets,
        "all_true_labels": all_true_labels_list,
    }
    print(f"PRPS Fast -> Empirical Coverage: {res['empirical_coverage']:.3f} | Avg |S|: {res['average_prediction_set_size']:.2f}")
    return res
    
@torch.no_grad()

def calibrate_ihds_threshold(model, calibration_data_loader, target_coverage, args):
    """
    通过在校准集上搜索，找到在满足覆盖率前提下，使预测集大小最小的最佳prob_thresh。
    """
    print(f"--- Calibrating prob_thresh to achieve target coverage >= {target_coverage:.4f} while minimizing set size ---")
    
    # 在校准集上缓存模型的输出
    all_cal_probs = []
    all_cal_targets = []
    model.eval()
    with torch.no_grad():
        for batch in calibration_data_loader:
            samples, targets = batch[0], batch[1]
            probs = torch.softmax(model(samples.to(args.device)), dim=1).cpu().numpy()
            all_cal_probs.extend(probs)
            all_cal_targets.extend(targets.cpu().numpy())

    # ---- find global feasible upper bound ----
    global_max_feasible = min(p.max() for p in all_cal_probs)

    # 定义一个prob_thresh的搜索网格（限制在全局可行范围内）
    threshold_grid = np.linspace(0.01, global_max_feasible, 80)[::-1]

    # --- 新的、更智能的搜索逻辑 ---
    best_thresh = 0.0
    min_avg_set_size = float('inf')

    for thresh in threshold_grid:
        current_sets = []
        feasible = True
        for p in all_cal_probs:
            try:
                underline, overline = compute_credal_region_bounds(p, thresh)
            except ValueError:
                feasible = False
                break
            pred_set = compute_ihds_from_bounds(underline, overline, args.delta_ihds)
            current_sets.append(pred_set)

        if not feasible:
            continue   # this thresh impossible, skip

        n_covered = sum(1 for ps, y in zip(current_sets, all_cal_targets) if y in ps)
        current_coverage = n_covered / len(all_cal_targets)

        # 检查是否满足覆盖率要求
        if current_coverage >= target_coverage:
            # 如果满足，我们检查它的效率（平均集合大小）
            avg_set_size = np.mean([len(ps) for ps in current_sets])

            # 我们寻找产生最小平均大小的那个阈值
            if avg_set_size < min_avg_set_size:
                min_avg_set_size = avg_set_size
                best_thresh = thresh

    if best_thresh > 0.0:
        print(f"Found best_thresh = {best_thresh:.4f} which gives calibration coverage = {target_coverage:.4f} and avg. set size = {min_avg_set_size:.2f}")
    else:
        print("Warning: Could not find any threshold to satisfy target coverage. Something is wrong.")

    return best_thresh


def compute_weighted_label_coverage(all_pred_sets, all_soft_labels):
    """
    计算原文公式(9)定义的加权经验标签覆盖率。
    """
    if not all_soft_labels or len(all_pred_sets) != len(all_soft_labels):
        return 0.0

    total_weighted_coverage = 0.0
        # --- 增加调试打印 ---
    # print("\n--- DEBUG: Inside compute_weighted_label_coverage ---")
    # print(f"Total samples to process: {len(all_pred_sets)}")
    
    for i, (pred_set, soft_label) in enumerate(zip(all_pred_sets, all_soft_labels)):
        coverage_for_sample = sum(soft_label[k] for k in pred_set)
        total_weighted_coverage += coverage_for_sample

        # 只打印前5个样本的详细信息以供检查
        # if i < 2:
        #     print(f"  Sample {i}:")
        #     print(f"    Prediction Set: {pred_set}")
        #     print(f"    Soft Label (lams): {np.round(soft_label, 2)}")
        #     print(f"    Coverage for this sample: {coverage_for_sample:.4f}")
    
    # print("--- END DEBUG ---")
    # --- 调试结束 ---
    
    # 最后除以样本总数N
    return total_weighted_coverage / len(all_soft_labels)


def plot_mixture_experiment_results(results, class_names, class_colors, output_path="mixture_experiment.pdf"):
    """为混合实验结果生成可视化图表"""
    alphas = [r['alpha'] for r in results]
    set_sizes = [r['set_size'] for r in results]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle('Prediction Set Evolution on Synthetically Mixed Samples', fontsize=16)

    # --- 子图A: 预测集大小 vs. 混合比例 ---
    axes[0].step(alphas, set_sizes, where='mid', linewidth=2, label='Prediction Set Size')
    axes[0].set_ylabel('Set Size')
    axes[0].set_yticks([1, 2, 3]) # 假设最大大小为3
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].legend()
    axes[0].set_title('Set Size vs. Mixture Ratio')

    # --- 子图B: 预测集内容 vs. 混合比例 ---
    chat_in_set = [class_names.index('Chat') in r['prediction_set'] for r in results]
    browse_in_set = [class_names.index('Browse') in r['prediction_set'] for r in results]
    
    # 用散点图模拟事件图
    y_ticks = [0, 1]
    y_labels = ['Browse', 'Chat']
    
    axes[1].scatter([a for a, in_set in zip(alphas, chat_in_set) if in_set], 
                    [y_ticks[1]] * sum(chat_in_set), 
                    color=class_colors[class_names.index('Chat')], marker='|', s=200, linewidth=3, label='Chat in Set')
                    
    axes[1].scatter([a for a, in_set in zip(alphas, browse_in_set) if in_set], 
                    [y_ticks[0]] * sum(browse_in_set), 
                    color=class_colors[class_names.index('Browse')], marker='|', s=200, linewidth=3, label='Browse in Set')

    axes[1].set_yticks(y_ticks)
    axes[1].set_yticklabels(y_labels)
    axes[1].set_xlabel('Mixture Ratio (α) from Chat to Browse')
    axes[1].set_ylim(-0.5, 1.5)
    axes[1].grid(True, linestyle='--', alpha=0.6)
    axes[1].legend(loc='best')
    axes[1].set_title('Set Content vs. Mixture Ratio')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300)
    print(f"Mixture experiment plot saved to {output_path}")
    plt.show()

def find_pure_sample(model, data_loader, target_label_idx, device, confidence_threshold=0.98):
    """
    内部辅助函数：在数据集中寻找一个高置信度的“纯粹”样本。
    注意：这个函数现在只从data_loader中解包 (samples, labels)，不再需要lams。
    """
    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            # 兼容只返回2个或3个元素的数据加载器
            samples, labels = batch[0], batch[1]
            samples = samples.to(device)
            probs = torch.softmax(model(samples), dim=1)
            for i, (p, l) in enumerate(zip(probs, labels)):
                if l.item() == target_label_idx and p[target_label_idx] > confidence_threshold:
                    print(f"Found pure sample for class index {target_label_idx} with confidence {p[target_label_idx]:.4f}")
                    return samples[i].cpu()
    # 如果找不到，可以抛出错误或返回None
    raise ValueError(f"Could not find a pure sample for class {target_label_idx} with confidence > {confidence_threshold}")

@torch.no_grad()
def run_synthetic_mixture_experiment(
    model,
    tau,           # 接收一个预先计算好的阈值
    delta,         # 接收IHDS风险水平
    dl_test,       # 接收测试数据加载器以寻找纯粹样本
    device,
    labels_map,    # 接收一个从类别名到索引的字典，如 {'Chat': 0, 'Browse': 1}
    class_A_name='Chat',
    class_B_name='Browse',
    output_filename="mixture_experiment.pdf"
):
    """
    重写后的合成混合实验函数。
    它接收一个校准好的阈值tau，执行实验，并生成结果图。
    """
    print("\n--- Running Synthetic Mixture Experiment ---")
    
    # 1. 获取要混合的类别的索引
    try:
        class_A_idx = labels_map[class_A_name]
        class_B_idx = labels_map[class_B_name]
    except KeyError as e:
        print(f"Error: Class '{e.args[0]}' not found in labels_map. Available classes: {list(labels_map.keys())}")
        return

    # 2. 挑选基准样本
    try:
        x_A = find_pure_sample(model, dl_test, class_A_idx, device)
        x_B = find_pure_sample(model, dl_test, class_B_idx, device)
    except ValueError as e:
        print(f"Error: {e}. Cannot proceed with the experiment.")
        return

    # 3. 循环、混合、预测
    mixing_ratios = np.linspace(0, 1, 21) # 从 0.0 到 1.0，步长 0.05
    results = []

    print(f"Mixing from '{class_A_name}' (α=0) to '{class_B_name}' (α=1)...")
    with torch.no_grad():
        for alpha in mixing_ratios:
            # 线性插值生成混合样本的特征向量
            x_mix = (1 - alpha) * x_A + alpha * x_B
            x_mix = x_mix.unsqueeze(0).to(device)
            
            # 模型预测，得到概率向量
            p_vec = torch.softmax(model(x_mix), dim=1).cpu().numpy().flatten()
            
            # 使用您的 CredalETC 方法计算预测集
            try:
                underline_b, overline_b = compute_credal_region_bounds(p_vec, tau)
                pred_set = compute_ihds_from_bounds(underline_b, overline_b, delta)
            except ValueError:
                pred_set = {int(p_vec.argmax())}
            
            # 记录结果
            results.append({
                'alpha': alpha,
                'prediction_set': {int(i) for i in pred_set}, # 确保是整数集合
                'set_size': len(pred_set)
            })

    # 4. 可视化结果
    # alphas = [r['alpha'] for r in results]
    # set_sizes = [r['set_size'] for r in results]
    
    # # 假设的颜色（您可以传入一个颜色列表）
    # class_colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b']

    # fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [1, 1]})
    # fig.suptitle(f'Prediction Set Evolution: "{class_A_name}" to "{class_B_name}"', fontsize=16)

    # # 子图A: 预测集大小
    # axes[0].step(alphas, set_sizes, where='post', linewidth=2.5)
    # axes[0].set_ylabel('Prediction Set Size', fontsize=12)
    # axes[0].set_yticks(np.arange(1, max(set_sizes) + 2))
    # axes[0].grid(True, linestyle='--', alpha=0.7)
    # axes[0].set_title('Set Size vs. Mixture Ratio', fontsize=14)

    # # 子图B: 预测集内容
    # y_ticks_map = {class_A_idx: 1, class_B_idx: 0}
    # y_labels = [class_B_name, class_A_name]

    # for class_idx, y_pos in y_ticks_map.items():
    #     # 收集该类别在预测集中的所有alpha值
    #     alphas_in_set = [r['alpha'] for r in results if class_idx in r['prediction_set']]
    #     if alphas_in_set:
    #         axes[1].scatter(alphas_in_set, [y_pos] * len(alphas_in_set), 
    #                         color=class_colors[class_idx % len(class_colors)], 
    #                         marker='|', s=200, linewidth=3)

    # axes[1].set_yticks(list(y_ticks_map.values()))
    # axes[1].set_yticklabels(y_labels)
    # axes[1].set_xlabel(f'Mixture Ratio (α) from {class_A_name} to {class_B_name}', fontsize=12)
    # axes[1].set_ylim(-0.5, 1.5)
    # axes[1].grid(True, linestyle='--', alpha=0.7)
    # axes[1].set_title('Set Content vs. Mixture Ratio', fontsize=14)
    
    # plt.tight_layout(rect=[0, 0, 1, 0.95])
    # plt.savefig(output_filename, dpi=300)
    # print(f"\nMixture experiment plot saved to {output_filename}")
    # plt.show()


# utils/cp.py

def calibrate_threshold(model, dl_calib, args, device):
    """独立的校准函数，只返回阈值tau"""
    print("\n--- Calibrating threshold τ ---")
    model.eval()
    e_list = []
    with torch.no_grad():
        for batch in dl_calib:
            x, _, lams_raw = batch
            x, lams_raw = x.to(device), lams_raw.float().to(device)
            # 假设 sharpen_lams 函数已定义
            lams = sharpen_lams(lams_raw, T=args.sharpen) 
            p = torch.softmax(model(x), dim=1)
            e_list.extend((p * lams).sum(dim=1).cpu().numpy())

    e_arr = np.array(e_list)
    q = np.ceil((len(e_arr) + 1) * (1 - args.alpha_cp)) / len(e_arr)
    tau = np.quantile(e_arr, q, method="lower")
    print(f"Calibration complete. Threshold τ = {tau:.4f}")
    return tau