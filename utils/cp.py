import math

import torch
import torch.nn.functional as F
from scipy.optimize import linprog
from itertools import chain, combinations
import numpy as np

def sharpen_lams(lams_raw: torch.Tensor, T=0.96, eps: float = 1e-9) -> torch.Tensor:
    """Uses temperature scaling to sharpen soft labels (lams)."""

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
    model.eval()
    alpha, delta = args.alpha_cp, args.delta_ihds

    e_list = []
    for x, _, lams_raw in calibration_loader:
        x = x.to(device)
        lams = sharpen_lams(lams_raw.float().to(device)).cpu()
        # lams = 1
        p   = torch.softmax(model(x), dim=1).cpu()
        e_list.extend((p * lams).sum(dim=1).numpy())         # e = p·λ  (higher = better)

    e_arr = np.array(e_list)
    q = math.ceil((len(e_arr)+1)*(1-alpha))/len(e_arr)
    tau = np.quantile(e_arr, q, method="lower")
    prob_thresh = tau
    print(f"[calib] τ = {tau:.4f}  (prob_thresh = τ)")


    total = n_cov = 0
    set_sizes = []
    all_psets, all_y, all_soft = [], [], []
    t=0
    for x, y in test_loader:
        x = x.to(device)
        probs = torch.softmax(model(x), dim=1).cpu().numpy()
        y = y.cpu().numpy()

        for p_vec, y_true in zip(probs, y):
            thresh = prob_thresh
            try:
                ul, ol = compute_credal_region_bounds(p_vec, thresh)
            except ValueError: 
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

    res = {
        "average_prediction_set_size": float(np.mean(set_sizes)),
        "all_pred_sets":             all_psets,
        "all_true_labels":           all_y,
        "all_soft_labels":           all_soft,
    }
    theo = (1 - alpha) * (1 - delta)
    print(f"Theoretical (1-alpha)(1-delta): {theo:.3f} "
          f"| Avg |S|: {res['average_prediction_set_size']:.2f}")
    return res

def get_hds(probs, confidence_level):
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

    K = args.nb_classes
    delta = args.delta_ihds
    confidence_level = 1 - delta

    for batch in test_data_loader:
        samples, targets = batch[0], batch[1]
        
        test_probs_np = torch.softmax(model(samples.to(device)), dim=1).cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        for i in range(len(samples)):
            p_vector = test_probs_np[i]
            y = targets_np[i]
            
            final_prps_set = set()
            
            for k in range(K):
                p_others = np.delete(p_vector, k)
                j_min_temp = np.argmin(p_others)
                j_min = j_min_temp if j_min_temp < k else j_min_temp + 1

                pk, p_jmin = p_vector[k], p_vector[j_min]
                
                if abs(pk - p_jmin) < 1e-9:
                    overline_lambda_k = 1.0 if pk >= prob_thresh else 0.0
                else:
                    overline_lambda_k = (prob_thresh - p_jmin) / (pk - p_jmin)
                
                overline_lambda_k = np.clip(overline_lambda_k, 0, 1)

                extreme_dist = np.zeros(K)
                extreme_dist[k] = overline_lambda_k
                if k != j_min:
                    extreme_dist[j_min] = 1 - overline_lambda_k
                
                hds_k = get_hds(extreme_dist, confidence_level)
                final_prps_set.update(hds_k)
            
            all_pred_sets.append(list(final_prps_set))
            all_true_labels_list.append(y)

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
    print(f"--- Calibrating prob_thresh to achieve target coverage >= {target_coverage:.4f} while minimizing set size ---")
    
    all_cal_probs = []
    all_cal_targets = []
    model.eval()
    with torch.no_grad():
        for batch in calibration_data_loader:
            samples, targets = batch[0], batch[1]
            probs = torch.softmax(model(samples.to(args.device)), dim=1).cpu().numpy()
            all_cal_probs.extend(probs)
            all_cal_targets.extend(targets.cpu().numpy())

    global_max_feasible = min(p.max() for p in all_cal_probs)

    threshold_grid = np.linspace(0.01, global_max_feasible, 80)[::-1]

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
            continue

        n_covered = sum(1 for ps, y in zip(current_sets, all_cal_targets) if y in ps)
        current_coverage = n_covered / len(all_cal_targets)

        if current_coverage >= target_coverage:
            avg_set_size = np.mean([len(ps) for ps in current_sets])

            if avg_set_size < min_avg_set_size:
                min_avg_set_size = avg_set_size
                best_thresh = thresh

    if best_thresh > 0.0:
        print(f"Found best_thresh = {best_thresh:.4f} which gives calibration coverage = {target_coverage:.4f} and avg. set size = {min_avg_set_size:.2f}")
    else:
        print("Warning: Could not find any threshold to satisfy target coverage. Something is wrong.")

    return best_thresh


def compute_weighted_label_coverage(all_pred_sets, all_soft_labels):

    if not all_soft_labels or len(all_pred_sets) != len(all_soft_labels):
        return 0.0

    total_weighted_coverage = 0.0
    
    for i, (pred_set, soft_label) in enumerate(zip(all_pred_sets, all_soft_labels)):
        coverage_for_sample = sum(soft_label[k] for k in pred_set)
        total_weighted_coverage += coverage_for_sample

        # if i < 2:
        #     print(f"  Sample {i}:")
        #     print(f"    Prediction Set: {pred_set}")
        #     print(f"    Soft Label (lams): {np.round(soft_label, 2)}")
        #     print(f"    Coverage for this sample: {coverage_for_sample:.4f}")
    
    # print("--- END DEBUG ---")
    
    return total_weighted_coverage / len(all_soft_labels)


