import math
import sys
import time
from typing import Iterable, Optional
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np
from utils.misc import plot_confusion_matrix

from timm.data import Mixup
from timm.utils import accuracy
from sklearn.metrics import classification_report, precision_recall_fscore_support, confusion_matrix

import utils.misc as misc
import utils.lr_sched as lr_sched



@torch.no_grad()
def compute_aps_metrics(model, args, calibration_data_loader, test_data_loader, device, alpha: float):
    """Baseline 2: Adaptive Prediction Sets (APS)."""
    model.eval()
    cal_scores = []
    for batch in calibration_data_loader:
        samples, targets = batch[0], batch[1]
        samples, targets = samples.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        probs = F.softmax(model(samples), dim=1)
        p_true = probs.gather(1, targets.unsqueeze(1)).squeeze()
        scores = 1 - p_true
        cal_scores.extend(scores.cpu().numpy())
    
    n_cal = len(cal_scores)

    # ==================== FIX HERE ====================
    # 1. Convert list to numpy array
    # 2. Change 'interpolation' to 'method'
    cal_scores_np = np.array(cal_scores)
    q_hat = np.quantile(cal_scores_np, q=math.ceil((n_cal + 1) * (1 - alpha)) / n_cal, method='higher')
    # ==================================================
    
    # prob_mass_thresh = 1 - q_hat
    prob_mass_thresh = 1- args.alpha_cp
    

    n_cov, n_fp, set_sizes, total = 0, 0, [], 0
    all_pred_sets, all_true_labels = [], []
    cpu_times_per_batch = [] 

    for batch in test_data_loader:
        samples, targets = batch[0], batch[1]
        targets_np = targets.cpu().numpy()
        probs = F.softmax(model(samples.to(device)), dim=1).cpu().numpy()
        s_t = time.time()

        for p, y in zip(probs, targets_np):
            sorted_indices = np.argsort(-p)
            cum_prob, pred_set = 0.0, []
            for idx in sorted_indices:
                cum_prob += p[idx]
                pred_set.append(idx)
                if cum_prob >= prob_mass_thresh: break
            
            all_pred_sets.append(pred_set)
            all_true_labels.append(y)

            if y in pred_set: n_cov += 1
            else: n_fp += 1
            set_sizes.append(len(pred_set))
            total += 1
        e_t = time.time()
        cpu_times_per_batch.append(e_t - s_t)
    total_cpu_time = sum(cpu_times_per_batch)
    avg_sample_time = total_cpu_time / total
    print(f"Average CPU ftime per SAMPLE: {avg_sample_time * 1000:.4f} ms")
    # vvv--- 修改返回的字典 ---vvv
    return {"empirical_coverage": n_cov / total, "miscoverage_rate": n_fp / total, "average_prediction_set_size": float(np.mean(set_sizes)), "all_pred_sets": all_pred_sets, "all_true_labels": all_true_labels}


@torch.no_grad()
def compute_regular_cp_metrics(model, args, calibration_data_loader, test_data_loader, device, alpha: float):
    """Baseline 1: Regular Conformal Prediction."""
    model.eval()
    cal_scores = []
    for batch in calibration_data_loader:
        samples, targets = batch[0], batch[1]
        samples, targets = samples.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        probs = F.softmax(model(samples), dim=1)
        p_true = probs.gather(1, targets.unsqueeze(1)).squeeze()
        scores = 1 - p_true
        cal_scores.extend(scores.cpu().numpy())
    
    n_cal = len(cal_scores)
    
    # ==================== FIX HERE ====================
    # 1. Convert list to numpy array
    # 2. Change 'interpolation' to 'method'
    cal_scores_np = np.array(cal_scores)
    q_hat = np.quantile(cal_scores_np, q=math.ceil((n_cal + 1) * (1 - alpha)) / n_cal, method='higher')
    # ==================================================

    prob_thresh = 1 - q_hat
    prob_thresh = 1- args.alpha_cp
    cpu_times_per_batch = [] 

    n_cov, n_fp, set_sizes, total = 0, 0, [], 0
    all_pred_sets, all_true_labels = [], [] # <--- 新增
    for samples, targets in test_data_loader:
        samples, targets_np = samples.to(device, non_blocking=True), targets.cpu().numpy()
        probs = F.softmax(model(samples), dim=1).cpu().numpy()
        s_t = time.time()

        for p, y in zip(probs, targets_np):
            pred_set = np.where(p >= prob_thresh)[0]
            if pred_set.size == 0: pred_set = np.array([p.argmax()])

            all_pred_sets.append(pred_set) # <--- 新增
            all_true_labels.append(y)      # <--- 新增
            if y in pred_set: n_cov += 1
            else: n_fp += 1
            set_sizes.append(len(pred_set))
            total += 1
        e_t = time.time()
        cpu_times_per_batch.append(e_t - s_t)
    total_cpu_time = sum(cpu_times_per_batch)
    avg_sample_time = total_cpu_time / total
    print(f"Average CPU ftime per SAMPLE: {avg_sample_time * 1000:.4f} ms")
    # vvv--- 修改返回的字典 ---vvv
    return {"empirical_coverage": n_cov / total, "miscoverage_rate": n_fp / total, "average_prediction_set_size": float(np.mean(set_sizes)), "all_pred_sets": all_pred_sets, "all_true_labels": all_true_labels}


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module, data_loader: Iterable, optimizer: torch.optim.Optimizer, device: torch.device, epoch: int, loss_scaler, max_norm: float = 0, mixup_fn: Optional[Mixup] = None, log_writer=None, args=None):
    """Main training function for one epoch."""
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = len(data_loader) + 1
    optimizer.zero_grad()
    p1, p2 = args.p1, args.p2

    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if not args.disable_soft:
            samples, targets, lams = batch
        else:
            samples, targets = batch
            lams = torch.zeros((targets.size(0), args.nb_classes))
            lams.scatter_(1, targets.unsqueeze(1), 1.0)
        
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        lams = lams.to(device, non_blocking=True).float()

        if data_iter_step % args.accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        with torch.amp.autocast(device_type=args.device, dtype=torch.float16):
            logits = model(samples)
            T_val = getattr(model, "temp_param", args.temp_soft).clamp(1e-4, 1e4)
            probs = F.softmax(logits / T_val, dim=1)

            if epoch < p1:  # Phase-I: Hard labels only
                ce_hard = criterion(logits, targets)
                kl_soft = F.kl_div(F.log_softmax(logits / T_val, dim=1), lams, reduction='batchmean')
                beta = args.beta_soft
                loss = (1 - beta) * ce_hard + beta * kl_soft
            else:
                ce_soft = criterion(logits, lams)
                # ce_soft=1
                ce_hard = criterion(logits, targets)
                kl_soft = F.kl_div(F.log_softmax(logits / T_val, dim=1), lams, reduction='batchmean')
                beta = args.beta_soft
                loss = beta * ce_soft + beta * kl_soft + ce_hard*(1-beta)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training"); sys.exit(1)


        loss /= args.accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm, parameters=model.parameters(), update_grad=(data_iter_step + 1) % args.accum_iter == 0)
        
        if (data_iter_step + 1) % args.accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()
        metric_logger.update(loss=loss_value, lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: m.global_avg for k, m in metric_logger.meters.items()}


def train_one_epoch_cp(model: torch.nn.Module, criterion: torch.nn.Module, data_loader: Iterable, optimizer: torch.optim.Optimizer, device: torch.device, epoch: int, loss_scaler, max_norm: float = 0, mixup_fn: Optional[Mixup] = None, log_writer=None, args=None):
    """Main training function for one epoch."""
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = len(data_loader) + 1
    optimizer.zero_grad()

    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        samples, targets = batch
        lams = torch.zeros((targets.size(0), args.nb_classes))
        lams.scatter_(1, targets.unsqueeze(1), 1.0)
        
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        lams = lams.to(device, non_blocking=True).float()

        if data_iter_step % args.accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        with torch.amp.autocast(device_type=args.device, dtype=torch.float16):
            logits = model(samples)
            T_val = getattr(model, "temp_param", args.temp_soft).clamp(1e-4, 1e4)
            probs = F.softmax(logits / T_val, dim=1)
            
            loss = criterion(logits, targets)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training"); sys.exit(1)

        loss /= args.accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm, parameters=model.parameters(), update_grad=(data_iter_step + 1) % args.accum_iter == 0)
        
        if (data_iter_step + 1) % args.accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()
        metric_logger.update(loss=loss_value, lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: m.global_avg for k, m in metric_logger.meters.items()}

# engine.py
# In utils/misc.py or a similar utility file


def calculate_ece(softmax_outputs, true_labels, n_bins=15):
    """
    Calculates the Expected Calibration Error of a model.
    
    Args:
        softmax_outputs (torch.Tensor): A tensor of shape (N, C) with softmax probabilities.
        true_labels (torch.Tensor): A tensor of shape (N) with true labels.
        n_bins (int): The number of bins to use for bucketing confidences.
        
    Returns:
        float: The ECE value.
    """
    confidences, predictions = torch.max(softmax_outputs, 1)
    accuracies = predictions.eq(true_labels)
    
    ece = 0.0
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
        prop_in_bin = in_bin.float().mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return ece.item()
@torch.no_grad()
# 1. 修改函数定义，增加 args=None
def evaluate(data_loader, model, device, is_test=False, cla=None, args=None):
    """Evaluation function."""
    criterion = torch.nn.CrossEntropyLoss()
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'
    model.eval()
    pred_all, target_all = [], []
    all_softmax_outputs = []
    all_true_labels = []
    for batch in metric_logger.log_every(data_loader, 10, header):
        images, target = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            output = model(images)
            loss = criterion(output, target)
        
        pred_all.extend(torch.argmax(output, dim=1).cpu().numpy())
        target_all.extend(target.cpu().numpy())
        acc1, acc5 = accuracy(output, target, topk=(1, 3))
        all_softmax_outputs.append(torch.nn.functional.softmax(output, dim=1))
        all_true_labels.append(target)

        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item() / 100, n=images.shape[0])
        metric_logger.meters['acc5'].update(acc5.item() / 100, n=images.shape[0])

    target_all_np, pred_all_np = np.array(target_all), np.array(pred_all)
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(target_all_np, pred_all_np, average='weighted', zero_division=0)

    all_softmax_outputs = torch.cat(all_softmax_outputs, dim=0)
    all_true_labels = torch.cat(all_true_labels, dim=0)

    ece = calculate_ece(all_softmax_outputs, all_true_labels)
    metric_logger.add_meter('ece', misc.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.meters['ece'].update(ece)

    cm = confusion_matrix(target_all_np, pred_all_np)
    total_samples = target_all_np.shape[0]
    n_classes = cm.shape[0]
    fpr_list, fnr_list = [], []
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total_samples - tp - fp - fn
        
        fpr_i = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr_i = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        fpr_list.append(fpr_i)
        fnr_list.append(fnr_i)
    
    fpr = np.mean(fpr_list)
    fnr = np.mean(fnr_list)

    metric_logger.synchronize_between_processes()
    test_state = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    test_state.update({
        'macro_pre': macro_prec, 
        'macro_rec': macro_rec, 
        'macro_f1': macro_f1,
        'fpr': fpr,
        'fnr': fnr,
        'ece' : ece
    })

    if is_test:
        print(classification_report(target_all_np, pred_all_np, target_names=cla, zero_division=0, digits=4))
        
        if args and hasattr(args, 'datasets') and hasattr(args, 'seed'):
            output_filename = f'confusion_matrix_{args.datasets}_seed{args.seed}.pdf'
        else:
            output_filename = 'confusion_matrix.pdf' # 提供一个默认文件名
        
        # plot_confusion_matrix(target_all_np, pred_all_np, cla, output_filename)

    return test_state

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0, monitor='test_loss', mode=None):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        
        if mode is None:
            self.mode = 'max' if 'acc' in monitor or 'f1' in monitor else 'min'
        else:
            self.mode = mode

        self.best_metric = -float('inf') if self.mode == 'max' else float('inf')
        self.epochs_no_improve = 0
        self.early_stop = False
        self.best_epoch = -1

        print(f"EarlyStopping initialized: monitor='{self.monitor}', mode='{self.mode}', patience={self.patience}")

    def __call__(self, current_metric, epoch, model, optimizer, loss_scaler, args):
        improved = False
        if self.mode == 'max':
            if current_metric > self.best_metric + self.min_delta:
                improved = True
        else:
            if current_metric < self.best_metric - self.min_delta:
                improved = True

        if improved:
            self.best_metric = current_metric
            self.epochs_no_improve = 0
            self.best_epoch = epoch
            misc.save_model(args=args, epoch=epoch, model=model, model_without_ddp=model, optimizer=optimizer, loss_scaler=loss_scaler, name=f'best_model_{args.cp_method}{'non' if args.nonvpn else ''}')
            print(f"Saved best model at epoch {epoch} with {self.monitor}: {self.best_metric:.4f}")
        else:
            self.epochs_no_improve += 1

        if self.epochs_no_improve >= self.patience:
            self.early_stop = True
            print(f"Early stopping triggered! No improvement for {self.patience} epochs.")
            print(f"Best {self.monitor}: {self.best_metric:.4f} at epoch {self.best_epoch}")

        return self.early_stop


def compute_set_based_metrics(all_pred_sets, all_true_labels, num_classes):
    """
    为预测集计算宏平均的FPR和FNR。
    """
    fp_per_class = defaultdict(int)
    fn_per_class = defaultdict(int)
    tn_per_class = defaultdict(int)
    tp_per_class = defaultdict(int) # 虽然计算FPR/FNR用不到，但为了完整性

    for pred_set, true_label in zip(all_pred_sets, all_true_labels):
        # FN: 真实标签不在预测集中
        if true_label not in pred_set:
            fn_per_class[true_label] += 1
        else:
            tp_per_class[true_label] += 1

        # FP 和 TN:
        for k in range(num_classes):
            if k != true_label: # 对于所有非真实标签
                if k in pred_set:
                    fp_per_class[k] += 1 # 错误地包含了
                else:
                    tn_per_class[k] += 1 # 正确地排除了

    fpr_list, fnr_list = [], []
    for k in range(num_classes):
        # FPR = FP / (FP + TN)
        fp = fp_per_class[k]
        tn = tn_per_class[k]
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fpr_list.append(fpr)

        # FNR = FN / (FN + TP)
        fn = fn_per_class[k]
        tp = tp_per_class[k]
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        fnr_list.append(fnr)

    return {
        "macro_fpr": np.mean(fpr_list),
        "macro_fnr": np.mean(fnr_list)
    }

