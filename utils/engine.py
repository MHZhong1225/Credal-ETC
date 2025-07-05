import math
import sys
from typing import Iterable, Optional
from collections import defaultdict, deque
from pathlib import Path # Added for Path usage in save_model

import torch
import torch.nn.functional as F # Keep F for softmax

from timm.data import Mixup
from timm.utils import accuracy

import utils.misc as misc # Changed from utils.misc
import utils.lr_sched as lr_sched # Changed from utils.lr_sched

from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support, confusion_matrix

import matplotlib.pyplot as plt
import numpy as np


def pretrain_one_epoch(model: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    log_writer=None,
                    model_without_ddp=None,
                    args=None): # args=None if it's potentially missing attributes in static analysis
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('steps', misc.SmoothedValue(window_size=1, fmt='{value:.0f}'))
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    # These attributes are expected from args. Assuming args is always passed and valid.
    # Added checks for linter complaints:
    accum_iter = getattr(args, 'accum_iter', 1)
    mask_ratio = getattr(args, 'mask_ratio', 0.0)
    output_dir = getattr(args, 'output_dir', '')
    save_steps_freq = getattr(args, 'save_steps_freq', 10000)

    optimizer.zero_grad()

    # if log_writer is not None:
    #     print('log_dir: {}'.format(log_writer.log_dir))

    steps_of_one_epoch = len(data_loader)

    for data_iter_step, (samples, _) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        steps = steps_of_one_epoch * epoch + data_iter_step
        metric_logger.update(steps=int(steps))

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        samples = samples.to(device, non_blocking=True)

        with torch.amp.autocast(str(device)): # type: ignore[reportPrivateImportUsage]
            loss, _, _ = model(samples, mask_ratio=mask_ratio)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, parameters=model.parameters(),
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train_loss', loss_value, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)
        if output_dir and steps % save_steps_freq == 0 and epoch > 0:
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch, name='step'+str(steps))


    # gather the stats from all processes (no-op now)
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    max_norm: float = 0,
                    mixup_fn: Optional[Mixup] = None, log_writer=None,
                    args=None):
    """
    三阶段训练的单 epoch：
      • Phase-I  : β=0, 仅硬标签
      • Phase-II : β 线性升至 args.beta_soft, 软标签蒸馏
      • Phase-III: 冻结 backbone, 仅训练可学习温度 temp_param
    """
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = len(data_loader) + 1     # 只打印收尾一次

    accum_iter = getattr(args, 'accum_iter', 1)
    optimizer.zero_grad()

    pred_all, target_all = [], []

    for data_iter_step, batch in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)):
        if not args.disable_soft:
            samples, targets, lams = batch
        else:
            samples, targets = batch
            lams = torch.zeros((targets.size(0), args.nb_classes))
            lams.scatter_(1, targets.unsqueeze(1), 1.0)
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        lams    = lams.to(device, non_blocking=True).float()   # 软标签 λ
        # ----- LR scheduler (per iter) -----
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args)

        # 可选 Mixup（只混 hard label，不改 λ）
        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        # ---------- forward -------------
        with torch.amp.autocast(str(device)):
            logits = model(samples)

            # —— 温度缩放 —— #
            T_param = getattr(model, "temp_param", None)
            if T_param is None:
                T_val = args.temp_soft              # Phase-I & II 固定温度
            else:
                T_val = T_param.clamp(1e-4, 1e4)    # Phase-III 可学习

            probs = F.softmax(logits / T_val, dim=1)  # p̂(x)

            # (1) 硬标签交叉熵
            ce_hard = criterion(logits, targets)

            # (2) 软标签 KL(λ ‖ p̂)
            kl_soft = torch.sum(
                lams * (torch.log(lams + 1e-8) - torch.log(probs + 1e-8)),
                dim=1
            ).mean()
            # if args.beta_soft !=0:
            beta = args.beta_soft                  # 来自主循环调度
                
            loss = (1-beta)*ce_hard + beta * kl_soft

        # ---------- statistics ----------
        pred = torch.argmax(probs, dim=1)
        pred_all.extend(pred.cpu().numpy().astype(int))
        target_all.extend(targets.cpu().numpy().astype(int))

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training"); sys.exit(1)

        # ---------- backward ----------
        loss /= accum_iter
        loss_scaler(loss, optimizer, parameters=model.parameters(),
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value,
                             lr=optimizer.param_groups[0]["lr"])

        # optional TB logging
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            step = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value, step)
            log_writer.add_scalar('lr',   optimizer.param_groups[0]["lr"], step)

    # -------- epoch end ----------
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: m.global_avg for k, m in metric_logger.meters.items()}

# def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                     data_loader: Iterable, optimizer: torch.optim.Optimizer,
#                     device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
#                     mixup_fn: Optional[Mixup] = None, log_writer=None,
#                     args=None):

#     model.train(True)
#     metric_logger = misc.MetricLogger(delimiter="  ")
#     metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
#     header = f'Epoch: [{epoch}]'
#     print_freq = len(data_loader) + 1

#     accum_iter = getattr(args, 'accum_iter', 1)
#     optimizer.zero_grad()

#     pred_all, target_all = [], []

#     for data_iter_step, (samples, targets, lams) in enumerate(
#             metric_logger.log_every(data_loader, print_freq, header)):

#         # ------------- 常规学习率调度 -------------
#         if data_iter_step % accum_iter == 0:
#             lr_sched.adjust_learning_rate(
#                 optimizer, data_iter_step / len(data_loader) + epoch, args)

#         samples = samples.to(device, non_blocking=True)
#         targets = targets.to(device, non_blocking=True)
#         lams    = lams.to(device, non_blocking=True).float()   # ← 新增

#         # 可选 Mixup（只混 hard label，不动 λ）
#         if mixup_fn is not None:
#             samples, targets = mixup_fn(samples, targets)

#         # ------------- 前向 + 混合损失 -------------
#         with torch.amp.autocast(str(device)):
#             logits = model(samples)
#             probs  = F.softmax(logits, dim=1)                  # p̂

#             # (1) 硬标签交叉熵
#             ce_hard = criterion(logits, targets)

#             # (2) 软标签 KL(λ ‖ p̂)
#             T = args.temp_soft
#             lam_T = (lams ** (1.0 / T))
#             lam_T = lam_T / lam_T.sum(dim=1, keepdim=True)
#             kl_soft = torch.sum(
#                 lam_T * (torch.log(lam_T + 1e-8) - torch.log(probs + 1e-8)),
#                 dim=1
#             ).mean()

#             beta = args.beta_soft
#             loss = ce_hard + beta * kl_soft

#         # ------------- 反向 + 统计 -------------
#         pred = torch.argmax(probs, dim=1)
#         pred_all.extend(pred.cpu().numpy().astype(int))
#         target_all.extend(targets.cpu().numpy().astype(int))

#         loss_value = loss.item()
#         if not math.isfinite(loss_value):
#             print(f"Loss is {loss_value}, stopping training")
#             sys.exit(1)

#         loss /= accum_iter
#         loss_scaler(loss, optimizer, parameters=model.parameters(),
#                     update_grad=(data_iter_step + 1) % accum_iter == 0)
#         if (data_iter_step + 1) % accum_iter == 0:
#             optimizer.zero_grad()

#         torch.cuda.synchronize()
#         metric_logger.update(loss=loss_value, lr=optimizer.param_groups[0]["lr"])

#         if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
#             epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
#             log_writer.add_scalar('loss', loss_value, epoch_1000x)
#             log_writer.add_scalar('lr', optimizer.param_groups[0]["lr"], epoch_1000x)

#     metric_logger.synchronize_between_processes()
#     print("Averaged stats:", metric_logger)
#     return {k: m.global_avg for k, m in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(data_loader, model, device, is_test=False, cla=None):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()

    pred_all = []
    target_all = []

    for batch in metric_logger.log_every(data_loader, 10, header):
        images = batch[0]
        target = batch[1] if len(batch) > 1 else batch[-1]
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # compute output
        with torch.amp.autocast(str(device)):  # type: ignore
            output = model(images)
            loss = criterion(output, target)

            # Apply softmax to get probabilities for all classes
            probabilities = F.softmax(output, dim=1)
            # Get the predicted class (index of the highest probability)
            pred = torch.argmax(probabilities, dim=1)

        pred_all.extend(pred.cpu().numpy().astype(int))
        target_all.extend(target.cpu().numpy().astype(int))

        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item() / 100, n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item() / 100, n=batch_size)

    # 转为 NumPy
    target_all_np = np.array(target_all, dtype=int)
    pred_all_np = np.array(pred_all, dtype=int)

    # 计算加权的 Precision/Recall/F1
    macro = precision_recall_fscore_support(target_all_np, pred_all_np, average='weighted')
    # 混淆矩阵
    cm = confusion_matrix(target_all_np, pred_all_np)

    # 同步日志
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.4f} Acc@5 {top5.global_avg:.4f} loss {losses.global_avg:.4f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))
    print('* Pre {macro_pre:.4f} Rec {macro_rec:.4f} F1 {macro_f1:.4f}'
          .format(macro_pre=macro[0], macro_rec=macro[1], macro_f1=macro[2]))

    # 构建返回字典
    test_state = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    test_state['macro_pre'] = macro[0]
    test_state['macro_rec'] = macro[1]
    test_state['macro_f1'] = macro[2]
    test_state['cm'] = cm

    # 计算 FPR 与 FNR（宏平均）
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
    test_state['fpr'] = sum(fpr_list) / n_classes
    test_state['fnr'] = sum(fnr_list) / n_classes

    if is_test:
        print(classification_report(
            target_all_np, pred_all_np,
            target_names=cla, zero_division=0, digits=4
        ))

    return test_state

# ============================================================
# 1. 计算非符合度分数  (Split-CP 用)
# ------------------------------------------------------------
@torch.no_grad()
def compute_non_conformity_scores(
        model: torch.nn.Module,
        data_loader: Iterable,
        device: torch.device):
    """
    计算模型在给定数据集上的非符合度分数。
    非符合度分数定义为 -P(真实标签 | 样本)，分数越大越“不符合”。
    """
    model.eval()
    all_scores, all_true = [], []

    for batch in data_loader:
        images  = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True)   # 硬标签

        with torch.amp.autocast(str(device)):
            logits = model(images)
            probs  = F.softmax(logits, dim=1)

        # 取出真实标签对应的预测概率
        p_true = probs.gather(1, targets.unsqueeze(1)).squeeze()
        scores = -p_true                                    # 方向改为负号

        all_scores.extend(scores.cpu().numpy())
        all_true.extend(targets.cpu().numpy())

    return np.array(all_scores), np.array(all_true)



# ======================================================================
# 3. 推理 + CCR / IHDS
# ----------------------------------------------------------------------

@torch.no_grad()
def compute_conformal_metrics(model, args,
                              calibration_data_loader,
                              test_data_loader,
                              device,
                              alpha: float,
                              use_ihds: bool = True):
    """
    λ-加权 Conformalized Credal Regions (CCR) / IHDS 评估
    《Stutz et al., 2023》算法 1-2 的 PyTorch 实现
    """
    model.eval()

    # ---------- Step-1：校准集非一致性分数 e(x, λ) ----------
    cal_scores = []
    for batch in calibration_data_loader:
        if not args.disable_soft:
            samples, targets, lams = batch
            lams = lams.float()
        else:
            # 退化到 one-hot λ
            samples, targets = batch
            with torch.no_grad():
                _logits = model(samples.to(device))
            K = _logits.shape[1]
            lams = torch.zeros((targets.size(0), K), device=targets.device)
            lams[torch.arange(targets.size(0)), targets] = 1.

        logits = model(samples.to(device))
        probs  = torch.softmax(logits, dim=1).cpu()
        e      = 1 - (probs * lams).sum(dim=1)          # λ-加权非一致性
        cal_scores.extend(e.numpy())

    tau         = np.quantile(cal_scores, 1 - alpha)  # (1-α) 分位点阈值
    prob_thresh = 1 - tau                             # 因 e = –p
    n_cal       = len(cal_scores)

    # ---------- Step-2：在测试集上评估 ----------
    n_cov, n_fp, set_sizes, total = 0, 0, [], 0      # n_fp counts false-positives

    for batch in test_data_loader:
        samples = batch[0].to(device, non_blocking=True)
        targets = batch[1].cpu().numpy()
        logits  = model(samples)
        probs   = torch.softmax(logits, dim=1).cpu().numpy()

        if not use_ihds:  # ------------ IHDS 分支 ------------
            for p, y in zip(probs, targets):
                # 1) plausibility region c(x)
                c_idx = np.where(p >= prob_thresh)[0]
                if c_idx.size == 0:  # 极端情况退化到 top-1
                    c_idx = np.array([int(p.argmax())])

                # 2) δ 修正项 (Stutz Prop-6)
                delta    = (len(c_idx) - 1) / (n_cal + 1)
                sorted_c = c_idx[np.argsort(-p[c_idx])]

                # 3) 贪心累加直到 1-α+δ
                cum, ihds = 0.0, []
                for k in sorted_c:
                    cum   += p[k]
                    ihds.append(int(k))
                    if cum >= 1 - alpha + delta:
                        break
                pred_set = np.array(ihds, dtype=int)

                # 4) 统计覆盖率与误报
                if y in pred_set:
                    n_cov += 1
                else:
                    n_fp  += 1
                set_sizes.append(len(pred_set))
                total += 1

        else:  # ------------ 纯 CCR 分支 ------------
            for p, y in zip(probs, targets):
                pred_set = np.where(p >= prob_thresh)[0]
                if pred_set.size == 0:
                    pred_set = np.array([int(p.argmax())])

                if y in pred_set:
                    n_cov += 1
                else:
                    n_fp  += 1
                set_sizes.append(len(pred_set))
                total += 1

    # ---------- 计算 FPR ----------
    fpr = n_fp / total if total > 0 else 0.0

    return {
        "empirical_coverage":           n_cov / total,
        "fpr":          fpr,
        "average_prediction_set_size":  float(np.mean(set_sizes)),
        "conformal_threshold":          prob_thresh
    }


class EarlyStopping:
    def __init__(self, patience=7, min_delta=0, monitor='test_loss', mode=None):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        
        # 根据监控指标的名称自动推断模式
        if mode is None:
            if 'loss' in monitor:
                self.mode = 'min'
            elif 'acc' in monitor or 'f1' in monitor or 'precision' in monitor or 'recall' in monitor:
                self.mode = 'max'
            else:
                raise ValueError(f"Could not infer mode for monitor metric '{monitor}'. Please specify 'mode' ('min' or 'max').")
        else:
            if mode not in ['min', 'max']:
                raise ValueError("Mode must be 'min' or 'max'.")
            self.mode = mode

        self.best_metric = float('inf') if self.mode == 'min' else float('-inf')
        self.epochs_no_improve = 0
        self.early_stop = False
        self.best_epoch = -1 # 记录最佳 epoch

        print(f"EarlyStopping initialized: monitor='{self.monitor}', mode='{self.mode}', patience={self.patience}, min_delta={self.min_delta}")

    def __call__(self, current_metric, epoch, model, optimizer, loss_scaler, args):
        # 由于已移除分布式训练，model 就是 model_without_ddp
        model_to_save = model 

        improved = False
        if self.mode == 'min':
            if current_metric < self.best_metric - self.min_delta:
                self.best_metric = current_metric
                self.epochs_no_improve = 0
                self.best_epoch = epoch
                improved = True
            else:
                self.epochs_no_improve += 1
        else: # mode == 'max'
            if current_metric > self.best_metric + self.min_delta:
                self.best_metric = current_metric
                self.epochs_no_improve = 0
                self.best_epoch = epoch
                improved = True
            else:
                self.epochs_no_improve += 1

        # 仅当有改进时才保存模型
        if improved:
            # misc.save_model 函数期望 model_without_ddp 作为参数，我们这里传递 model_to_save (即 model)
            misc.save_model(args, epoch, model_to_save, model_to_save, optimizer, loss_scaler, name='best_model')
            print(f"Saved best model at epoch {epoch} with {self.monitor}: {self.best_metric:.4f}")


        if self.epochs_no_improve >= self.patience:
            self.early_stop = True
            print(f"Early stopping triggered! No improvement for {self.patience} epochs on {self.monitor}.")
            print(f"Best {self.monitor}: {self.best_metric:.4f} at epoch {self.best_epoch}")

        return self.early_stop