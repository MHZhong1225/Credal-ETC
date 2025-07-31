# fine-tune.py
import argparse
import datetime
import numpy as np
import os
import time
from pathlib import Path
from utils.cp import *
# OPTIMIZATION: Consolidated all engine imports into one block for clarity.
from utils.engine import *

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard.writer import SummaryWriter
import timm
assert timm.__version__ == "0.3.2"
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.models.layers import trunc_normal_

import models_YaTC
import utils.lr_decay as lrd
import utils.misc as misc
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
import utils.pos_embed as pos_embed
from utils.Dataloader import prepare_dataloaders

def get_args_parser():
    parser = argparse.ArgumentParser("YaTC Fine-tuning", add_help=False)

    # ------ Training phases ------ #
    g_train = parser.add_argument_group('Training')
    g_train.add_argument('--batch_size', default=128, type=int)
    g_train.add_argument('--p1', type=int, default=2, help='Phase-I epochs (β=0)')
    g_train.add_argument('--p2', type=int, default=100, help='Phase-II epochs (β warm-up)')
    g_train.add_argument('--p3', type=int, default=50, help='Phase-III epochs (temperature fine-tune)')
    g_train.add_argument('--accum_iter', default=1, type=int)

    # ------ Early-stopping ------ #
    g_es = parser.add_argument_group('Early Stopping')
    g_es.add_argument('--es_patience', type=int, default=10)
    g_es.add_argument('--es_min_delta', type=float, default=1e-3)
    g_es.add_argument('--es_monitor_metric', type=str, default='acc1')
    g_es.add_argument('--es_mode', type=str, default=None, choices=['min', 'max'])

    # ------ Model ------ #
    g_model = parser.add_argument_group('Model')
    g_model.add_argument('--model', default='TraFormer_YaTC', type=str)
    g_model.add_argument('--input_size', default=40, type=int)
    g_model.add_argument('--drop_path', type=float, default=0.1)
    g_model.add_argument('--finetune', default='output_dir/pretrained_model.pth')
    
    # ------ Optimizer ------ #
    g_optim = parser.add_argument_group('Optimizer')
    g_optim.add_argument('--clip_grad', type=float, default=None)
    g_optim.add_argument('--weight_decay', type=float, default=5e-2)
    g_optim.add_argument('--lr', type=float, default=None, help="learning rate, will be auto-scaled if not set")
    g_optim.add_argument('--blr', type=float, default=2e-3, help="base learning rate")
    g_optim.add_argument('--layer_decay', type=float, default=0.75)
    g_optim.add_argument('--min_lr', type=float, default=1e-6)
    g_optim.add_argument('--warmup_epochs', type=int, default=20)

    # ------ Augment ------ #
    g_aug = parser.add_argument_group('Augmentation')
    g_aug.add_argument('--smoothing', type=float, default=0.)
    g_aug.add_argument('--mixup', type=float, default=0.)
    g_aug.add_argument('--cutmix', type=float, default=0.)

    # ------ Data ------ #
    g_data = parser.add_argument_group('Data') 
    g_data.add_argument('--mfr_root', default='mfr_path')
    g_data.add_argument('--datasets', default='ISCXVPN')
    g_data.add_argument('--data_path', default='root_path')
    g_data.add_argument('--nb_classes', default=-1, type=int)
    g_data.add_argument('--shot', default=1000, type=int)
    g_data.add_argument('--calib', default=0.1, type=float)
    g_data.add_argument('--output_dir', default='./modelpth/')
    g_data.add_argument('--log_dir', default='./output_dir')
    g_data.add_argument('--device', default='cuda')
    g_data.add_argument('--seed', default=0, type=int)
    g_data.add_argument('--resume', default='')
    g_data.add_argument('--start_epoch', default=0, type=int)
    g_data.add_argument('--eval', action='store_true')
    g_data.add_argument('--nonvpn', action='store_true')
    g_data.add_argument('--search', action='store_true')
    g_data.add_argument('--target_classes', nargs='+', default=None, 
                        help='A list of specific class names to train and test on. e.g., --target_classes VPN-Chat VPN-Browse')

    # ------ Soft-label & Conformal Prediction ------ #
    g_cp = parser.add_argument_group('Soft-label and Conformal Prediction')
    g_cp.add_argument('--beta_soft', type=float, default=0.2)
    g_cp.add_argument('--temp_soft', type=float, default=0.1)
    g_cp.add_argument('--disable_soft', action='store_true', help='Use plain hard labels, no soft label λ.')
    g_cp.add_argument('--cp_method', type=str, default='ihds', choices=['ihds', 'aps', 'regular','prps'], help='Method for conformal prediction.')
    g_cp.add_argument('--alpha_cp', type=float, default=0.1, help='Significance level for conformal prediction (α).')
    g_cp.add_argument('--delta_ihds', type=float, default=0.1, help='Significance level for Imprecise Highest Density Sets (δ).')
    # OPTIMIZATION: Moved hardcoded sharpen_temp to a configurable argument.
    g_cp.add_argument('--sharpen', type=float, default=1, help='Temperature for sharpening soft labels (lams). T < 1.0 for sharpening.')
    
    return parser


def setup(args):
    """Initializes device, seeds, and prints args."""
    print('Job dir:', os.path.dirname(os.path.realpath(__file__)))
    print("Command line args:\n" + " ".join(f"{k}={v}" for k, v in vars(args).items()))
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True
    return device


def build_model_optimizer(args, device):
    """Builds the model, optimizer, loss function, and other components."""
    model = models_YaTC.__dict__[args.model](num_classes=args.nb_classes, drop_path_rate=args.drop_path)

    # OPTIMIZATION: Refactored model loading to remove duplicated code.
    # The logic is to load a checkpoint if a path is provided in --finetune.
    if args.finetune:
        # If in eval mode, a specific best-model checkpoint is expected.
        checkpoint_path = f"modelpth/{args.datasets}/checkpoint-best_model_{args.cp_method}{'non' if args.nonvpn else ''}.pth" if args.eval else args.finetune
        if os.path.exists(checkpoint_path):
            print(f'Loading checkpoint: {checkpoint_path}')
            ckpt = torch.load(checkpoint_path, map_location='cpu')
            ckpt_model = ckpt.get('model', {})
            
            # Interpolate position embedding
            pos_embed.interpolate_pos_embed(model, ckpt_model)
            
            # Load state dict
            msg = model.load_state_dict(ckpt_model, strict=False)
            print(msg)
            
            # Re-initialize the head
            if not args.eval:
                print("--- Re-initializing model head for fine-tuning. ---")
                trunc_normal_(model.head.weight, std=2e-5)
        else:
            print(f"Warning: Checkpoint path not found at {checkpoint_path}. Training from scratch.")

    model.to(device)

    # ---- Learnable global temperature ---- #
    temp_param = torch.nn.Parameter(torch.ones(1, device=device) * args.temp_soft)
    temp_param.requires_grad_(False)
    model.temp_param = temp_param  # Attach to model

    # ---- Optimizer and Loss Scaler ---- #
    eff_bs = args.batch_size * args.accum_iter
    if args.lr is None:
        args.lr = args.blr * eff_bs / 256
    print(f'Effective BS: {eff_bs} | LR: {args.lr:.2e}')
    
    param_groups = lrd.param_groups_lrd(model, args.weight_decay, no_weight_decay_list=model.no_weight_decay(), layer_decay=args.layer_decay)
    param_groups.append({'params': [temp_param], 'lr': 0.0})  # Frozen at start
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler()

    # ---- Mixup and Criterion ---- #
    mixup_fn = None
    if args.mixup > 0. or args.cutmix > 0.:
        mixup_fn = Mixup(mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, prob=0.5, switch_prob=0.5, mode='batch', label_smoothing=args.smoothing, num_classes=args.nb_classes)

    if mixup_fn is not None:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    # ---- Load from resume checkpoint if provided ---- #
    misc.load_model(args=args, model_without_ddp=model, optimizer=optimizer, loss_scaler=loss_scaler)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Params (M): {n_params/1e6:.2f}')

    return model, optimizer, loss_scaler, criterion, mixup_fn, n_params, temp_param


def train_phase(args, device, model, dl_train, dl_val, labels, optimizer, criterion, scaler, mixup_fn, log_writer, n_params, temp_param):
    """Main training and evaluation loop with 3-phase scheduling."""
    p1, p2 = args.p1, args.p2
    total_epochs = p1 + p2 + args.p3
    print(f'Start training for {total_epochs} epochs')

    early_stop = EarlyStopping(patience=args.es_patience, min_delta=args.es_min_delta, monitor=args.es_monitor_metric, mode=args.es_mode)

    for epoch in range(args.start_epoch, total_epochs):
        # ---------- Phase scheduling ---------- #
        if epoch < p1:  # Phase-I: Hard labels only
            beta = 0.0
            temp_param.requires_grad_(False)
            for p in model.parameters(): p.requires_grad_(True)
        elif epoch < p1 + p2:  # Phase-II: Linear warm-up for soft labels
            # OPTIMIZATION: Removed commented-out old beta calculation logic.
            # pct = (epoch - p1 + 1) / p2
            pct=1
            beta = args.beta_soft * pct
            temp_param.requires_grad_(False)
        else:  # Phase-III: Fine-tune temperature
            beta = args.beta_soft
            if not temp_param.requires_grad:
                print("--- Entering Phase III: Freezing backbone, tuning temperature ---")
                for p in model.parameters():
                    if p is not temp_param:
                        p.requires_grad_(False)
                temp_param.requires_grad_(True)
                # optimizer = torch.optim.Adam([temp_param], lr=args.lr * 0.1)

                # 将模型参数对应的所有参数组的学习率设为0
                # 最后一个参数组是temp_param，所以我们循环到 len-1
                for i in range(len(optimizer.param_groups) - 1):
                    optimizer.param_groups[i]['lr'] = 0.0
                
                # 单独设置temp_param所在参数组的学习率
                optimizer.param_groups[-1]['lr'] = args.lr * 0.1
        # Update args for train_one_epoch
        args.beta_soft = beta
        args.temp_soft = temp_param.item()
        train_one_epoch(model=model, criterion=criterion, data_loader=dl_train, optimizer=optimizer, device=device, epoch=epoch, loss_scaler=scaler, max_norm=args.clip_grad, mixup_fn=mixup_fn, log_writer=log_writer, args=args)
            

        if epoch % 10 == 0 or epoch == total_epochs - 1:
            val_stats = evaluate(dl_val, model, device, args=args)
            print(f"Epoch {epoch}: Val_Acc@1={val_stats['acc1']:.4f}, Val_F1={val_stats['macro_f1']:.4f}")

            if early_stop(val_stats[args.es_monitor_metric], epoch, model, optimizer, scaler, args):
                print("Early stopping triggered. Loading best model for final evaluation.")
                # Load the best model saved by EarlyStopping
                misc.load_model(optimizer=optimizer, loss_scaler=scaler, args=argparse.Namespace(resume=f'modelpth/{args.datasets}/checkpoint-best_model_{args.cp_method}{'non' if args.nonvpn else ''}.pth'), model_without_ddp=model)
                break
        print("\n--- Training complete. Saving the final model state. ---")

def train_phase_cp(args, device, model, dl_train, dl_val, labels, optimizer, criterion, scaler, mixup_fn, log_writer, n_params, temp_param):
    """Main training and evaluation loop with 3-phase scheduling."""
    p1, p2 = args.p1, args.p2
    total_epochs = p1 + p2 + args.p3
    print(f'Start training for {total_epochs} epochs')

    early_stop = EarlyStopping(patience=args.es_patience, min_delta=args.es_min_delta, monitor=args.es_monitor_metric, mode=args.es_mode)

    for epoch in range(args.start_epoch, total_epochs):
        train_one_epoch_cp(model=model, criterion=criterion, data_loader=dl_train, optimizer=optimizer, device=device, epoch=epoch, loss_scaler=scaler, max_norm=args.clip_grad, mixup_fn=mixup_fn, log_writer=log_writer, args=args)
            
        if epoch % 10 == 0 or epoch == total_epochs - 1:
            val_stats = evaluate(dl_val, model, device, args=args)
            print(f"Epoch {epoch}: Val_Acc@1={val_stats['acc1']:.4f}, Val_F1={val_stats['macro_f1']:.4f}")

            if early_stop(val_stats[args.es_monitor_metric], epoch, model, optimizer, scaler, args):
                print("Early stopping triggered. Loading best model for final evaluation.")
                # Load the best model saved by EarlyStopping
                misc.load_model(optimizer=optimizer, loss_scaler=scaler, args=argparse.Namespace(resume=f'modelpth/{args.datasets}/checkpoint-best_model_{args.cp_method}{'non' if args.nonvpn else ''}.pth'), model_without_ddp=model)
                break
        print("\n--- Training complete. Saving the final model state. ---")

# _{args.calib*10}

def run_conformal_prediction(args, device, model, dl_calib, dl_test):
    """Runs the chosen conformal prediction method and prints results."""
    print(f"\n-- Running Conformal Prediction using '{args.cp_method}' method --")

    if args.cp_method == 'ihds':
        stats = compute_conformal_metrics_with_credal_region(model, args, dl_calib, dl_test, device)
        print(f'IHDS Results (Alpha={args.alpha_cp}, Delta={args.delta_ihds}, Sharpen_T={args.sharpen}):')
    elif args.cp_method == 'aps':
        stats = compute_aps_metrics(model, args, dl_calib, dl_test, device, alpha=args.alpha_cp)
        print(f'APS Baseline Results (Alpha={args.alpha_cp}):')
    elif args.cp_method == 'regular':
        stats = compute_regular_cp_metrics(model, args, dl_calib, dl_test, device, alpha=args.alpha_cp)
        print(f'Regular CP Baseline Results (Alpha={args.alpha_cp}):')
    elif args.cp_method == 'prps':
        stats = compute_prps_approximation(model, args, dl_calib, dl_test, device)
        print(f'PRPS Approximation Results (Alpha={args.alpha_cp}, Delta={args.delta_ihds}):')
    else:
        raise ValueError(f"Unknown cp_method: {args.cp_method}")

    # vvv--- 新增代码块：计算并打印所有指标 ---vvv
    # 1. 计算正确的、基于集合的FPR和FNR
    set_metrics = compute_set_based_metrics(
        stats['all_pred_sets'], 
        stats['all_true_labels'], 
        args.nb_classes
    )
    if args.cp_method == 'ihds':
        weighted_coverage = compute_weighted_label_coverage(
            stats['all_pred_sets'],
            stats['all_soft_labels']
        )
        print(f' Empirical Label Coverage: {weighted_coverage:.3f}')


    # 重新整理并打印所有相关指标
    print(f' Empirical Coverage: {stats["empirical_coverage"]:.3f}')
    print(f' Average Prediction Set Size: {stats["average_prediction_set_size"]:.3f}')
    # print(f' Prediction Set Macro-FPR: {set_metrics["macro_fpr"]:.3f}')
    # print(f' Prediction Set Macro-FNR: {set_metrics["macro_fnr"]:.3f}')

def main():
    parser = get_args_parser()
    args = parser.parse_args()
    args.output_dir = args.output_dir + args.datasets
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    args.mfr_root = f'./data/{args.datasets}/MFR'
    args.data_path = f'./data/{args.datasets}'
    device = setup(args)
    dl_train, dl_calib, dl_val, dl_test, labels = prepare_dataloaders(args)

    args.nb_classes = len(labels)
    
    model, optim, scaler, crit, mix_fn, n_params, temp_param = build_model_optimizer(args, device)

    # OPTIMIZATION: Removed commented-out log_writer logic.
    log_writer = None
    # args.delta_ihds = args.alpha_cp
    if args.eval:
        print("\n-- Running in evaluation-only mode --")
        final_stats = evaluate(dl_test, model, device, is_test=True, cla=labels, args=args)
        run_conformal_prediction(args, device, model, dl_calib, dl_test)
        print(f"Final Test Stats: Acc@1={final_stats['acc1']:.4f}, F1={final_stats['macro_f1']:.4f}, FPR={final_stats['fpr']:.4f}, FNR={final_stats['fnr']:.4f}, ECE={final_stats['ece']:.4f}")

        
        CLS = {"VPN-filetransfer":0,"VPN-VoIP":1,"VPN-traP2P":2,"VPN-Chat":3,"VPN-Email":4,"VPN-Streaming":5,"VPN-Browse":6}

        if args.cp_method == 'ihds':
            # 1. 先进行校准，得到tau
            tau = calibrate_threshold(model, dl_calib, args, device)

            # 2. 再运行混合实验，传入tau
            run_synthetic_mixture_experiment(
                model=model,
                tau=tau,
                delta=args.delta_ihds,
                dl_test=dl_test,
                device=device,
                labels_map=CLS, # 确保您有这个从类别名到索引的字典
                class_A_name='VPN-Chat',   # 您可以从命令行参数读取这些
                class_B_name='VPN-Browse'
            )

        return
    if args.cp_method == 'ihds':
        train_phase(args, device, model, dl_train, dl_val, labels, optim, crit, scaler, mix_fn, log_writer, n_params, temp_param)
    else:
        train_phase_cp(args, device, model, dl_train, dl_val, labels, optim, crit, scaler, mix_fn, log_writer, n_params, temp_param)

    if not args.search:
        print('\n-- Conformal Prediction on calibration/test set --')
        run_conformal_prediction(args, device, model, dl_calib, dl_test)
    
    print('\n-- Final evaluation on test set --')
    final_stats = evaluate(dl_test, model, device, is_test=True, cla=labels, args=args)
    print(f"Final Test Stats: Acc@1={final_stats['acc1']:.4f}, F1={final_stats['macro_f1']:.4f}, FPR={final_stats['fpr']:.4f}, FNR={final_stats['fnr']:.4f}, ECE={final_stats['ece']:.4f}")


if __name__ == '__main__':
    main()