import argparse
import datetime
import numpy as np
import os
import time
from pathlib import Path

from sklearn.externals.array_api_compat.numpy import True_
from utils.Dataloader import prepare_dataloaders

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
from utils.engine import EarlyStopping, train_one_epoch, evaluate, compute_conformal_metrics

# --------------------------------------------------------------------- #
#                               ArgParser                               #
# --------------------------------------------------------------------- #
def get_args_parser():
    parser = argparse.ArgumentParser()

    # ------ Training phases ------ #
    g_train = parser.add_argument_group('Training')
    g_train.add_argument('--batch_size', default=128, type=int)
    g_train.add_argument('--phase1_epochs', type=int, default=5,
                         help='Phase-I epochs (β=0)')
    g_train.add_argument('--phase2_epochs', type=int, default=100,
                         help='Phase-II epochs (β warm-up)')
    g_train.add_argument('--phase3_epochs', type=int, default=50,
                         help='Phase-III epochs (temperature fine-tune)')
    g_train.add_argument('--alpha_cp', type=float, default=0.1,
                         help='Significance level for conformal prediction')
    g_train.add_argument('--accum_iter', default=1, type=int)

    # ------ Early-stopping ------ #
    g_train.add_argument('--es_patience', type=int, default=10)
    g_train.add_argument('--es_min_delta', type=float, default=1e-3)
    g_train.add_argument('--es_monitor_metric', type=str, default='acc1')
    g_train.add_argument('--es_mode', type=str, default=None, choices=['min', 'max'])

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
    g_optim.add_argument('--lr', type=float, default=None)
    g_optim.add_argument('--blr', type=float, default=2e-3)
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
    g_data.add_argument('--mfr_root', default='./data/ISCXVPN2016/OUT_UNIFIED/MFR')
    g_data.add_argument('--data_path', default='./data/ISCXVPN2016')
    g_data.add_argument('--nb_classes', default=-1, type=int)
    g_data.add_argument('--shot', default=1000, type=int)
    g_data.add_argument('--calib', default=0.1, type=float)
    g_data.add_argument('--output_dir', default='')
    g_data.add_argument('--log_dir', default='./output_dir')
    g_data.add_argument('--device', default='cuda')
    g_data.add_argument('--seed', default=0, type=int)
    g_data.add_argument('--resume', default='')
    g_data.add_argument('--start_epoch', default=0, type=int)
    g_data.add_argument('--eval', action='store_true')

    # ------ Soft-label & CP ------ #
    g_train.add_argument('--beta_soft', type=float, default=0.2)
    g_train.add_argument('--temp_soft', type=float, default=0.1)
    g_train.add_argument('--ihds', action='store_true')
    g_train.add_argument('--disable_soft', action='store_true',
                        help='Use plain hard labels, no soft label λ.')
    return parser


# --------------------------------------------------------------------- #
#                           Setup utilities                             #
# --------------------------------------------------------------------- #
def setup(args):
    print('Job dir:', os.path.dirname(os.path.realpath(__file__)))
    print("Command line args:\n" + " ".join(f"{k}={v}" for k, v in vars(args).items()))
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True
    return device


# --------------------------------------------------------------------- #
#                  Build model / optimizer / criterion                  #
# --------------------------------------------------------------------- #
def build_model_optimizer(args, device):
    model = models_YaTC.__dict__[args.model](
        num_classes=args.nb_classes, drop_path_rate=args.drop_path)

    if args.finetune and not args.eval:
        ckpt = torch.load(args.finetune, map_location='cpu')
        print(f'Load pre-trained checkpoint: {args.finetune}')
        ckpt_model = ckpt['model']
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in ckpt_model and ckpt_model[k].shape != state_dict[k].shape:
                print('Remove', k)
                del ckpt_model[k]
        pos_embed.interpolate_pos_embed(model, ckpt_model)
        msg = model.load_state_dict(ckpt_model, strict=False)
        print(msg)
        trunc_normal_(model.head.weight, std=2e-5)

    model.to(device)

    # ---- learnable global temperature ---- #
    temp_param = torch.nn.Parameter(torch.ones(1, device=device) * args.temp_soft)
    temp_param.requires_grad_(False)
    model.temp_param = temp_param  # attach

    eff_bs = args.batch_size * args.accum_iter
    if args.lr is None:
        args.lr = args.blr * eff_bs / 256

    print(f'Effective BS: {eff_bs} | LR: {args.lr:.2e}')
    param_groups = lrd.param_groups_lrd(
        model, args.weight_decay,
        no_weight_decay_list=model.no_weight_decay(),
        layer_decay=args.layer_decay)
    param_groups.append({'params': [temp_param], 'lr': 0.0})  # frozen at start
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler()

    mixup_fn = None
    if args.mixup > 0. or args.cutmix > 0.:
        mixup_fn = Mixup(mixup_alpha=args.mixup, cutmix_alpha=args.cutmix,
                         prob=0.5, switch_prob=0.5, mode='batch',
                         label_smoothing=args.smoothing,
                         num_classes=args.nb_classes)

    if mixup_fn is not None:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    misc.load_model(args, model_without_ddp=model,
                    optimizer=optimizer, loss_scaler=loss_scaler)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Params (M): {n_params/1e6:.2f}')

    return model, optimizer, loss_scaler, criterion, mixup_fn, n_params, temp_param


# --------------------------------------------------------------------- #
#                           Train / Evaluate                            #
# --------------------------------------------------------------------- #
def train_and_evaluate(args, device, model,
                       dl_train, dl_val, labels,
                       optimizer, criterion, scaler,
                       mixup_fn, log_writer, n_params, temp_param):

    p1, p2 = args.phase1_epochs, args.phase2_epochs
    p12, p3 = p1 + p2, args.phase3_epochs
    total_epochs = p12 + p3
    print(f'Start training for {total_epochs} epochs')

    early_stop = EarlyStopping(args.es_patience, args.es_min_delta,
                               args.es_monitor_metric, args.es_mode)

    for epoch in range(args.start_epoch, total_epochs):

        # ---------- Phase scheduling ---------- #
        if epoch < p1:                  # Phase-I
            beta = 0.0
            temp_param.requires_grad_(False)
            for p in model.parameters():
                p.requires_grad_(True)

        elif epoch < p12:              # Phase-II
            # pct = (epoch - p1) / p2
            # beta = args.beta_soft * 0.5 * (1 - math.cos(math.pi * pct))

            pct = (epoch - p1 + 1) / p2
            beta = args.beta_soft * pct
            temp_param.requires_grad_(False)

        else:                          # Phase-III
            beta = args.beta_soft
            if not temp_param.requires_grad:
                # freeze backbone once
                for p in model.parameters():
                    if p is not temp_param:
                        p.requires_grad_(False)
                temp_param.requires_grad_(True)
                optimizer = torch.optim.Adam([temp_param],
                                              lr=args.lr * 0.1)

        args.beta_soft = beta
        args.temp_soft = temp_param.item()

        train_stats = train_one_epoch(model, criterion, dl_train, optimizer,
                                      device, epoch, scaler,
                                      args.clip_grad, mixup_fn,
                                      log_writer=log_writer, args=args)

        if epoch % 10 == 0:
            val_stats = evaluate(dl_val, model, device)
            acc1 = val_stats['acc1']
            macro_f1 = val_stats['macro_f1']
            print(f'Epoch {epoch}: acc={acc1:.4f}  F1={macro_f1:.4f}')

            if early_stop(acc1, epoch, model, optimizer, scaler, args):
                break


# --------------------------------------------------------------------- #
#                         Conformal Prediction                          #
# --------------------------------------------------------------------- #
def run_conformal_prediction(args, device, model,
                             dl_calib, dl_test):
    stats = compute_conformal_metrics(model,args,dl_calib, dl_test, device, alpha=args.alpha_cp, use_ihds=args.ihds)
    print(f'\nCP Results (Alpha={args.alpha_cp}): cover={stats["empirical_coverage"]:.4f}  '
          f'Average Prediction Set Size: {stats["average_prediction_set_size"]:.2f}  '
          f'Conformal Threshold (q_hat): {stats["conformal_threshold"]:.4f}  '
          f'FPR: {stats["fpr"]:.4f}')

# --------------------------------------------------------------------- #
#                                 Main                                  #
# --------------------------------------------------------------------- #
def main():
    parser = get_args_parser()
    args = parser.parse_args()

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = setup(args)
    dl_train, dl_calib, dl_val, dl_test, labels = prepare_dataloaders(args)

    args.nb_classes = len(labels)
    model, optim, scaler, crit, mix_fn, n_params, temp_param = \
        build_model_optimizer(args, device)

    log_writer = None
    # if args.log_dir and not args.eval:
    #     os.makedirs(args.log_dir, exist_ok=True)
    #     log_writer = SummaryWriter(args.log_dir)

    if args.eval:
        evaluate(dl_val, model, device)
        run_conformal_prediction(args, device, model, dl_calib, dl_test)
        return

    train_and_evaluate(args, device, model,
                       dl_train, dl_val, labels,
                       optim, crit, scaler,
                       mix_fn, log_writer, n_params, temp_param)

    print('\n-- CP on calibration/test set --')
    run_conformal_prediction(args, device, model, dl_calib, dl_test)

    print('\n-- Final evaluation on test set --')
    final_stats = evaluate(dl_test, model, device, is_test=True, cla=labels)
    print(f'Final acc={final_stats["acc1"]:.2f}  '
          f'F1={final_stats["macro_f1"]:.4f}  '
          f'FPR={final_stats["fpr"]:.4f}  '
          f'FNR={final_stats["fnr"]:.4f}  '
          )


if __name__ == '__main__':
    main()