# fine-tune.py
import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import numpy as np
import os
import platform
from pathlib import Path
from types import MethodType
from utils.cp import *
from utils.engine import *

import torch
import torch.backends.cudnn as cudnn
import timm
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
try:
    from timm.layers import trunc_normal_
except ImportError:  # timm 0.3.x
    from timm.models.layers import trunc_normal_

import models_backbone
import utils.lr_decay as lrd
import utils.misc as misc
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
import utils.pos_embed as pos_embed
from utils.Dataloader import prepare_dataloaders

def get_args_parser():
    parser = argparse.ArgumentParser(
        description='Fine-tune TraFormer and evaluate conformal prediction methods.'
    )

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
    g_model.add_argument('--model', default='TraFormer', type=str)
    g_model.add_argument('--input_size', default=40, type=int)
    g_model.add_argument('--drop_path', type=float, default=0.1)
    g_model.add_argument('--finetune', default='output_dir/pretrained_model.pth')
    g_model.add_argument(
        '--eval_checkpoint',
        default=None,
        help='Explicit checkpoint for --eval; useful for evaluating several CP rules on one frozen model.',
    )
    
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
    g_data.add_argument(
        '--results_file',
        default=None,
        help='Optional JSON file for machine-readable validation/test/CP metrics.',
    )
    g_data.add_argument('--target_classes', nargs='+', default=None, 
                        help='A list of specific class names to train and test on. e.g., --target_classes VPN-Chat VPN-Browse')
    g_data.add_argument('--calib_file', default=None,
                        help='Optional calibration CSV. Defaults to <data_path>/<shot>/calib.csv when present.')
    g_data.add_argument(
        '--soft_labels_file',
        default=None,
        help=(
            'Explicit SPG probability CSV for training/calibration. Defaults to '
            '<data_path>/<shot>/soft_labels.csv; use an explicit path for audited runs.'
        ),
    )
    g_data.add_argument('--split_group_col', default=None,
                        help="Keep groups disjoint when deriving calibration data; use 'capture' to derive them from flow_id.")
    g_data.add_argument('--num_workers', default=16, type=int)

    # ------ Soft-label & Conformal Prediction ------ #
    g_cp = parser.add_argument_group('Soft-label and Conformal Prediction')
    g_cp.add_argument('--beta_soft', type=float, default=0.2)
    g_cp.add_argument('--temp_soft', type=float, default=0.1)
    g_cp.add_argument('--disable_soft', action='store_true', help='Use plain hard labels, no soft label λ.')
    g_cp.add_argument(
        '--disable_temperature_scaling',
        action='store_true',
        help=(
            'Use raw logits at inference while retaining plausibility vectors; '
            'used for frozen-common-backbone CP-rule ablations.'
        ),
    )
    g_cp.add_argument('--cp_method', type=str, default='ihds', choices=['ihds', 'aps', 'regular','prps'], help='Method for conformal prediction.')
    g_cp.add_argument('--alpha_cp', type=float, default=0.1, help='Significance level for conformal prediction (α).')
    g_cp.add_argument('--delta_ihds', type=float, default=0.1, help='Significance level for Imprecise Highest Density Sets (δ).')
    g_cp.add_argument(
        '--prps_grid_denominator',
        type=int,
        default=9,
        help='Simplex-lattice denominator for the explicitly approximate PRPS-grid diagnostic.',
    )
    g_cp.add_argument(
        '--prps_max_grid_points',
        type=int,
        default=200000,
        help='Safety cap for PRPS-grid lattice size.',
    )
    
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


def best_checkpoint_path(args):
    suffix = 'non' if args.nonvpn else ''
    output_dir = Path(getattr(args, 'output_dir', f'modelpth/{args.datasets}'))
    return output_dir / f'checkpoint-best_model_{args.cp_method}{suffix}.pth'


def checkpoint_path_for_run(args):
    """Return the checkpoint requested by the current train/eval mode."""
    if args.eval:
        return Path(args.eval_checkpoint) if args.eval_checkpoint else best_checkpoint_path(args)
    return Path(args.finetune) if args.finetune else None


def method_uses_learned_temperature(
    cp_method, disable_soft=False, disable_temperature_scaling=False
):
    """Only credal methods use the learned logit temperature."""
    return (
        cp_method in {'ihds', 'prps'}
        and not disable_soft
        and not disable_temperature_scaling
    )


def ensure_timm_forward_compatibility(model):
    """Adapt old custom ``forward_features(x)`` overrides to modern timm."""
    feature_parameters = inspect.signature(model.forward_features).parameters.values()
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in feature_parameters
    )
    if accepts_kwargs or 'attn_mask' in inspect.signature(model.forward_features).parameters:
        return model

    forward_parameters = inspect.signature(model.forward).parameters
    if 'attn_mask' not in forward_parameters:
        return model

    def legacy_forward(self, samples, *unused_args, **unused_kwargs):
        # The project's custom feature path already pools and applies fc_norm,
        # matching timm 0.3.x; modern ``forward_head`` would pool/norm twice.
        return self.head(self.forward_features(samples))

    model.forward = MethodType(legacy_forward, model)
    print(f"Enabled timm compatibility forward for {type(model).__name__}")
    return model


def build_model_optimizer(args, device):
    """Builds the model, optimizer, loss function, and other components."""
    model = models_backbone.__dict__[args.model](num_classes=args.nb_classes, drop_path_rate=args.drop_path)
    ensure_timm_forward_compatibility(model)

    # Attach temperature before loading checkpoints so a learned value is restored.
    temp_param = torch.nn.Parameter(torch.ones(1, device=device) * args.temp_soft)
    temp_param.requires_grad_(False)
    model.temp_param = temp_param
    model.apply_temperature_scaling = method_uses_learned_temperature(
        args.cp_method,
        args.disable_soft,
        args.disable_temperature_scaling,
    )

    checkpoint_path = checkpoint_path_for_run(args)
    if checkpoint_path is not None:
        if os.path.exists(checkpoint_path):
            print(f'Loading checkpoint: {checkpoint_path}')
            # Project checkpoints include an argparse.Namespace alongside weights.
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            ckpt_model = ckpt.get('model', {})
            
            pos_embed.interpolate_pos_embed(model, ckpt_model)
            
            msg = model.load_state_dict(ckpt_model, strict=False)
            print(msg)
            args.temp_soft = temp_param.detach().item()
            print(f"Restored checkpoint temperature: {temp_param.detach().item():.6f}")
            
            # Re-initialize the head
            if not args.eval:
                print("--- Re-initializing model head for fine-tuning. ---")
                trunc_normal_(model.head.weight, std=2e-5)
        else:
            if args.eval:
                raise FileNotFoundError(f"Evaluation checkpoint not found: {checkpoint_path}")
            print(f"Warning: Checkpoint path not found at {checkpoint_path}. Training from scratch.")

    model.to(device)

    # ---- Optimizer and Loss Scaler ---- #
    eff_bs = args.batch_size * args.accum_iter
    if args.lr is None:
        args.lr = args.blr * eff_bs / 256
    print(f'Effective BS: {eff_bs} | LR: {args.lr:.2e}')
    
    param_groups = lrd.param_groups_lrd(model, args.weight_decay, no_weight_decay_list=model.no_weight_decay(), layer_decay=args.layer_decay)
    param_groups.append({
        'params': [temp_param],
        'lr': 0.0,
        'lr_scale': 0.1,
        'weight_decay': 0.0,
        'name': 'temperature',
    })
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler()

    # ---- Mixup and Criterion ---- #
    mixup_fn = None
    if args.mixup > 0. or args.cutmix > 0.:
        if not args.disable_soft:
            raise ValueError(
                "mixup/cutmix is not supported with plausibility-vector training because "
                "the semantic targets would no longer align with the mixed inputs"
            )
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


def phase_state(epoch, p1, p2, target_beta):
    """Return phase name, semantic-loss weight, and whether temperature is trainable."""
    if epoch < p1:
        return 'hard-label warm-up', 0.0, False
    if epoch < p1 + p2:
        progress = (epoch - p1 + 1) / max(p2, 1)
        return 'soft-label warm-up', target_beta * progress, False
    return 'temperature fine-tuning', target_beta, target_beta > 0


def set_trainable_phase(model, temp_param, tune_temperature):
    """Train the backbone or the scalar temperature, never both in phase III."""
    for parameter in model.parameters():
        parameter.requires_grad_(not tune_temperature)
    temp_param.requires_grad_(tune_temperature)


def phase_lr_schedule(epoch, p1, p2, p3, warmup_epochs):
    """Return phase-local epoch, horizon, and warm-up length.

    Backbone selection must not depend on the number of subsequent
    temperature-only epochs, so phase III starts a separate cosine schedule.
    """
    backbone_epochs = p1 + p2
    if epoch < backbone_epochs:
        return epoch, max(backbone_epochs, 1), min(warmup_epochs, backbone_epochs)
    return epoch - backbone_epochs, max(p3, 1), 0


def restore_best_weights(model, args, reason='final evaluation'):
    """Restore the method-specific validation-selected checkpoint."""
    checkpoint_path = best_checkpoint_path(args)
    if not checkpoint_path.is_file():
        print(f"Warning: no best checkpoint to restore for {reason}: {checkpoint_path}")
        return False
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    print(f"Restored validation-selected weights for {reason}: {checkpoint_path}")
    return True


def train_phase(args, device, model, dl_train, dl_val, labels, optimizer, criterion, scaler, mixup_fn, log_writer, n_params, temp_param):
    """Main training and evaluation loop with 3-phase scheduling."""
    p1, p2 = args.p1, args.p2
    target_beta = 0.0 if args.disable_soft else args.beta_soft
    temperature_phase_enabled = args.p3 > 0 and target_beta > 0
    temperature_epochs = args.p3 if temperature_phase_enabled else 0
    total_epochs = p1 + p2 + temperature_epochs
    if args.p3 > 0 and not temperature_phase_enabled:
        print('Skipping Phase III because the soft-label loss weight is zero.')
    print(f'Start training for {total_epochs} epochs')

    early_stop = EarlyStopping(patience=args.es_patience, min_delta=args.es_min_delta, monitor=args.es_monitor_metric, mode=args.es_mode)

    backbone_stopped = False
    temperature_was_trained = False
    last_completed_epoch = args.start_epoch - 1
    for epoch in range(args.start_epoch, total_epochs):
        if backbone_stopped and epoch < p1 + p2:
            continue
        phase_name, beta, tune_temperature = phase_state(epoch, p1, p2, target_beta)
        if tune_temperature and epoch == p1 + p2:
            restore_best_weights(model, args, reason='phase III temperature tuning')
        set_trainable_phase(model, temp_param, tune_temperature)
        if epoch in {args.start_epoch, p1, p1 + p2}:
            print(f"--- Entering {phase_name}: beta={beta:.4f} ---")

        args.beta_soft = beta
        args.temp_soft = temp_param.detach().item()
        temperature_before = temp_param.detach().item()
        schedule_epoch, schedule_total, schedule_warmup = phase_lr_schedule(
            epoch, p1, p2, args.p3, args.warmup_epochs
        )
        train_one_epoch(
            model=model,
            criterion=criterion,
            data_loader=dl_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            loss_scaler=scaler,
            max_norm=args.clip_grad,
            mixup_fn=mixup_fn,
            log_writer=log_writer,
            args=args,
            temperature_only=tune_temperature,
            schedule_epoch=schedule_epoch,
            schedule_total_epochs=schedule_total,
            schedule_warmup_epochs=schedule_warmup,
        )
        last_completed_epoch = epoch
        temperature_was_trained = temperature_was_trained or tune_temperature
        args.temp_soft = temp_param.detach().item()
        print(
            f"Epoch {epoch} schedule: phase='{phase_name}', beta={beta:.4f}, "
            f"temperature={temperature_before:.6f}->{args.temp_soft:.6f}"
        )
            

        is_backbone_boundary = not tune_temperature and epoch == p1 + p2 - 1
        if epoch % 10 == 0 or epoch == total_epochs - 1 or is_backbone_boundary:
            val_stats = evaluate(dl_val, model, device, args=args)
            print(f"Epoch {epoch}: Val_Acc@1={val_stats['acc1']:.4f}, Val_F1={val_stats['macro_f1']:.4f}")

            if not tune_temperature and early_stop(
                val_stats[args.es_monitor_metric], epoch, model, optimizer, scaler, args
            ):
                if temperature_phase_enabled:
                    print(
                        "Backbone early stopping triggered; skipping the remaining backbone "
                        "epochs and continuing with Phase III from the best checkpoint."
                    )
                    backbone_stopped = True
                else:
                    print("Early stopping triggered. Loading best model for final evaluation.")
                    restore_best_weights(model, args)
                    break
    if temperature_was_trained:
        args.temp_soft = temp_param.detach().item()
        checkpoint_name = f"best_model_{args.cp_method}{'non' if args.nonvpn else ''}"
        misc.save_model(
            args=args,
            epoch=last_completed_epoch,
            model=model,
            model_without_ddp=model,
            optimizer=optimizer,
            loss_scaler=scaler,
            name=checkpoint_name,
        )
        print(
            f"Saved temperature-tuned checkpoint: {best_checkpoint_path(args)} "
            f"(temperature={args.temp_soft:.6f})"
        )
    restore_best_weights(model, args)
    args.temp_soft = temp_param.detach().item()
    print("\n--- Training complete. ---")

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
                restore_best_weights(model, args)
                break
    restore_best_weights(model, args)
    print("\n--- Training complete. ---")

# _{args.calib*10}

def run_conformal_prediction(args, device, model, dl_calib, dl_test):
    """Runs the chosen conformal prediction method and prints results."""
    print(f"\n-- Running Conformal Prediction using '{args.cp_method}' method --")

    if args.cp_method == 'ihds':
        inference_model = TemperatureScaledInferenceModel(model, args.temp_soft)
        stats = compute_conformal_metrics_with_credal_region(inference_model, args, dl_calib, dl_test, device)
        print(f'IHDS Results (Alpha={args.alpha_cp}, Delta={args.delta_ihds}):')
    elif args.cp_method == 'aps':
        stats = compute_aps_metrics(model, args, dl_calib, dl_test, device, alpha=args.alpha_cp)
        print(f'APS Baseline Results (Alpha={args.alpha_cp}):')
    elif args.cp_method == 'regular':
        stats = compute_regular_cp_metrics(model, args, dl_calib, dl_test, device, alpha=args.alpha_cp)
        print(f'Regular CP Baseline Results (Alpha={args.alpha_cp}):')
    elif args.cp_method == 'prps':
        inference_model = TemperatureScaledInferenceModel(model, args.temp_soft)
        stats = compute_prps_approximation(inference_model, args, dl_calib, dl_test, device)
        print(f'PRPS-grid diagnostic (Alpha={args.alpha_cp}, Delta={args.delta_ihds}):')
    else:
        raise ValueError(f"Unknown cp_method: {args.cp_method}")

    if args.cp_method == 'ihds':
        weighted_coverage = stats.get('weighted_label_coverage')
        if weighted_coverage is None:
            print(' Empirical Label Coverage: unavailable (test plausibility vectors not supplied)')
        else:
            print(f' Empirical Label Coverage: {weighted_coverage:.3f}')
    if 'empirical_coverage' in stats:
        print(f' Empirical Hard-Label Coverage: {stats["empirical_coverage"]:.3f}')
    print(f' Average Prediction Set Size: {stats["average_prediction_set_size"]:.3f}')
    return stats


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _distribution_version(name, fallback=None):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return fallback


def runtime_provenance(args):
    """Record the software/accelerator state of this exact result process.

    Seeds make the runs controlled and auditable, but cuDNN benchmarking and
    non-deterministic kernels mean this record does not claim bitwise replay.
    """
    cuda_available = bool(torch.cuda.is_available())
    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    'index': index,
                    'name': properties.name,
                    'compute_capability': [properties.major, properties.minor],
                    'total_memory_bytes': int(properties.total_memory),
                }
            )
    warn_only = None
    if hasattr(torch, 'is_deterministic_algorithms_warn_only_enabled'):
        warn_only = bool(torch.is_deterministic_algorithms_warn_only_enabled())
    return {
        'schema_version': 1,
        'versions': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'scipy': _distribution_version('scipy'),
            'scikit_learn': _distribution_version('scikit-learn'),
            'pytorch': torch.__version__,
            'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'timm': getattr(timm, '__version__', _distribution_version('timm')),
        },
        'device': {
            'requested': str(args.device),
            'cuda_available': cuda_available,
            'visible_gpu_count': len(devices),
            'current_cuda_device': (
                int(torch.cuda.current_device()) if cuda_available else None
            ),
            'gpus': devices,
        },
        'determinism': {
            'torch_deterministic_algorithms': bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            'torch_deterministic_warn_only': warn_only,
            'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
            'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
        },
        'reproducibility_scope': (
            'seed-controlled and auditable; not a claim of bitwise reproducibility'
        ),
    }


def temperature_provenance(args, temperature_applied):
    """Return raw, clipped, and actually applied forward temperatures."""
    raw = float(getattr(args, 'temp_soft', 1.0))
    if not np.isfinite(raw):
        raise ValueError(f'raw temperature must be finite, got {raw}')
    clipped = float(np.clip(raw, 1e-4, 1e4))
    return {
        'raw_temperature': raw,
        'clipped_temperature': clipped,
        'effective_temperature': clipped if temperature_applied else 1.0,
        'temperature_forward_mode': (
            'clipped-scalar-division' if temperature_applied else 'disabled-identity'
        ),
    }


def summarize_cp_stats(stats):
    """Drop per-sample arrays while retaining every scalar CP diagnostic."""
    return {
        key: _json_ready(value)
        for key, value in stats.items()
        if not key.startswith('all_')
    }


def _sha256(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _file_provenance(path, *, required=True):
    path = Path(path)
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"provenance input is missing: {path}")
        return None
    return {
        'path': str(path),
        'size_bytes': path.stat().st_size,
        'sha256': _sha256(path),
    }


def _mfr_role_provenance(csv_path, mfr_root):
    """Hash the exact image bytes addressed by one role CSV."""
    csv_path = Path(csv_path)
    mfr_root = Path(mfr_root)
    digest = hashlib.sha256()
    rows = 0
    total_bytes = 0
    with csv_path.open(newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source)
        if not {'flow_id', 'label'} <= set(reader.fieldnames or ()):
            raise ValueError(f"role CSV lacks flow_id/label for MFR provenance: {csv_path}")
        for record in reader:
            flow_id = str(record['flow_id'])
            label = str(record['label'])
            pcap_stem, image_index = flow_id.rsplit('_', 1)
            relative_path = Path(label) / pcap_stem / f'flow_{image_index}.png'
            image_path = mfr_root / relative_path
            if not image_path.is_file():
                raise FileNotFoundError(f"MFR provenance image is missing: {image_path}")
            digest.update(relative_path.as_posix().encode('utf-8'))
            digest.update(b'\0')
            with image_path.open('rb') as image_source:
                for chunk in iter(lambda: image_source.read(1024 * 1024), b''):
                    digest.update(chunk)
            digest.update(b'\0')
            rows += 1
            total_bytes += image_path.stat().st_size
    return {
        'role_csv': str(csv_path),
        'image_count': rows,
        'total_image_bytes': total_bytes,
        'ordered_path_and_content_sha256': digest.hexdigest(),
    }


def result_input_provenance(args, mode):
    """Freeze every tabular/model/source input used by a result document.

    Selection mode intentionally records only train/validation inputs.  Reading
    calibration or test files merely to hash them would itself violate the
    validation-only selection protocol.
    """
    split_dir = Path(args.data_path) / str(args.shot)
    roles = ('train', 'val') if mode == 'validation_only_search' else (
        'train', 'val', 'calib', 'test'
    )
    inputs = {
        role: _file_provenance(split_dir / f'{role}.csv')
        for role in roles
    }
    inputs['mfr'] = {
        'root': str(Path(args.mfr_root)),
        'roles': {
            role: _mfr_role_provenance(
                split_dir / f'{role}.csv', args.mfr_root
            )
            for role in roles
        },
    }
    if not args.disable_soft:
        soft_labels = (
            Path(args.soft_labels_file)
            if args.soft_labels_file
            else split_dir / 'soft_labels.csv'
        )
        inputs['soft_labels'] = _file_provenance(soft_labels)

    if mode == 'validation_only_search':
        inputs['checkpoint'] = None
    else:
        checkpoint = (
            Path(args.eval_checkpoint)
            if args.eval and args.eval_checkpoint
            else best_checkpoint_path(args)
        )
        inputs['checkpoint'] = _file_provenance(checkpoint)
    inputs['sources'] = [
        _file_provenance(path)
        for path in (
            Path(__file__),
            Path(__file__).parent / 'utils' / 'engine.py',
            Path(__file__).parent / 'utils' / 'cp.py',
            Path(__file__).parent / 'utils' / 'Dataloader.py',
            Path(__file__).parent / 'models_backbone.py',
            Path(__file__).parent / 'utils' / 'lr_sched.py',
            Path(__file__).parent / 'utils' / 'lr_decay.py',
            Path(__file__).parent / 'utils' / 'misc.py',
            Path(__file__).parent / 'utils' / 'pos_embed.py',
        )
    ]
    return inputs


def write_results(args, payload):
    if not args.results_file:
        return
    path = Path(args.results_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    temperature_applied = method_uses_learned_temperature(
        args.cp_method,
        args.disable_soft,
        args.disable_temperature_scaling,
    )
    temperatures = temperature_provenance(args, temperature_applied)
    mode = payload.get('mode')
    document = {
        'schema_version': 1,
        'arguments': _json_ready(vars(args)),
        'checkpoint': str(
            Path(args.eval_checkpoint)
            if args.eval and args.eval_checkpoint
            else best_checkpoint_path(args)
        ),
        'temperature_applied': temperature_applied,
        'learned_temperature': (
            temperatures['raw_temperature']
            if temperature_applied
            else None
        ),
        **temperatures,
        'runtime_provenance': runtime_provenance(args),
        'input_files': result_input_provenance(args, mode),
        **_json_ready(payload),
    }
    path.write_text(json.dumps(document, indent=2, sort_keys=True), encoding='utf-8')
    print(f'Wrote machine-readable results: {path}')


def main():
    parser = get_args_parser()
    args = parser.parse_args()
    if args.cp_method == 'prps' and not args.eval:
        parser.error(
            "PRPS-grid is an evaluation-only diagnostic. Train an IHDS model first, "
            "then supply its frozen checkpoint with --eval --eval_checkpoint."
        )
    output_dir = Path(args.output_dir)
    if output_dir.name != args.datasets:
        output_dir = output_dir / args.datasets
    args.output_dir = str(output_dir)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.mfr_root == 'mfr_path':
        args.mfr_root = f'./data/{args.datasets}/MFR'
    if args.data_path == 'root_path':
        args.data_path = f'./data/{args.datasets}'
    device = setup(args)
    dl_train, dl_calib, dl_val, dl_test, labels = prepare_dataloaders(args)

    args.nb_classes = len(labels)
    
    model, optim, scaler, crit, mix_fn, n_params, temp_param = build_model_optimizer(args, device)

    log_writer = None
    # args.delta_ihds = args.alpha_cp
    if args.eval:
        print("\n-- Running in evaluation-only mode --")
        final_stats = evaluate(dl_test, model, device, is_test=True, cla=labels, args=args)
        cp_stats = run_conformal_prediction(args, device, model, dl_calib, dl_test)
        print(f"Final Test Stats: Acc@1={final_stats['acc1']:.4f}, F1={final_stats['macro_f1']:.4f}, FPR={final_stats['fpr']:.4f}, FNR={final_stats['fnr']:.4f}, ECE={final_stats['ece']:.4f}")
        write_results(
            args,
            {
                'mode': 'evaluation',
                'test_metrics': final_stats,
                'conformal_metrics': summarize_cp_stats(cp_stats),
            },
        )
        return
    if args.cp_method == 'ihds':
        train_phase(args, device, model, dl_train, dl_val, labels, optim, crit, scaler, mix_fn, log_writer, n_params, temp_param)
    else:
        train_phase_cp(args, device, model, dl_train, dl_val, labels, optim, crit, scaler, mix_fn, log_writer, n_params, temp_param)

    validation_stats = evaluate(dl_val, model, device, args=args)
    if args.search:
        # Hyperparameter selection must not inspect the calibration threshold or
        # final test sample.  The selected configuration is rerun separately
        # with --search disabled only after it has been frozen.
        print(
            f"Validation-only search result: Acc@1={validation_stats['acc1']:.4f}, "
            f"F1={validation_stats['macro_f1']:.4f}, ECE={validation_stats['ece']:.4f}"
        )
        write_results(
            args,
            {'mode': 'validation_only_search', 'validation_metrics': validation_stats},
        )
        return

    print('\n-- Conformal Prediction on calibration/test set --')
    cp_stats = run_conformal_prediction(args, device, model, dl_calib, dl_test)
    
    print('\n-- Final evaluation on test set --')
    final_stats = evaluate(dl_test, model, device, is_test=True, cla=labels, args=args)
    print(f"Final Test Stats: Acc@1={final_stats['acc1']:.4f}, F1={final_stats['macro_f1']:.4f}, FPR={final_stats['fpr']:.4f}, FNR={final_stats['fnr']:.4f}, ECE={final_stats['ece']:.4f}")
    write_results(
        args,
        {
            'mode': 'final',
            'validation_metrics': validation_stats,
            'test_metrics': final_stats,
            'conformal_metrics': summarize_cp_stats(cp_stats),
        },
    )


if __name__ == '__main__':
    main()
