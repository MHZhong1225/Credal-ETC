import time
from collections import defaultdict, deque

import torch
from pathlib import Path

import datetime
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# inf = float('inf') # Using float('inf') directly is fine
def plot_confusion_matrix(y_true, y_pred, class_labels, output_filename="confusion_matrix.pdf"):
    """
    计算、绘制并保存混淆矩阵热力图。
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # 将混淆矩阵归一化，以百分比形式显示，更具可读性
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    # 处理NaN（当某一行全为0时可能出现），将其替换为0
    cm_normalized = np.nan_to_num(cm_normalized)

    plt.figure(figsize=(8, 6), constrained_layout=True)
    plt.rcParams.update({
    "font.family": "serif",
    "font.size": 18,
    "axes.labelsize": 23,
    "axes.titlesize": 18,
    "legend.fontsize": 14,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    })
    # sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="BuGn", linewidths=.5, cbar_kws={'ticks': [], 'label': ''})

    sns.heatmap(
        cm_normalized, 
        annot=True,          # 在单元格中显示数值
        fmt=".2f",           # 格式化为百分比，保留两位小数
        cmap='BuGn',        # 使用蓝色系的热力图
        linewidths=.5,
        # xticklabels=class_labels,
        yticklabels=class_labels,
        cbar_kws={'ticks': []}
    )
    
    plt.title('Confusion Matrix') # , fontsize=16
    plt.ylabel('Label') # 12
    plt.xlabel('Predicted')
    plt.xticks(rotation=0, ha="right") # 12
    plt.yticks(rotation=45)
    
    # plt.tight_layout() # 自动调整布局

    # plt.savefig(output_filename, dpi=300) # 保存为高分辨率图像
    plt.savefig(output_filename, format='pdf') # , bbox_inches='tight'
    plt.close() # 关闭图像，释放内存
    
    print(f"✅ 混淆矩阵热力图已保存至: {output_filename}")

class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        No-op for non-distributed training.
        """
        return
        # Original distributed logic removed:
        # if not is_dist_avail_and_initialized():
        #     return
        # t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        # dist.barrier()
        # dist.all_reduce(t)
        # t = t.tolist()
        # self.count = int(t[0])
        # self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes() # This will now call the no-op method

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = [
            header,
            '[{0' + space_fmt + '}/{1}]',
            '{meters}',
            'eta: {eta}',
            'time: {time}',
            'data: {data}'
        ]
        if torch.cuda.is_available():
            log_msg.append('max mem: {memory:.0f}')
        log_msg = self.delimiter.join(log_msg)
        # MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                pass
            #     eta_seconds = iter_time.global_avg * (len(iterable) - i)
            #     eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
            #     if torch.cuda.is_available():
            #         print(log_msg.format(
            #             i, len(iterable), eta=eta_string,
            #             meters=str(self),
            #             time=str(iter_time), data=str(data_time),
            #             memory=torch.cuda.max_memory_allocated() / MB))
            #     else:
            #         print(log_msg.format(
            #             i, len(iterable), eta=eta_string,
            #             meters=str(self),
            #             time=str(iter_time), data=str(data_time)))
            # i += 1
            # end = time.time()
        # total_time = time.time() - start_time
        # total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        # print('{} Total time: {} ({:.4f} s / it)'.format(
        #     header, total_time_str, total_time / len(iterable)))

# Removed all distributed setup functions:
# setup_for_distributed, is_dist_avail_and_initialized, get_world_size,
# get_rank, is_main_process, save_on_master, init_distributed_mode


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True):
        self._scaler.scale(loss).backward(create_graph=create_graph) # type: ignore[reportAttributeAccessIssue]
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                self._scaler.unscale_(optimizer)  # unscale the gradients of optimizer's assigned params in-place
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                self._scaler.unscale_(optimizer)
                norm = get_grad_norm_(parameters)
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            norm = None
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def get_grad_norm_(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == float('inf'): # Changed inf to float('inf')
        total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
    else:
        total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]), norm_type)
    return total_norm

def save_model(args, epoch, model, model_without_ddp, optimizer, loss_scaler, name=None):
    output_dir = Path(args.output_dir)
    if name is None:
        name = str(epoch)
    if loss_scaler is not None:
        checkpoint_paths = [output_dir / ('checkpoint-%s.pth' % name)]
        for checkpoint_path in checkpoint_paths:
            to_save = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'scaler': loss_scaler.state_dict(),
                'args': args,
            }
            # Directly save, no save_on_master needed
            torch.save(to_save, checkpoint_path) 
    else:
        client_state = {'epoch': epoch}
        # Assuming model has a save_checkpoint method, otherwise this part might need adjustment
        model.save_checkpoint(save_dir=args.output_dir, tag="checkpoint-%s" % name, client_state=client_state)


def load_model(args, model_without_ddp, optimizer, loss_scaler): # Renamed model to model_without_ddp in signature for clarity
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
        print("Resume checkpoint %s" % args.resume)
        if 'optimizer' in checkpoint and 'epoch' in checkpoint and not (hasattr(args, 'eval') and args.eval):
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
            print("With optim & sched!")


