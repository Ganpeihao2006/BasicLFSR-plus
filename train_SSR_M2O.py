import importlib

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

from option import args, apply_ssr_angular_resolution
from utils.utils import create_dir, Logger
from utils.utils_datasets import TrainSetDataLoader
from utils.MultiDegradation import LF_Blur, LF_Bicubic

args.task = 'SSR'
apply_ssr_angular_resolution(args)
args.patch_for_train = 32
args.model_name = 'SparseEPIT_M2O'


def main():
    log_dir, checkpoints_dir, _ = create_dir(args)
    logger = Logger(log_dir, args)
    device = torch.device(args.device)
    if 'cuda' in args.device:
        torch.cuda.set_device(device)

    train_Dataset = TrainSetDataLoader(args)
    train_loader = DataLoader(dataset=train_Dataset, num_workers=args.num_workers,
                              batch_size=args.batch_size, shuffle=True)
    logger.log_string('The number of training data is: %d' % len(train_Dataset))

    MODEL_PATH = 'model.' + args.task + '.' + args.model_name
    MODEL = importlib.import_module(MODEL_PATH)
    net = MODEL.get_model(args).to(device)
    net.apply(MODEL.weights_init)
    criterion = MODEL.get_loss(args).to(device)
    optimizer = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.decay_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.n_steps, gamma=args.gamma)
    cudnn.benchmark = True

    blur_func = LF_Blur(
        kernel_size=args.blur_kernel, blur_type=args.blur_type,
        sig_min=args.sig_min, sig_max=args.sig_max,
        lambda_min=args.lambda_min, lambda_max=args.lambda_max)

    use_amp = getattr(args, 'use_amp', False)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    for epoch in range(args.start_epoch, args.epoch):
        net.train()
        losses = []
        for i, batch in enumerate(train_loader):
            LF = batch[0] if isinstance(batch, (list, tuple)) else batch
            LF = LF.to(device)
            scale = float(args.scale_factor)
            [LF_blur, _, _] = blur_func(LF)
            LF_input = LF_Bicubic(LF_blur, scale=1.0 / scale)
            LF_target = LF
            optimizer.zero_grad()
            if use_amp:
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    out = net(LF_input, {'scale': scale})
                    loss = criterion(out, LF_target)
            else:
                out = net(LF_input, {'scale': scale})
                loss = criterion(out, LF_target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
            if (i + 1) % 50 == 0:
                print('epoch %d iter %d loss %.5f' % (epoch + 1, i + 1, losses[-1]), flush=True)
        mean_loss = sum(losses) / len(losses)
        logger.log_string('epoch %d loss %.5f' % (epoch + 1, mean_loss))
        save_path = str(checkpoints_dir) + '/%s_%.2fx_%s_epoch_%02d_model.pth' % (
            args.model_name, float(args.scale_factor), args.task, epoch + 1)
        torch.save({'epoch': epoch + 1, 'state_dict': net.state_dict()}, save_path)
        logger.log_string('saved %s' % save_path)
        scheduler.step()


if __name__ == '__main__':
    args.device = 'cuda:0'
    args.scale_factor = int(args.scale_factor)
    args.data_list_for_train = ['EPFL', 'HCI_new', 'HCI_old', 'INRIA_Lytro', 'Stanford_Gantry']
    args.data_list_for_train_single = []
    main()
