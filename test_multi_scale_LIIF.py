"""
BasicLFSR + LIIF 多倍率测试脚本
一次加载指定 checkpoint，依次在 1.5x / 2.5x / 3.5x 下测试，
并汇总每个倍率的平均 PSNR/SSIM/LPIPS。
"""
from common import main_test as main
from option import args
import os
import shutil

args.task = 'SSR'
args.angRes = 5
args.angRes_in = args.angRes
args.angRes_out = args.angRes
args.angRes_in_for_test = args.angRes
args.angRes_out_for_test = args.angRes

args.patch_size_for_test = 32
args.stride_for_test = 16
args.minibatch_for_test = 1

args.model_name = 'EPIT_LIIF'
args.variable_scale = False  # 测试时用固定倍率

args.device = 'cuda:0'
args.data_list_for_test = ['EPFL', 'HCI_new', 'HCI_old', 'INRIA_Lytro', 'Stanford_Gantry']

# ------------------------------------------------------------------
# 用户只需要改这里：
# 1) 要测试的 checkpoint 路径
# 2) 要测试的倍率列表
# ------------------------------------------------------------------
CKPT_PATH = './log/SSR_4.0x/EPIT_LIIF/checkpoints/EPIT_LIIF_4.00x_SSR_epoch_39_model.pth'
SCALES = [1.5, 2.5, 3.5]
# ------------------------------------------------------------------

if __name__ == '__main__':
    assert os.path.exists(CKPT_PATH), f'Checkpoint not found: {CKPT_PATH}'
    args.path_pre_pth = CKPT_PATH

    print('=' * 60)
    print(f'Checkpoint: {CKPT_PATH}')
    print(f'Test scales: {SCALES}')
    print('=' * 60)

    for scale in SCALES:
        args.scale_factor = scale
        print(f'\n>>> Testing scale = {scale:.2f}x')
        main(args)

    print('\n' + '=' * 60)
    print('All scale tests finished.')
    print('Results are saved under:')
    for scale in SCALES:
        print(f'  log/SSR_{scale:.1f}x/EPIT_LIIF/results/')
    print('=' * 60)
