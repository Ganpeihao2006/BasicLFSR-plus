from common import main_test as main
from option import args
import os

args.task = 'SSR'
args.angRes = 5
args.angRes_in = args.angRes
args.angRes_out = args.angRes
args.angRes_in_for_test = args.angRes
args.angRes_out_for_test = args.angRes

args.patch_size_for_test = 32
args.stride_for_test = 16
args.minibatch_for_test = 1

# ---------- 测试倍率 ----------
args.model_name = 'EPIT_LIIF'
args.variable_scale = False          # 测试时用固定倍率
args.scale_factor = 1.5              # 任意浮点倍率

if __name__ == '__main__':
    args.device = 'cuda:0'

    args.data_list_for_test = ['EPFL', 'HCI_new', 'HCI_old', 'INRIA_Lytro', 'Stanford_Gantry']

    # 替换为训练保存的权重路径
    args.path_pre_pth = './log/SSR_1.5x/EPIT_LIIF/checkpoints/EPIT_LIIF_1.50x_SSR_epoch_XX_model.pth'

    main(args)
