from common import main
from option import args

args.task = 'SSR'
args.angRes = 5
args.angRes_in = args.angRes
args.angRes_out = args.angRes
args.angRes_in_for_test = args.angRes
args.angRes_out_for_test = args.angRes

args.patch_for_train = 32
args.patch_size_for_test = 32
args.stride_for_test = 16
args.minibatch_for_test = 1

# ---------- 可变倍率设置 ----------
args.model_name = 'EPIT_LIIF'
args.variable_scale = True          # 开启动态随机倍率训练
args.scale_min = 1.5
args.scale_max = 4.0
# 训练时 args.scale_factor 只决定：1）数据裁剪的最大 HR patch 大小；2）log/权重命名
# 因此设为 scale_max；测试时再改成目标倍率。
args.scale_factor = args.scale_max

args.start_epoch = 0
args.epoch = 80
args.batch_size = 4
args.lr = 2e-4

if __name__ == '__main__':
    args.device = 'cuda:0'

    args.data_list_for_train = ['EPFL', 'HCI_new', 'HCI_old', 'INRIA_Lytro', 'Stanford_Gantry']
    args.data_list_for_train_single = []   # 数据集加载器需要但未被使用
    args.data_list_for_test = ['EPFL', 'HCI_new', 'HCI_old', 'INRIA_Lytro', 'Stanford_Gantry']

    # EPIT_LIIF 目前还没有官方预训练权重，设置为 False 或给一个不存在路径都会自动从头训练
    args.use_pre_ckpt = True
    args.path_pre_pth = './pth/EPIT_LIIF_placeholder.pth'

    main(args)
