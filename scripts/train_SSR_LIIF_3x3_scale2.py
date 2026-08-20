from common import main
from option import args, apply_ssr_angular_resolution

args.task = 'SSR'
apply_ssr_angular_resolution(args)

args.patch_for_train = 32
args.patch_size_for_test = 32
args.stride_for_test = 16
args.minibatch_for_test = 1

args.model_name = 'EPIT_LIIF'
args.variable_scale = False

if __name__ == '__main__':
    args.device = 'cuda:0'
    args.scale_factor = float(args.scale_factor)

    args.data_list_for_train = ['EPFL', 'HCI_new', 'HCI_old', 'INRIA_Lytro', 'Stanford_Gantry']
    args.data_list_for_train_single = []
    args.data_list_for_test = ['EPFL', 'HCI_new', 'HCI_old', 'INRIA_Lytro', 'Stanford_Gantry']

    args.use_pre_ckpt = True
    args.path_pre_pth = './pth/EPIT_LIIF_placeholder.pth'

    main(args)
