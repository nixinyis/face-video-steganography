import math
import torch
import torch.nn
import torch.optim
import torchvision
import numpy as np
from model import *
import config as c
import datasets
import modules.Unet_common as common
from torch.utils.data import DataLoader
from datasets import Hinet_Dataset, transform_val

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load(name, net, optim):
    """ 加载模型和优化器 """
    state_dicts = torch.load(name, map_location=device)
    network_state_dict = {k: v for k, v in state_dicts['net'].items() if 'tmp_var' not in k}
    net.load_state_dict(network_state_dict)
    try:
        optim.load_state_dict(state_dicts['opt'])
    except:
        print('Cannot load optimizer for some reason or other')


def gauss_noise(shape):
    """ 生成高斯噪声 """
    noise = torch.zeros(shape).to(device)
    for i in range(noise.shape[0]):
        noise[i] = torch.randn(noise[i].shape).to(device)
    return noise


def computePSNR(origin, pred):
    """ 计算 PSNR """
    origin = np.array(origin, dtype=np.float32)
    pred = np.array(pred, dtype=np.float32)
    mse = np.mean((origin / 1.0 - pred / 1.0) ** 2)
    if mse < 1.0e-10:
        return 100
    return 10 * math.log10(255.0**2 / mse)

def get_test_loader(video_name):
    test_dataset = Hinet_Dataset(video_name=video_name, transforms_=transform_val, mode="val")
    test_loader = DataLoader(
        test_dataset,
        batch_size=c.batchsize_val,
        shuffle=False,
        pin_memory=True,
        num_workers=0,
        drop_last=True
    )
    return test_loader

#if __name__ == '__main__': 
def Hinet_test(video_name):
    net = Model().to(device)
    init_model(net)
    net = torch.nn.DataParallel(net, device_ids=c.device_ids)
    params_trainable = [p for p in net.parameters() if p.requires_grad]
    
    optim = torch.optim.Adam(params_trainable, lr=c.lr, betas=c.betas, eps=1e-6, weight_decay=c.weight_decay)
    weight_scheduler = torch.optim.lr_scheduler.StepLR(optim, c.weight_step, gamma=c.gamma)

    load(c.MODEL_PATH + c.suffix, net, optim)  # 传递 net 和 optim

    print(f"Model loaded from {c.MODEL_PATH + c.suffix}")
    net.eval()

    dwt = common.DWT()
    iwt = common.IWT()

    '''
    # **修改点：确保 datasets.testloader 设置 num_workers=0**
    test_loader = datasets.testloader
    print(len(test_loader.dataset))  # 查看数据集大小

    if hasattr(test_loader, 'num_workers'):
        test_loader.num_workers = 0  # 禁用多线程数据加载
    '''
    test_loader = get_test_loader(video_name)
    print(len(test_loader.dataset))

    with torch.no_grad():
        for i, (data1, data2) in enumerate(test_loader):
            secret = data1.to(device)
            cover = data2.to(device)

            cover_input = dwt(cover)
            secret_input = dwt(secret)
            input_img = torch.cat((cover_input, secret_input), 1)

            #################
            #    forward:   #
            #################
            output = net(input_img)
            output_steg = output.narrow(1, 0, 4 * c.channels_in)
            output_z = output.narrow(1, 4 * c.channels_in, output.shape[1] - 4 * c.channels_in)
            steg_img = iwt(output_steg)
            backward_z = gauss_noise(output_z.shape)

            #################
            #   backward:   #
            #################
            output_rev = torch.cat((output_steg, backward_z), 1)
            bacward_img = net(output_rev, rev=True)
            secret_rev = bacward_img.narrow(1, 4 * c.channels_in, bacward_img.shape[1] - 4 * c.channels_in)
            secret_rev = iwt(secret_rev)
            cover_rev = bacward_img.narrow(1, 0, 4 * c.channels_in)
            cover_rev = iwt(cover_rev)
            resi_cover = (steg_img - cover) * 20
            resi_secret = (secret_rev - secret) * 20

            #torchvision.utils.save_image(cover, c.IMAGE_PATH_cover + '%.5d.png' % i)
            #torchvision.utils.save_image(secret, c.IMAGE_PATH_secret + '%.5d.png' % i)
            torchvision.utils.save_image(steg_img, c.IMAGE_PATH_steg + "/" + video_name + "/" + '%.4d.jpg' % i)
            torchvision.utils.save_image(secret_rev, c.IMAGE_PATH_secret_rev + "/" + video_name + "/" + '%.4d.jpg' % i)
