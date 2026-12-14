import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from lpips import normalize_tensor
from lpips.lpips import LPIPS, spatial_average, upsample, ScalingLayer, NetLinLayer, pn

class DetachConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding)
        self.detach_weights = False

    def forward(self, x):
        if self.detach_weights:
            return F.conv2d(x, 
                            self.conv.weight.detach() if self.conv.weight is not None else None, 
                            self.conv.bias.detach() if self.conv.bias is not None else None, self.conv.stride, self.conv.padding)
        else:
            return F.conv2d(x, self.conv.weight, self.conv.bias, self.conv.stride, self.conv.padding)
        
class DetachGroupNorm(nn.Module):
    def __init__(self, num_groups, num_channels):
        super().__init__()
        self.groupnorm = nn.GroupNorm(num_groups, num_channels)
        self.detach_weights = False
    
    def forward(self, x):
        if self.detach_weights:
            return F.group_norm(x, self.groupnorm.num_groups, self.groupnorm.weight.detach() if self.groupnorm.weight is not None else None, self.groupnorm.bias.detach() if self.groupnorm.bias is not None else None)
        else:
            return F.group_norm(x, self.groupnorm.num_groups, self.groupnorm.weight, self.groupnorm.bias)
        
    
class ProjectBlock(nn.Module):
    def __init__(self, in_ch, out_ch, downsample=False):
        super().__init__()
        self.net = nn.Sequential(
                DetachConv2d(in_ch, out_ch, 3, 2 if downsample else 1, 1),
                DetachGroupNorm(8, out_ch),
                nn.GELU(approximate="tanh"),
                DetachConv2d(out_ch, out_ch, 3, 1, 1),
            )
        
        if downsample or out_ch != in_ch:
            self.res = DetachConv2d(in_ch, out_ch, 3, 2 if downsample else 1, 1)
        else:
            self.res = nn.Identity()
        
        # self.gate = nn.Parameter(torch.ones([]) * 0.01)
        
    def forward(self, x, skip=None):
        if skip is not None:
            x = (skip + self.res(x) + self.net(x)) / math.sqrt(3)
        else:
            x = (self.res(x) + self.net(x)) / math.sqrt(3)
        return x

class LPIPSDiscriminator(LPIPS):
    def __init__(self, pretrained=True, net='alex', version='0.1', lpips=True, spatial=False, 
        pnet_rand=False, pnet_tune=False, use_dropout=True, model_path=None, eval_mode=True, verbose=True):
        """ Initializes a perceptual loss torch.nn.Module

        Parameters (default listed first)
        ---------------------------------
        lpips : bool
            [True] use linear layers on top of base/trunk network
            [False] means no linear layers; each layer is averaged together
        pretrained : bool
            This flag controls the linear layers, which are only in effect when lpips=True above
            [True] means linear layers are calibrated with human perceptual judgments
            [False] means linear layers are randomly initialized
        pnet_rand : bool
            [False] means trunk loaded with ImageNet classification weights
            [True] means randomly initialized trunk
        net : str
            ['alex','vgg','squeeze'] are the base/trunk networks available
        version : str
            ['v0.1'] is the default and latest
            ['v0.0'] contained a normalization bug; corresponds to old arxiv v1 (https://arxiv.org/abs/1801.03924v1)
        model_path : 'str'
            [None] is default and loads the pretrained weights from paper https://arxiv.org/abs/1801.03924v1

        The following parameters should only be changed if training the network

        eval_mode : bool
            [True] is for test mode (default)
            [False] is for training mode
        pnet_tune
            [False] tune the base/trunk network
            [True] keep base/trunk frozen
        use_dropout : bool
            [True] to use dropout when training linear layers
            [False] for no dropout when training linear layers
        """

        super(LPIPS, self).__init__()
        if(verbose):
            print('Setting up [%s] perceptual loss: trunk [%s], v[%s], spatial [%s]'%
                ('LPIPS' if lpips else 'baseline', net, version, 'on' if spatial else 'off'))

        self.pnet_type = net
        self.pnet_tune = pnet_tune
        self.pnet_rand = pnet_rand
        self.spatial = spatial
        self.lpips = lpips # false means baseline of just averaging all layers
        self.version = version
        self.scaling_layer = ScalingLayer()

        if(self.pnet_type in ['vgg','vgg16']):
            net_type = pn.vgg16
            self.chns = [64,128,256,512,512]
        elif(self.pnet_type=='alex'):
            net_type = pn.alexnet
            self.chns = [64,192,384,256,256]
        elif(self.pnet_type=='squeeze'):
            net_type = pn.squeezenet
            self.chns = [64,128,256,384,384,512,512]
        self.L = len(self.chns)

        self.net = net_type(pretrained=not self.pnet_rand, requires_grad=self.pnet_tune)

        if(lpips):
            self.lin0 = NetLinLayer(self.chns[0], use_dropout=use_dropout)
            self.lin1 = NetLinLayer(self.chns[1], use_dropout=use_dropout)
            self.lin2 = NetLinLayer(self.chns[2], use_dropout=use_dropout)
            self.lin3 = NetLinLayer(self.chns[3], use_dropout=use_dropout)
            self.lin4 = NetLinLayer(self.chns[4], use_dropout=use_dropout)
            self.lins = [self.lin0,self.lin1,self.lin2,self.lin3,self.lin4]
            if(self.pnet_type=='squeeze'): # 7 layers for squeezenet
                self.lin5 = NetLinLayer(self.chns[5], use_dropout=use_dropout)
                self.lin6 = NetLinLayer(self.chns[6], use_dropout=use_dropout)
                self.lins+=[self.lin5,self.lin6]
            self.lins = nn.ModuleList(self.lins)

            if(pretrained):
                if(model_path is None):
                    import inspect
                    import os
                    model_path = os.path.abspath(os.path.join(inspect.getfile(LPIPS), '..', 'weights/v%s/%s.pth'%(version,net)))

                if(verbose):
                    print('Loading model from: %s'%model_path)
                self.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False)          

        if(eval_mode):
            self.eval()

        self.requires_grad_(False)

        # self.dis_blocks = nn.ModuleList()

        # # self.dis_blocks.append(DetachConv2d(self.chns[0] * 2, self.chns[0], 1, 1, 0))

        # for kk in range(self.L - 1):
        #     self.dis_blocks.append(ProjectBlock(self.chns[kk], self.chns[kk+1], downsample=True))
        #     # self.dis_blocks.append(DetachConv2d(self.chns[kk+1] * 2, self.chns[kk+1], 1, 1, 0))
        #     # self.dis_blocks.append(ProjectBlock(self.chns[kk+1], self.chns[kk+1]))

        # self.dis_blocks.append(nn.Sequential(
        #     nn.AdaptiveAvgPool2d(4),
        #     DetachConv2d(self.chns[-1], self.chns[-1], 4, 1, 0),
        #     DetachGroupNorm(8, self.chns[-1]),
        #     nn.GELU(approximate="tanh"),
        #     DetachConv2d(self.chns[-1], 1, 1, 1, 0),
        # ))

    def get_logits(self, feats, detach_weights=False):
        x = feats[0]
        # x = self.dis_blocks[0](feats[0])
        for module in self.dis_blocks.modules():
            if isinstance(module, (DetachConv2d, DetachGroupNorm)):
                module.detach_weights = detach_weights

        for kk in range(self.L - 1):
            x = self.dis_blocks[kk](x, skip=feats[kk+1])
            # x = self.dis_blocks[2 * kk + 1](x)

        logits = self.dis_blocks[-1](x).mean([1,2,3])                    
        return logits

    def forward(self, in0, in1, retPerLayer=False, normalize=False):
        assert not normalize and not retPerLayer

        self.net.eval()

        # v0.0 - original release had a bug, where input was not scaled
        in0_input, in1_input = (self.scaling_layer(in0), self.scaling_layer(in1)) if self.version=='0.1' else (in0, in1)
        outs0, outs1 = self.net.forward(in0_input), self.net.forward(in1_input)
        feats0, feats1, diffs = [], [], []

        for kk in range(self.L):
            feats0.append(normalize_tensor(outs0[kk]))
            feats1.append(normalize_tensor(outs1[kk]))
            diffs.append((feats0[kk]-feats1[kk])**2)

        if(self.lpips):
            if(self.spatial):
                res = [upsample(self.lins[kk](diffs[kk]), out_HW=in0.shape[2:]) for kk in range(self.L)]
            else:
                res = [spatial_average(self.lins[kk](diffs[kk]), keepdim=True) for kk in range(self.L)]
        else:
            if(self.spatial):
                res = [upsample(diffs[kk].sum(dim=1,keepdim=True), out_HW=in0.shape[2:]) for kk in range(self.L)]
            else:
                res = [spatial_average(diffs[kk].sum(dim=1,keepdim=True), keepdim=True) for kk in range(self.L)]

        val = 0
        for l in range(self.L):
            val += res[l]

        lpips_loss = val

        # gen_loss, dis_loss, r1_penalty = 0, 0, 0

        # # gen_forward
        # gen_logits = self.get_logits(feats0, detach_weights=True)
        # gen_loss = F.softplus(-gen_logits).mean(0)

        # # dis_forward
        # feats0 = [feat.detach() for feat in feats0]
        # feats1 = [feat.detach().requires_grad_(True) for feat in feats1]

        # dis_fake_logits = self.get_logits(feats0)
        # dis_real_logits = self.get_logits(feats1)

        # dis_loss = F.softplus(dis_fake_logits).mean(0) + F.softplus(-dis_real_logits).mean(0)

        # r1_grads = torch.autograd.grad(outputs=[dis_real_logits.sum()], inputs=feats1, create_graph=True, only_inputs=True)

        # r1_penalty = 0
        # for grad in r1_grads:
        #     r1_penalty += grad.square().mean([1,2,3]) / 2

        # r1_penalty = r1_penalty.mean(0)
        
        return lpips_loss # , gen_loss, dis_loss, r1_penalty