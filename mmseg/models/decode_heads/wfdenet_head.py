# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from ..utils import resize
from .decode_head import BaseDecodeHead
from mmengine.model import BaseModule
from torch.cuda.amp import autocast
from torch import Tensor
from typing import List

@MODELS.register_module()
class WFDEHead(BaseDecodeHead): # Our method
    def __init__(self,
                    bias = True,
                 **kwargs):
        super().__init__(input_transform='multiple_select', **kwargs)
        self.bias = bias
        in_nums = len(self.in_channels)

        self.lateral_convs = nn.ModuleList()
        for i in range(in_nums):
            l_conv = []
            l_conv.append(
                ConvModule(
                    self.in_channels[i],
                    self.channels,
                    1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=None,
                    act_cfg=None,
                    inplace=False
                )
            )

            l_conv.append(
                ConvModule(
                    self.channels,
                    self.channels,
                    3,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                    bias=self.bias
                )
            )

            self.lateral_convs.append(nn.Sequential(*l_conv))

        self.dwt0 = DWT()
        self.dwt1 = DWT()
        self.dwt2 = DWT()
        self.dwt3 = DWT()
        self.dwt4 = DWT()

        self.idwt0 = IDWT()
        self.idwt1 = IDWT()
        self.idwt2 = IDWT()
        self.idwt3 = IDWT()
        self.idwt4 = IDWT()

        self.CCFAM0 = CCFAM(channels=self.channels * 3)
        self.CCFAM1 = CCFAM(channels=self.channels * 3)
        self.CCFAM2 = CCFAM(channels=self.channels * 3)
        self.CCFAM3 = CCFAM(channels=self.channels * 3)
        self.CCFAM4 = CCFAM(channels=self.channels * 3)

        self.nf0 = NeighborFuse(channels=self.channels,align_corners=self.align_corners,bias=self.bias,top=True,conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
        self.nf1 = NeighborFuse(channels=self.channels,align_corners=self.align_corners,bias=self.bias,conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
        self.nf2 = NeighborFuse(channels=self.channels,align_corners=self.align_corners,bias=self.bias,conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
        self.nf3 = NeighborFuse(channels=self.channels,align_corners=self.align_corners,bias=self.bias,conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
        self.nf4 = NeighborFuse(channels=self.channels,align_corners=self.align_corners,bias=self.bias,bottom=True,conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)

        self.fpn_h = FPNHead(channels=self.channels * 3, align_corners=self.align_corners, bias=self.bias, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
        self.fpn_l = FPNHead(channels=self.channels, align_corners=self.align_corners, bias=self.bias, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
        self.fpn_main = FPNHead(channels=self.channels, align_corners=self.align_corners, bias=self.bias, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)

        self.spv_l = nn.Conv2d(self.channels, self.out_channels, kernel_size=1) 
        self.spv_h = nn.Conv2d(self.channels * 3, self.out_channels, kernel_size=1) 
        self.conv_seg = nn.Conv2d(self.channels, self.out_channels, kernel_size=1) 
                    
    def forward(self, inputs):

        x = self._transform_inputs(inputs)

        # "laterals" are encoder features 
        laterals = [
            lateral_conv(x[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        laterals_f4_pad, pad_h, pad_w = pad_to_even(laterals[4])

        # Wavelet-Based High-Low Frequency Decomposition (WHLD)
        lf0, hf0 = self.dwt0(laterals[0])
        lf1, hf1 = self.dwt1(laterals[1])
        lf2, hf2 = self.dwt2(laterals[2])
        lf3, hf3 = self.dwt3(laterals[3])
        lf4, hf4 = self.dwt4(laterals_f4_pad)

        # Low-Frequency Booster (LFB)
        out_lfb = self.fpn_l(
            [lf0, lf1, lf2, lf3, lf4]
        )      

        # High-Frequency Booster (HFB)
        hf0 = self.CCFAM0(hf0)
        hf1 = self.CCFAM1(hf1)
        hf2 = self.CCFAM2(hf2)
        hf3 = self.CCFAM3(hf3)
        hf4 = self.CCFAM4(hf4)

        out_hfb = self.fpn_h(
            [hf0, hf1, hf2, hf3, hf4]
        )

        # Segmentation Decoder (SD)
        out_f0 = self.idwt0(torch.cat([out_lfb[0], out_hfb[0]], dim=1))
        out_f1 = self.idwt1(torch.cat([out_lfb[1], out_hfb[1]], dim=1))
        out_f2 = self.idwt2(torch.cat([out_lfb[2], out_hfb[2]], dim=1))
        out_f3 = self.idwt3(torch.cat([out_lfb[3], out_hfb[3]], dim=1))
        out_f4 = self.idwt4(torch.cat([out_lfb[4], out_hfb[4]], dim=1))

        out_f4 = unpad(out_f4, pad_h, pad_w) 

        out_sd = self.fpn_main(
            [
                self.nf0(laterals[0], None, laterals[1]) + out_f0,
                self.nf1(laterals[1], lf0, laterals[2]) + out_f1,
                self.nf2(laterals[2], lf1, laterals[3]) + out_f2,
                self.nf3(laterals[3], lf2, laterals[4]) + out_f3,
                self.nf4(laterals[4], lf3, None) + out_f4
            ]
        )

        lowest_out_sd = self.conv_seg(out_sd[0]) # lowest-level output of SD
        
        if lowest_out_sd.shape[0] == 1:
            return [lowest_out_sd]
            
        lowest_out_lfb = self.spv_l(out_lfb[0]) # lowest-level output of LFB
        lowest_out_hfb = self.spv_h(out_hfb[0]) # lowest-level output of HFB
        return [lowest_out_sd, lowest_out_hfb, lowest_out_lfb]

    def predict_by_feat(self, seg_logits: Tensor,
                        batch_img_metas: List[dict]) -> Tensor:
        return seg_logits[0]

# FPN-like structure (equation (2))
class FPNHead(BaseModule):
    def __init__(self, channels, align_corners, bias,
                    conv_cfg, 
                    norm_cfg, 
                    act_cfg
            ):
        super().__init__()
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.channels = channels
        self.in_nums = 5
        self.scale_heads = nn.ModuleList()
        self.align_corners=align_corners
        
        for i in range(self.in_nums):
            scale_head = []
            scale_head.append(
                ConvModule(
                    self.channels,
                    self.channels,
                    3,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                    bias=bias
                )
            )

            self.scale_heads.append(nn.Sequential(*scale_head))
                    
    def forward(self, laterals):
        output = []
        for i in range(self.in_nums - 1, 0, -1): 
            prev_shape = laterals[i - 1].shape[2:] 
            output_i = self.scale_heads[i](laterals[i])
            output.append(output_i)
            laterals[i - 1] = laterals[i - 1] + resize( 
                output_i,
                size= prev_shape,
                mode='bilinear',
                align_corners=self.align_corners)

        output.append(self.scale_heads[0](laterals[0]))
        return output[4], output[3], output[2], output[1], output[0]

# Discrete wavelet transform based on Haar wavelet
class DWT(nn.Module):
    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        ll = x1 + x2 + x3 + x4
        lh = -x1 + x2 - x3 + x4
        hl = -x1 - x2 + x3 + x4
        hh = x1 - x2 - x3 + x4
        return ll, torch.cat([lh, hl, hh], dim=1)

# Inverse discrete wavelet transform based on Haar wavelet
class IDWT(nn.Module):
    def __init__(self):
        super(IDWT, self).__init__()
        self.requires_grad = False

    def forward(self, inputx):
        ll, lh, hl, hh = torch.chunk(inputx, chunks=4, dim=1)
        x1 = (ll - lh - hl + hh) / 2
        x2 = (ll + lh - hl - hh) / 2
        x3 = (ll - lh + hl - hh) / 2
        x4 = (ll + lh + hl + hh) / 2

        x01 = torch.zeros((ll.shape[0], ll.shape[1], ll.shape[2] * 2, ll.shape[3] * 2)).to(ll.device)
        x02 = torch.zeros_like(x01)

        x01[:, :, 0::2, 0::2] = x1
        x01[:, :, 0::2, 1::2] = x3
        x02[:, :, 1::2, 0::2] = x2
        x02[:, :, 1::2, 1::2] = x4

        x = x01 + x02
        return x

def pad_to_even(x):
    _, _, h, w = x.size()
    pad_h = 1 if h % 2 != 0 else 0
    pad_w = 1 if w % 2 != 0 else 0
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
    return x, pad_h, pad_w

def unpad(x, pad_h, pad_w):
    if pad_h > 0:
        x = x[:, :, :-pad_h, :]
    if pad_w > 0:
        x = x[:, :, :, :-pad_w]
    return x

# Complex Convolutional Frequency Attention Module (CCFAM)
class CCFAM(BaseModule):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.cconv = ComplexConvLayer(channels=self.channels)
        self.ccam = ComplexCA()
        self.csam = ComplexSA(channels=self.channels)

    def forward(self, x):
        B, C, H, W = x.shape

        with autocast(False):
            x = x.to(torch.float32)
            x = torch.fft.rfft2(x, dim=(2, 3), norm='ortho') 
            x = self.cconv(torch.stack((x.real, x.imag), dim=-1))
            x = self.ccam(x)
            x = self.csam(x)
            x = torch.view_as_complex(x)
            x = torch.fft.irfft2(x, s=(H, W), dim=(2, 3), norm='ortho')

            return x

# Complex Convolutional Layer (CCL)
class ComplexConvLayer(BaseModule):
    def __init__(self, channels):
        super().__init__()
        self.ccl =  nn.Sequential(
                            ComplexConv2d(in_channels=channels,out_channels=channels,kernel_size=1,padding=0,stride=1),
                            ComplexBatchNorm(channels*2),
                            nn.ReLU(inplace=True)
                        )
        
    def forward(self, x):
        x = self.ccl(x)
        return x

# Complex Channel Attention Block (CCAB)
class ComplexCA(BaseModule):
    def __init__(self):
        super().__init__()
        self.avg_pool_real = nn.AdaptiveAvgPool2d(1)
        self.max_pool_real = nn.AdaptiveMaxPool2d(1)

        self.avg_pool_imag = nn.AdaptiveAvgPool2d(1)
        self.max_pool_imag = nn.AdaptiveMaxPool2d(1)

        self.conv = ComplexConv1d(1, 1, kernel_size=3, padding=(3 - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_real = x[..., 0]
        x_imag = x[..., 1]

        avg_real = self.avg_pool_real(x_real)
        avg_imag = self.avg_pool_imag(x_imag)

        max_real = self.max_pool_real(x_real)
        max_imag = self.max_pool_imag(x_imag) 
        real = avg_real + max_real
        imag = avg_imag + max_imag
        real, imag = self.conv(real.squeeze(-1).transpose(-1, -2), imag.squeeze(-1).transpose(-1, -2))
        real, imag = real.transpose(-1, -2).unsqueeze(-1), imag.transpose(-1, -2).unsqueeze(-1)
        y = torch.stack((real, imag), dim=-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)

# Complex Spatial Attention Block (CSAB)
class ComplexSA(BaseModule):
    def __init__(self, channels):
        super().__init__()
        self.sa = nn.Sequential(
            ComplexConv2d(in_channels=channels, out_channels = channels // 4, kernel_size=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            ComplexConv2d(in_channels=channels // 4, out_channels = 1, kernel_size=1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.sa(x)
        y = x * out
        return y

# 2D Complex Convolution
class ComplexConv2d(BaseModule):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__()
        self.real_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.imag_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)

    def forward(self, x):
        real = self.real_conv(x[..., 0]) - self.imag_conv(x[..., 1])
        imag = self.real_conv(x[..., 1]) + self.imag_conv(x[..., 0])
        return torch.stack((real, imag), dim=-1)
    
# 1D Complex Convolution
class ComplexConv1d(BaseModule):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__()
        self.real_conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.imag_conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)

    def forward(self, x_real, x_imag):
        real = self.real_conv(x_real) - self.imag_conv(x_imag)
        imag = self.real_conv(x_imag) + self.imag_conv(x_real)
        return real, imag

# Complex Batch Normalization
class ComplexBatchNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
            track_running_stats=True, complex_axis=1):
        super(ComplexBatchNorm, self).__init__()
        self.num_features        = num_features//2
        self.eps                 = eps
        self.momentum            = momentum
        self.affine              = affine
        self.track_running_stats = track_running_stats 
        
        self.complex_axis = complex_axis

        if self.affine:
            self.Wrr = torch.nn.Parameter(torch.Tensor(self.num_features))
            self.Wri = torch.nn.Parameter(torch.Tensor(self.num_features))
            self.Wii = torch.nn.Parameter(torch.Tensor(self.num_features))
            self.Br  = torch.nn.Parameter(torch.Tensor(self.num_features))
            self.Bi  = torch.nn.Parameter(torch.Tensor(self.num_features))
        else:
            self.register_parameter('Wrr', None)
            self.register_parameter('Wri', None)
            self.register_parameter('Wii', None)
            self.register_parameter('Br',  None)
            self.register_parameter('Bi',  None)
        
        if self.track_running_stats:
            self.register_buffer('RMr',  torch.zeros(self.num_features))
            self.register_buffer('RMi',  torch.zeros(self.num_features))
            self.register_buffer('RVrr', torch.ones (self.num_features))
            self.register_buffer('RVri', torch.zeros(self.num_features))
            self.register_buffer('RVii', torch.ones (self.num_features))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        else:
            self.register_parameter('RMr',                 None)
            self.register_parameter('RMi',                 None)
            self.register_parameter('RVrr',                None)
            self.register_parameter('RVri',                None)
            self.register_parameter('RVii',                None)
            self.register_parameter('num_batches_tracked', None)
        self.reset_parameters()
        
    def reset_running_stats(self):
        if self.track_running_stats:
            self.RMr.zero_()
            self.RMi.zero_()
            self.RVrr.fill_(1)
            self.RVri.zero_()
            self.RVii.fill_(1)
            self.num_batches_tracked.zero_()

    def reset_parameters(self):
        self.reset_running_stats()
        if self.affine:
            self.Br.data.zero_()
            self.Bi.data.zero_()
            self.Wrr.data.fill_(1)
            self.Wri.data.uniform_(-.9, +.9) 
            self.Wii.data.fill_(1)

    def _check_input_dim(self, xr, xi):
        assert(xr.shape == xi.shape)
        assert(xr.size(1) == self.num_features)

    def forward(self, inputs):
        xr, xi =  inputs[..., 0], inputs[..., 1]
        exponential_average_factor = 0.0

        if self.training and self.track_running_stats:
            self.num_batches_tracked += 1
            if self.momentum is None:  
                exponential_average_factor = 1.0 / self.num_batches_tracked.item()
            else:  
                exponential_average_factor = self.momentum
                
        training = self.training or not self.track_running_stats
        redux = [i for i in reversed(range(xr.dim())) if i!=1]
        vdim  = [1] * xr.dim()
        vdim[1] = xr.size(1)

        if training:
            Mr, Mi = xr, xi
            for d in redux:
                Mr = Mr.mean(d, keepdim=True)
                Mi = Mi.mean(d, keepdim=True)
            if self.track_running_stats:
                self.RMr.lerp_(Mr.squeeze().detach(), exponential_average_factor)
                self.RMi.lerp_(Mi.squeeze().detach(), exponential_average_factor)
        else:
            Mr = self.RMr.view(vdim)
            Mi = self.RMi.view(vdim)

        xr, xi = xr-Mr, xi-Mi

        if training:
            Vrr = xr * xr
            Vri = xr * xi
            Vii = xi * xi
            for d in redux:
                Vrr = Vrr.mean(d, keepdim=True)
                Vri = Vri.mean(d, keepdim=True)
                Vii = Vii.mean(d, keepdim=True)
            if self.track_running_stats:
                self.RVrr.lerp_(Vrr.squeeze().detach(), exponential_average_factor)
                self.RVri.lerp_(Vri.squeeze().detach(), exponential_average_factor)
                self.RVii.lerp_(Vii.squeeze().detach(), exponential_average_factor)
        else:
            Vrr = self.RVrr.view(vdim)
            Vri = self.RVri.view(vdim)
            Vii = self.RVii.view(vdim)

        Vrr   = Vrr + self.eps
        Vri   = Vri
        Vii   = Vii + self.eps
        tau   = Vrr + Vii
        delta = torch.addcmul(Vrr * Vii, Vri, Vri, value=-1)
        s     = delta.sqrt()
        t     = (tau + 2*s).sqrt()
        rst   = (s * t).reciprocal()
        Urr   = (s + Vii) * rst
        Uii   = (s + Vrr) * rst
        Uri   = (  - Vri) * rst

        if self.affine:
            Wrr, Wri, Wii = self.Wrr.view(vdim), self.Wri.view(vdim), self.Wii.view(vdim)
            Zrr = (Wrr * Urr) + (Wri * Uri)
            Zri = (Wrr * Uri) + (Wri * Uii)
            Zir = (Wri * Urr) + (Wii * Uri)
            Zii = (Wri * Uri) + (Wii * Uii)
        else:
            Zrr, Zri, Zir, Zii = Urr, Uri, Uri, Uii

        yr = (Zrr * xr) + (Zri * xi)
        yi = (Zir * xr) + (Zii * xi)

        if self.affine:
            yr = yr + self.Br.view(vdim)
            yi = yi + self.Bi.view(vdim)
        outputs = torch.stack((yr, yi), dim=-1)

        return outputs

    def extra_repr(self):
        return '{num_features}, eps={eps}, momentum={momentum}, affine={affine}, ' \
                'track_running_stats={track_running_stats}'.format(**self.__dict__) 

class NeighborFuse(BaseModule):
    def __init__(self, channels, 
                    align_corners,
                    bias,
                    conv_cfg, 
                    norm_cfg, 
                    act_cfg,
                    bottom=False, 
                    top=False
            ):

        super().__init__()
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.channels = channels
        self.align_corners = align_corners
        if not bottom:
            self.upconv = nn.Conv2d(self.channels, self.channels, kernel_size=1)
        if not top:
            self.downconv = nn.Conv2d(self.channels, self.channels, kernel_size=1)
        self.fuse = nn.Sequential(ConvModule(
                self.channels,
                self.channels,
                3,
                padding=1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg,
                bias=bias
                ))
    def forward(self, x, down_f, up_f):  
        if up_f is None:
            out = x + self.fuse(x+self.downconv(down_f))
        elif down_f is None:
            out = x + self.fuse(x+self.upconv(
                resize(
                    up_f,
                    size= x.shape[2:],
                    mode='bilinear',
                    align_corners=self.align_corners
                )
            ))
        else:
            out = x + self.fuse(x+self.downconv(down_f)+self.upconv(
                resize(
                    up_f,
                    size= x.shape[2:],
                    mode='bilinear',
                    align_corners=self.align_corners
                )
            ))
        return out
