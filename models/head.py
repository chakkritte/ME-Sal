import torch.nn as nn
import torch
import torch.nn.functional as F
import kornia
from models.readout import ReadOut, MemoryEfficientSwish

import pdb

def _make_output(input, output, act="ReLU", upsampling=True):
    linear_upsampling = nn.UpsamplingNearest2d(scale_factor=2)
    if upsampling:
        return nn.Sequential(
            nn.Conv2d(input, out_channels = output, kernel_size = 3, padding = 1, bias = False),
            #nn.BatchNorm2d(output),
            nn.ReLU(inplace=True) if act == "ReLU" else MemoryEfficientSwish(),
            linear_upsampling,
        )
    else:
        if act != 'Sigmoid':
            return nn.Sequential(
                nn.Conv2d(input, out_channels = output, kernel_size = 3, padding = 1, bias = False),
                #nn.BatchNorm2d(output),
                nn.ReLU(inplace=True) if act == "ReLU" else MemoryEfficientSwish(),
            )
        elif act == 'Sigmoid': 
            return nn.Sequential(
                nn.Conv2d(input, out_channels = output, kernel_size = 3, padding = 1, bias = False),
                #nn.BatchNorm2d(output),
                nn.Sigmoid(),
            )

def _make_output_sep(input, output, act="ReLU", upsampling=True):
    # _make_output with the dense 3x3 convolution replaced by a depthwise 3x3 + pointwise 1x1 convolution
    layers = [nn.Conv2d(input, input, kernel_size=3, padding=1, groups=input, bias=False),
              nn.Conv2d(input, output, kernel_size=1, bias=False),
              nn.ReLU(inplace=True) if act == "ReLU" else MemoryEfficientSwish()]
    if upsampling:
        layers.append(nn.UpsamplingNearest2d(scale_factor=2))
    return nn.Sequential(*layers)

#Attention PA+ARM with parellel arrangment, added and 1*1 conv
class AttentionRefinementModule(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.sigmoid = nn.Sigmoid()
        self.in_channels = in_channels
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

    def forward(self, input):
        
        y=self.conv(input)
        y=self.sigmoid(self.bn(y))
        y=torch.mul(y,input)
        # global average pooling
        x = self.avgpool(input)
        assert self.in_channels == x.size(1), 'in_channels and out_channels should all be {}'.format(x.size(1))
       
        x = self.conv(x)
        x = self.sigmoid(self.bn(x))
        x = torch.mul(x, input)
        
        z=x+y
        z=self.conv(z)
        
        return z

class Decoder_cnn(nn.Module):
    def __init__(self, channels=[960, 112, 40, 24, 16, 16], act="Swish", 
                output_size=(480,640), readout="simple", 
                upsampling=[True, True, True, True, True, True], n_scales=5, separable=False):
        super(Decoder_cnn, self).__init__()
        # separable=True: every hidden 3x3 convolution is depthwise 3x3 + pointwise 1x1 (the 1-channel Sigmoid
        # prediction layer is unchanged)
        _make_output_h = _make_output_sep if separable else _make_output
        # n_scales=3 uses only out3, out4, out5 (the scales of Decoder_mlp): layers 3 and 4 keep their depth and
        # upsampling but get no skip connection from out2 and out1
        assert n_scales in (3, 5)
        self.n_scales = n_scales
        skip = 1 if n_scales == 5 else 0
        self.output_size = output_size
        self.deconv_layer0 = _make_output_h(input=channels[0], output=channels[1], act=act, upsampling=upsampling[0])
        self.deconv_layer1 = _make_output_h(input=channels[1]+channels[1], output=channels[2], act=act, upsampling=upsampling[1])
        self.deconv_layer2 = _make_output_h(input=channels[2]+channels[2], output=channels[3], act=act, upsampling=upsampling[2])
        self.deconv_layer3 = _make_output_h(input=channels[3]+skip*channels[3], output=channels[4], act=act, upsampling=upsampling[3])
        self.deconv_layer4 = _make_output_h(input=channels[4]+skip*channels[4], output=channels[5], act=act, upsampling=upsampling[4])
        #self.att=AttentionRefinementModule(channels[5],channels[5])

        if readout == "simple":
            self.deconv_layer5 = _make_output_h(input=channels[5], output=channels[5], act=act, upsampling=upsampling[5])
            output_number = channels[5]
        else: 
            self.deconv_layer5 = ReadOut(input=channels[5], output=1, act=act)
            output_number = 5
        
        self.deconv_layer6 = _make_output(input=output_number, output=1, act="Sigmoid", upsampling=False)
        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
        

    def forward(self, out1, out2, out3, out4, out5):
        x0 = self.deconv_layer0(out5)
        
        x1 = torch.cat((x0,out4), 1)
        x1 = self.deconv_layer1(x1)

        x2 = torch.cat((x1, out3), 1)
        x2 = self.deconv_layer2(x2)

        x3 = torch.cat((x2, out2), 1) if self.n_scales == 5 else x2
        x3 = self.deconv_layer3(x3)

        x4 = torch.cat((x3, out1), 1) if self.n_scales == 5 else x3
        x4 = self.deconv_layer4(x4)

        #x=self.att(x4)

        x = self.deconv_layer5(x4)
        
        x = self.deconv_layer6(x)

        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)
        if not self.training:
            x = self.blur(x)
        x = x.squeeze(1)
        return x

####### Mlp decoder with no attention




class MLP(nn.Module):
    """
    Linear Embedding
    """
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)
        self.drop=nn.Dropout(p=0.10)
    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        x =self.drop(x)
        return x
    
class Decoder_mlp(nn.Module):
    def __init__(self, channels=[960, 112, 40, 24, 16, 16], act="Swish", 
                output_size=(480,640), readout="simple", 
                upsampling=[True, True, True, True, True, True], spatial_mix=False):
        super(Decoder_mlp, self).__init__()
        # spatial_mix=True: one learned depthwise 3x3 convolution (+ activation) after the 1x1 fusion, at 1/8 resolution
        self.spatial_mix = spatial_mix
        self.output_size = output_size
        # self.linear_c5 = MLP(input_dim=channels[0], embed_dim=channels[2]+channels[2]+channels[5])
        # self.linear_c4 = MLP(input_dim=channels[1], embed_dim=channels[2]+channels[2]+channels[5])
        # self.linear_c3 = MLP(input_dim=channels[2], embed_dim=channels[2]+channels[2]+channels[5])
        # self.linear_c2 = MLP(input_dim=channels[3], embed_dim=channels[2]+channels[2]+channels[5])
        # self.linear_c1 = MLP(input_dim=channels[4], embed_dim=channels[2]+channels[2]+channels[5])
        out_dim=128
        self.linear_c5 = MLP(input_dim=channels[0], embed_dim=out_dim)
        self.linear_c4 = MLP(input_dim=channels[1], embed_dim=out_dim)
        self.linear_c3 = MLP(input_dim=channels[2], embed_dim=out_dim)
        
        # self.linear_c2 = MLP(input_dim=channels[3], embed_dim=out_dim)
        # self.linear_c1 = MLP(input_dim=channels[4], embed_dim=out_dim)

        #self.att5=AttentionRefinementModule(out_dim,out_dim)
        #self.att5=eca_layer(out_dim,5)
        #self.att5=PixelAttention(out_dim,out_dim)
        #self.att5=SpatialAttention(out_dim)
        
        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
        self.linear_pred =nn.Sequential(
            nn.Conv2d(in_channels=out_dim, out_channels=1, kernel_size=1),
            nn.Sigmoid())
        
        self.linear_fuse=nn.Sequential(
            nn.Conv2d(in_channels=out_dim*3, out_channels=out_dim, kernel_size = 1, bias = False),
            nn.ReLU(inplace=True) if act == "ReLU" else MemoryEfficientSwish()
        )
        if spatial_mix:
            self.mix = nn.Sequential(
                nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=False),
                nn.ReLU(inplace=True) if act == "ReLU" else MemoryEfficientSwish())
        
    def forward(self, out1, out2, out3, out4, out5):
        
        b,_,h,w=out5.shape
        

        out5 = self.linear_c5(out5).permute(0,2,1).reshape(b, -1, out5.shape[2], out5.shape[3])
        #out5 = F.interpolate(out5, size=self.output_size,mode='bilinear',align_corners=False)
        out5 = F.interpolate(out5, size=out3.size()[2:],mode='bilinear',align_corners=False)
        
               
        out4 = self.linear_c4(out4).permute(0,2,1).reshape(b, -1, out4.shape[2], out4.shape[3])
        #out4 = F.interpolate(out4, size=self.output_size,mode='bilinear',align_corners=False)
        out4 = F.interpolate(out4, size=out3.size()[2:],mode='bilinear',align_corners=False)
        
        out3 = self.linear_c3(out3).permute(0,2,1).reshape(b, -1, out3.shape[2], out3.shape[3])
        #out3 = F.interpolate(out3, size=self.output_size,mode='bilinear',align_corners=False)
        out3 = F.interpolate(out3, size=out3.size()[2:],mode='bilinear',align_corners=False)
        
        # out2 = self.linear_c2(out2).permute(0,2,1).reshape(b, -1, out2.shape[2], out2.shape[3])
        # #out2 = F.interpolate(out2, size=self.output_size,mode='bilinear',align_corners=False)
        # out2 = F.interpolate(out2, size=out1.size()[2:],mode='bilinear',align_corners=False)

        # out1 = self.linear_c1(out1).permute(0,2,1).reshape(b, -1, out1.shape[2], out1.shape[3])
        # out1 = F.interpolate(out2, size=out1.size()[2:],mode='bilinear',align_corners=False)
        # out1 = F.interpolate(out1, size=self.output_size,mode='bilinear',align_corners=False)
        
        x=self.linear_fuse(torch.cat((out5,out4,out3),dim=1))
        if self.spatial_mix:
            x = self.mix(x)
       
        #x=self.att5(x)
        
        x = self.linear_pred(x)
        
        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)
       
        if not self.training:
            x = self.blur(x)
        x = x.squeeze(1)
        
        return x


from models.TransformerEncoder import Encoder


hidden_size_1 = 512
hidden_size_2 = 512
hidden_size_3 = 256

cfg1 = {
"hidden_size" : hidden_size_1,
"mlp_dim" : hidden_size_1*4,
"num_heads" : 8,
"num_layers" : 2,
"attention_dropout_rate" : 0,
"dropout_rate" : 0.0,
}

cfg2 = {
"hidden_size" : hidden_size_2,
"mlp_dim" : hidden_size_2*4,
"num_heads" : 8,
"num_layers" : 2,
"attention_dropout_rate" : 0,
"dropout_rate" : 0.0,
}

cfg3 = {
"hidden_size" : hidden_size_3,
"mlp_dim" : hidden_size_3*4,
"num_heads" : 4,
"num_layers" : 2,
"attention_dropout_rate" : 0,
"dropout_rate" : 0.0,
}

class TransEncoder(nn.Module):

    def __init__(self, in_channels, spatial_size, cfg):
        super(TransEncoder, self).__init__()

        self.patch_embeddings = nn.Conv2d(in_channels=in_channels,
                                          out_channels=cfg['hidden_size'],
                                          kernel_size=1,
                                          stride=1)
        self.position_embeddings = nn.Parameter(torch.zeros(1, spatial_size, cfg['hidden_size']))

        self.transformer_encoder = Encoder(cfg)

    def forward(self, x):
        a, b = x.shape[2], x.shape[3]
        x = self.patch_embeddings(x)
        x = x.flatten(2)
        x = x.transpose(-1, -2)

        embeddings = x + self.position_embeddings
        x = self.transformer_encoder(embeddings)
        B, n_patch, hidden = x.shape
        x = x.permute(0, 2, 1)
        x = x.contiguous().view(B, hidden, a, b)

        return x
    
class Decoder_tran(nn.Module):
    def __init__(self, channels=[960, 112, 40, 24, 16, 16], act="Swish", 
                output_size=(480,640), readout="simple", 
                upsampling=[True, True, True, True, True, True]):
        super(Decoder_tran, self).__init__()
        self.output_size = output_size
        self.deconv_layer0 = _make_output(input=hidden_size_1, output=channels[1], act=act, upsampling=upsampling[0])
        self.deconv_layer1 = _make_output(input=channels[1] + hidden_size_2, output=channels[2], act=act, upsampling=upsampling[1])
        self.deconv_layer2 = _make_output(input=channels[2] + hidden_size_3, output=channels[3], act=act, upsampling=upsampling[2])
        self.deconv_layer3 = _make_output(input=channels[3]+channels[3], output=channels[4], act=act, upsampling=upsampling[3])
        self.deconv_layer4 = _make_output(input=channels[4]+channels[4], output=channels[5], act=act, upsampling=upsampling[4])

        self.TransEncoder1 = TransEncoder(in_channels=channels[0], spatial_size=12*12, cfg=cfg1)
        self.TransEncoder2 = TransEncoder(in_channels=channels[1], spatial_size=24*24, cfg=cfg2)
        self.TransEncoder3 = TransEncoder(in_channels=channels[2], spatial_size=48*48, cfg=cfg3)

        if readout == "simple":
            self.deconv_layer5 = _make_output(input=channels[5], output=channels[5], act=act, upsampling=upsampling[5])
            output_number = channels[5]
        else: 
            self.deconv_layer5 = ReadOut(input=channels[5], output=1, act=act)
            output_number = 5
        
        self.deconv_layer6 = _make_output(input=output_number, output=1, act="Sigmoid", upsampling=False)
        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
        

    def forward(self, out1, out2, out3, out4, out5):

        out5 = self.TransEncoder1(out5)

        x0 = self.deconv_layer0(out5)
        
        out4 = self.TransEncoder2(out4)

        x1 = torch.cat((x0,out4), 1)
        x1 = self.deconv_layer1(x1)

        out3 = self.TransEncoder3(out3)

        x2 = torch.cat((x1, out3), 1)
        x2 = self.deconv_layer2(x2)

        x3 = torch.cat((x2, out2), 1)
        x3 = self.deconv_layer3(x3)

        x4 = torch.cat((x3, out1), 1)
        x4 = self.deconv_layer4(x4)

        x = self.deconv_layer5(x4)
        
        x = self.deconv_layer6(x)

        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)
        if not self.training:
            x = self.blur(x)
        x = x.squeeze(1)
        return x