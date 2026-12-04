from collections import OrderedDict
import torchvision.models as models
import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia
import darmo
from models.readout import ReadOut
from models.head import Decoder_cnn, Decoder_mlp, Decoder_tran
import timm

def _remove_module(state_dict, index=9):
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[index:]
        new_state_dict[name] = v
    return new_state_dict

class PNASModel(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640)):
        super(PNASModel, self).__init__()

        self.output_size = output_size

        self.pnas = darmo.create_model("pnas5", pretrained=True)

        for param in self.pnas.parameters():
            param.requires_grad = train_enc

        self.padding = nn.ConstantPad2d((0,1,0,1),0)
        self.drop_path_prob = 0

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        
        self.deconv_layer0 = nn.Sequential(
            nn.Conv2d(in_channels = 4320, out_channels = 512, kernel_size=3, padding=1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )

        self.deconv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 512+2160, out_channels = 256, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 1080+256, out_channels = 270, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.Conv2d(in_channels = 540, out_channels = 96, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer4 = nn.Sequential(
            nn.Conv2d(in_channels = 192, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = 128, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )
        
        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    
    def forward(self, images):
        batch_size = images.size(0)

        s0 = self.pnas.conv0(images)
        s0 = self.pnas.conv0_bn(s0)
        out1 = self.padding(s0)

        s1 = self.pnas.stem1(s0, s0, self.drop_path_prob)
        out2 = s1
        s0, s1 = s1, self.pnas.stem2(s0, s1, 0)

        for i, cell in enumerate(self.pnas.cells):
            s0, s1 = s1, cell(s0, s1, 0)
            if i==3:
                out3 = s1
            if i==7:
                out4 = s1
            if i==11:
                out5 = s1
        
        out5 = self.deconv_layer0(out5)

        x = torch.cat((out5,out4), 1)
        x = self.deconv_layer1(x)
        
        x = torch.cat((x,out3), 1)
        x = self.deconv_layer2(x)

        x = torch.cat((x,out2), 1)
        x = self.deconv_layer3(x)
        
        x = torch.cat((x,out1), 1)
        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)

        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)

        if not self.training:
            x = self.blur(x)

        x = x.squeeze(1)
        return x


class PNASModel(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640)):
        super(PNASModel, self).__init__()

        self.output_size = output_size

        self.pnas = darmo.create_model("pnas5", pretrained=True)

        for param in self.pnas.parameters():
            param.requires_grad = train_enc

        self.padding = nn.ConstantPad2d((0,1,0,1),0)
        self.drop_path_prob = 0

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        
        self.deconv_layer0 = nn.Sequential(
            nn.Conv2d(in_channels = 4320, out_channels = 512, kernel_size=3, padding=1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )

        self.deconv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 512+2160, out_channels = 256, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 1080+256, out_channels = 270, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.Conv2d(in_channels = 540, out_channels = 96, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer4 = nn.Sequential(
            nn.Conv2d(in_channels = 192, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = 128, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )
        
        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    
    def forward(self, images):
        batch_size = images.size(0)

        s0 = self.pnas.conv0(images)
        s0 = self.pnas.conv0_bn(s0)
        out1 = self.padding(s0)

        s1 = self.pnas.stem1(s0, s0, self.drop_path_prob)
        out2 = s1
        s0, s1 = s1, self.pnas.stem2(s0, s1, 0)

        for i, cell in enumerate(self.pnas.cells):
            s0, s1 = s1, cell(s0, s1, 0)
            if i==3:
                out3 = s1
            if i==7:
                out4 = s1
            if i==11:
                out5 = s1
        
        out5 = self.deconv_layer0(out5)

        x = torch.cat((out5,out4), 1)
        x = self.deconv_layer1(x)
        
        x = torch.cat((x,out3), 1)
        x = self.deconv_layer2(x)

        x = torch.cat((x,out2), 1)
        x = self.deconv_layer3(x)
        
        x = torch.cat((x,out1), 1)
        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)

        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)

        if not self.training:
            x = self.blur(x)

        x = x.squeeze(1)
        return x





class DenseModel(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1):
        super(DenseModel, self).__init__()

        self.dense = models.densenet161(pretrained=bool(load_weight)).features

        for param in self.dense.parameters():
            param.requires_grad = train_enc

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv_layer0 = nn.Sequential(*list(self.dense)[:3])
        self.conv_layer1 = nn.Sequential(
        	self.dense.pool0,
        	self.dense.denseblock1,
        	*list(self.dense.transition1)[:3]
        )
        self.conv_layer2 = nn.Sequential(
        	self.dense.transition1[3],
        	self.dense.denseblock2,
        	*list(self.dense.transition2)[:3]
        )
        self.conv_layer3 = nn.Sequential(
        	self.dense.transition2[3],
        	self.dense.denseblock3,
        	*list(self.dense.transition3)[:3]
        )
        self.conv_layer4 = nn.Sequential(
        	self.dense.transition3[3],
        	self.dense.denseblock4
        )

        self.deconv_layer0 = nn.Sequential(
            nn.Conv2d(in_channels = 2208, out_channels = 512, kernel_size=3, padding=1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )

        self.deconv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 512+1056, out_channels = 256, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 384+256, out_channels = 192, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.Conv2d(in_channels = 192+192, out_channels = 96, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer4 = nn.Sequential(
            nn.Conv2d(in_channels = 96+96, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = 128, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )
        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))

    def forward(self, images):
        batch_size = images.size(0)

        out1 = self.conv_layer0(images)
        out2 = self.conv_layer1(out1)
        out3 = self.conv_layer2(out2)
        out4 = self.conv_layer3(out3)
        out5 = self.conv_layer4(out4)

        # assert out1.size() == (batch_size, 96, 128, 128)
        # assert out2.size() == (batch_size, 192, 64, 64)
        # assert out3.size() == (batch_size, 384, 32, 32)
        # assert out4.size() == (batch_size, 1056, 16, 16)
        # assert out5.size() == (batch_size, 2208, 8, 8)

        out5 = self.deconv_layer0(out5)

        x = torch.cat((out5,out4), 1)
        x = self.deconv_layer1(x)

        x = torch.cat((x,out3), 1)
        x = self.deconv_layer2(x)

        x = torch.cat((x,out2), 1)
        x = self.deconv_layer3(x)
        
        x = torch.cat((x,out1), 1)
        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)

        x = F.interpolate(x, size=(480,640), mode='bilinear', align_corners=False)

        if not self.training:
            x = self.blur(x)

        x = x.squeeze(1)
        return x

class ResNetModel(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, pretrained='deeplab_coco'):
        super(ResNetModel, self).__init__()

        self.num_channels = num_channels
        self.resnet = models.resnet50(pretrained=bool(load_weight))
        # delete fc layer from ResNet
        del self.resnet.fc.weight
        del self.resnet.fc.bias

        if pretrained == '21k':
            init = torch.load("resnet50_miil_21k.pth", map_location='cpu')['state_dict']
            del init['fc.weight']
            del init['fc.bias']
        elif pretrained == 'places365':
            init = torch.load("resnet50_places365.pth.tar", map_location='cpu')['state_dict']
            init = _remove_module(init, 7)
            del init['fc.weight']
            del init['fc.bias']
        elif pretrained == 'fcn_coco':
            init = torch.load("fcn_resnet50_coco-1167a1af.pth", map_location='cpu')
            remove = []
            for data in init.keys():
                if 'classifier.' in data:
                    remove.append(data)
            for key in remove:
                del init[key]
            init = _remove_module(init)
        elif pretrained == 'deeplab_coco': 
            init = torch.load("deeplabv3_resnet50_coco-cd0a2569.pth", map_location='cpu')
            remove = []
            for data in init.keys():
                if 'classifier.' in data:
                    remove.append(data)
            for key in remove:
                del init[key]
            init = _remove_module(init)
        # Load state dict to ResNet Model
        self.resnet.load_state_dict(init, strict=True)
        
        for param in self.resnet.parameters():
            param.requires_grad = train_enc
        
        self.conv_layer1 = nn.Sequential(
            self.resnet.conv1,
            self.resnet.bn1,
            self.resnet.relu
        )
        self.conv_layer2 = nn.Sequential(
            self.resnet.maxpool,
            self.resnet.layer1
        )
        self.conv_layer3 = self.resnet.layer2
        self.conv_layer4 = self.resnet.layer3
        self.conv_layer5 = self.resnet.layer4

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        self.deconv_layer0 = nn.Sequential(
            nn.Conv2d(in_channels=2048, out_channels=1024, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 2048, out_channels = 512, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 1024, out_channels = 256, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.Conv2d(in_channels = 512, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer4 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.Conv2d(in_channels = 64, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = 64, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )
        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    
    def forward(self, images):
        batch_size = images.size(0)

        out1 = self.conv_layer1(images)
        out2 = self.conv_layer2(out1)
        out3 = self.conv_layer3(out2)
        out4 = self.conv_layer4(out3)
        out5 = self.conv_layer5(out4)

        out5 = self.deconv_layer0(out5)
        assert out5.size() == (batch_size, 1024, 16, 16)

        x = torch.cat((out5,out4), 1)
        assert x.size() == (batch_size, 2048, 16, 16)
        x = self.deconv_layer1(x)
        assert x.size() == (batch_size, 512, 32, 32)
        
        x = torch.cat((x, out3), 1)
        assert x.size() == (batch_size, 1024, 32, 32)
        x = self.deconv_layer2(x)
        assert x.size() == (batch_size, 256, 64, 64)

        x = torch.cat((x, out2), 1)
        assert x.size() == (batch_size, 512, 64, 64)
        x = self.deconv_layer3(x)
        assert x.size() == (batch_size, 64, 128, 128)
        
        x = torch.cat((x, out1), 1)
        assert x.size() == (batch_size, 128, 128, 128)
        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)
        assert x.size() == (batch_size, 1, 256, 256)
        if not self.training:
            x = self.blur(x)
        x = x.squeeze(1)
        assert x.size() == (batch_size, 256, 256)
        return x

class VGGModel(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640)):
        super(VGGModel, self).__init__()

        self.output_size = output_size
        self.num_channels = num_channels
        self.vgg = models.vgg16(pretrained=bool(load_weight)).features
        
        for param in self.vgg.parameters():
            param.requires_grad = train_enc
        
        self.conv_layer1 = self.vgg[:7]
        self.conv_layer2 = self.vgg[7:12]
        self.conv_layer3 = self.vgg[12:19]
        self.conv_layer4 = self.vgg[19:24]
        self.conv_layer5 = self.vgg[24:]

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        
        self.deconv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 1024, out_channels = 512, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 1024, out_channels = 256, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.Conv2d(in_channels = 512, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer4 = nn.Sequential(
            nn.Conv2d(in_channels = 256, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = 128, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )
        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    
    def forward(self, images):
        batch_size = images.size(0)

        out1 = self.conv_layer1(images)
        out2 = self.conv_layer2(out1)
        out3 = self.conv_layer3(out2)
        out4 = self.conv_layer4(out3)
        out5 = self.conv_layer5(out4)

        out5 = self.linear_upsampling(out5)
        #assert out5.size() == (batch_size, 512, 16, 16)

        x = torch.cat((out5,out4), 1)
        #assert x.size() == (batch_size, 1024, 16, 16)
        x = self.deconv_layer1(x)
        #assert x.size() == (batch_size, 512, 32, 32)
        
        x = torch.cat((x, out3), 1)
        #assert x.size() == (batch_size, 1024, 32, 32)
        x = self.deconv_layer2(x)
        #assert x.size() == (batch_size, 256, 64, 64)

        x = torch.cat((x, out2), 1)
        #assert x.size() == (batch_size, 512, 64, 64)
        x = self.deconv_layer3(x)
        #assert x.size() == (batch_size, 128, 128, 128)
        
        x = torch.cat((x, out1), 1)
        #assert x.size() == (batch_size, 256, 128, 128)
        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)

        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)

        if not self.training:
            x = self.blur(x)

        x = x.squeeze(1)
        return x


class ResNestModel(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, model='resnest50', output_size=(480,640)):
        super(ResNestModel, self).__init__()
        self.output_size = output_size
        self.num_channels = num_channels
        torch.hub.list('zhanghang1989/ResNeSt', force_reload=False)
        self.resnet = torch.hub.load('zhanghang1989/ResNeSt', model, pretrained=True)
        
        for param in self.resnet.parameters():
            param.requires_grad = train_enc
        
        self.conv_layer1 = nn.Sequential(
            self.resnet.conv1,
            self.resnet.bn1,
            self.resnet.relu
        )
        self.conv_layer2 = nn.Sequential(
            self.resnet.maxpool,
            self.resnet.layer1
        )
        self.conv_layer3 = self.resnet.layer2
        self.conv_layer4 = self.resnet.layer3
        self.conv_layer5 = self.resnet.layer4

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        self.deconv_layer0 = nn.Sequential(
            nn.ConvTranspose2d(in_channels=2048, out_channels=1024, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels = 2048, out_channels = 512, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.ConvTranspose2d(in_channels = 1024, out_channels = 256, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.ConvTranspose2d(in_channels = 512, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer4 = nn.Sequential(
            nn.ConvTranspose2d(in_channels = 128, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.ConvTranspose2d(in_channels = 64, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            #Last2(64, 1),
            nn.Conv2d(in_channels = 64, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            #nn.Conv2d(in_channels = 1*5, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )

        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    
    def forward(self, images):
        batch_size = images.size(0)

        out1 = self.conv_layer1(images)
        out2 = self.conv_layer2(out1)
        out3 = self.conv_layer3(out2)
        out4 = self.conv_layer4(out3)
        out5 = self.conv_layer5(out4)

        out5 = self.deconv_layer0(out5)
        #assert out5.size() == (batch_size, 1024, 16, 16)

        x = torch.cat((out5,out4), 1)
        #assert x.size() == (batch_size, 2048, 16, 16)
        x = self.deconv_layer1(x)
        #assert x.size() == (batch_size, 512, 32, 32)
        
        x = torch.cat((x, out3), 1)
        #assert x.size() == (batch_size, 1024, 32, 32)
        x = self.deconv_layer2(x)
        #assert x.size() == (batch_size, 256, 64, 64)

        x = torch.cat((x, out2), 1)
        #assert x.size() == (batch_size, 512, 64, 64)
        x = self.deconv_layer3(x)
        #assert x.size() == (batch_size, 64, 128, 128)
        
        x = torch.cat((x, out1), 1)
        #assert x.size() == (batch_size, 128, 128, 128)
        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)
        #assert x.size() == (batch_size, 1, 256, 256)

        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)
        
        if not self.training:
            x = self.blur(x)

        x = x.squeeze(1)
        #assert x.size() == (batch_size, 256, 256)
        return x


class ResNetModelCustom(nn.Module):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, pretrained='21k'):
        super(ResNetModelCustom, self).__init__()

        self.num_channels = num_channels
        #self.resnet = models.resnet50(pretrained=bool(load_weight))
        self.model = darmo.create_model("resnet50_21k", num_classes=1000, pretrained=True)

        # if pretrained == '21k':
        #     init = torch.load("resnet50_miil_21k.pth", map_location='cpu')['state_dict']
        #     del init['fc.weight']
        #     del init['fc.bias']
        #     # Load state dict to ResNet Model
        #     self.resnet.load_state_dict(init, strict=True)
        # elif pretrained == 'places365':
        #     init = torch.load("resnet50_places365.pth.tar", map_location='cpu')['state_dict']
        #     init = _remove_module(init, 7)
        #     del init['fc.weight']
        #     del init['fc.bias']
        #     # Load state dict to ResNet Model
        #     self.resnet.load_state_dict(init, strict=True)
        # elif pretrained == 'fcn_coco':
        #     init = torch.load("fcn_resnet50_coco-1167a1af.pth", map_location='cpu')
        #     remove = []
        #     for data in init.keys():
        #         if 'classifier.' in data:
        #             remove.append(data)
        #     for key in remove:
        #         del init[key]
        #     init = _remove_module(init)
        #     # Load state dict to ResNet Model
        #     self.resnet.load_state_dict(init, strict=True)
        # elif pretrained == 'deeplab_coco': 
        #     init = torch.load("deeplabv3_resnet50_coco-cd0a2569.pth", map_location='cpu')
        #     remove = []
        #     for data in init.keys():
        #         if 'classifier.' in data:
        #             remove.append(data)
        #     for key in remove:
        #         del init[key]
        #     init = _remove_module(init)
        #     # Load state dict to ResNet Model
        #     self.resnet.load_state_dict(init, strict=True)

        print("Loaded pre-trained: ", pretrained)
        
        for param in self.model.resnet.parameters():
            param.requires_grad = train_enc
        
        self.conv_layer1 = nn.Sequential(
            self.model.resnet.conv1,
            self.model.resnet.bn1,
            self.model.resnet.relu
        )
        self.conv_layer2 = nn.Sequential(
            self.model.resnet.maxpool,
            self.model.resnet.layer1
        )
        self.conv_layer3 = self.model.resnet.layer2
        self.conv_layer4 = self.model.resnet.layer3
        self.conv_layer5 = self.model.resnet.layer4

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        self.deconv_layer0 = nn.Sequential(
            nn.Conv2d(in_channels=2048, out_channels=1024, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 2048, out_channels = 512, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 1024, out_channels = 256, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.Conv2d(in_channels = 512, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer4 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.Conv2d(in_channels = 64, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = 64, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )

        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    
    def forward(self, images):
        batch_size = images.size(0)

        out1 = self.conv_layer1(images)
        out2 = self.conv_layer2(out1)
        out3 = self.conv_layer3(out2)
        out4 = self.conv_layer4(out3)
        out5 = self.conv_layer5(out4)

        out5 = self.deconv_layer0(out5)
        #assert out5.size() == (batch_size, 1024, 16, 16)

        x = torch.cat((out5,out4), 1)
        #assert x.size() == (batch_size, 2048, 16, 16)
        x = self.deconv_layer1(x)
        #assert x.size() == (batch_size, 512, 32, 32)
        
        x = torch.cat((x, out3), 1)
        #assert x.size() == (batch_size, 1024, 32, 32)
        x = self.deconv_layer2(x)
        #assert x.size() == (batch_size, 256, 64, 64)

        x = torch.cat((x, out2), 1)
        #assert x.size() == (batch_size, 512, 64, 64)
        x = self.deconv_layer3(x)
        #assert x.size() == (batch_size, 64, 128, 128)
        
        x = torch.cat((x, out1), 1)
        #assert x.size() == (batch_size, 128, 128, 128)
        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)
        #assert x.size() == (batch_size, 1, 256, 256)

        x = F.interpolate(x, size=(480,640), mode='bilinear', align_corners=False)

        if not self.training:
            x = self.blur(x)
            
        x = x.squeeze(1)
        return x

class MobileNetV2(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV2, self).__init__()

        self.mobilenet = torch.hub.load('pytorch/vision:v0.4.0', 'mobilenet_v2', pretrained=True).features

        # for param in self.mobilenet.parameters():
        #     param.requires_grad = train_enc

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv_layer1 = self.mobilenet[:2]
        self.conv_layer2 = self.mobilenet[2:4]
        self.conv_layer3 = self.mobilenet[4:7]
        self.conv_layer4 = self.mobilenet[7:14]
        self.conv_layer5 = self.mobilenet[14:]

        self.head = Decoder(channels=[1280, 96, 32, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, images):
        batch_size = images.size(0)
        out1 = self.conv_layer1(images)
        out2 = self.conv_layer2(out1)
        out3 = self.conv_layer3(out2)
        out4 = self.conv_layer4(out3)
        out5 = self.conv_layer5(out4)

        x = self.head(out1, out2, out3, out4, out5)
        return x

class EEEAC2_CNN(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EEEAC2_CNN, self).__init__()

        self.num_channels = num_channels
        self.eeeac2 =  darmo.create_model("eeea_c2", num_classes=1000, pretrained=True, auxiliary=True)

        for param in self.eeeac2.parameters():
            param.requires_grad = train_enc

        del self.eeeac2.feature_mix_layer 
        del self.eeeac2.classifier 

        self.head = Decoder_cnn(channels=[960, 112, 40, 24, 16, 16], act="Swish", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.eeeac2.first_conv(x)
        out1 = x
        for i in range(len(self.eeeac2.blocks)):
            x = self.eeeac2.blocks[i](x)
            if i == 3:
                out2 = x
            elif i == 6:
                out3 = x
            elif i == 14:
                out4 = x

        x = self.eeeac2.final_expand_layer(x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class EEEAC2_CNN3(EEEAC2_CNN):
    # CNN decoder fed with the same three encoder scales as the MLP decoder (out3, out4, out5)

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EEEAC2_CNN3, self).__init__(num_channels, train_enc, load_weight, output_size, readout)
        self.head = Decoder_cnn(channels=[960, 112, 40, 24, 16, 16], act="Swish", output_size=output_size, readout=readout, n_scales=3)

class EEEAC2_CNN3DW(EEEAC2_CNN):
    # EEEAC2_CNN3 with depthwise-separable 3x3 convolutions in the decoder (lightweight CNN decoder control)

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EEEAC2_CNN3DW, self).__init__(num_channels, train_enc, load_weight, output_size, readout)
        self.head = Decoder_cnn(channels=[960, 112, 40, 24, 16, 16], act="Swish", output_size=output_size, readout=readout, n_scales=3, separable=True)

class EEEAC2_CNN3LR(EEEAC2_CNN):
    # EEEAC2_CNN3 with upsampling only in the first two layers: every later layer works at 1/8 (48 x 48 for a 384 input),
    # then one bilinear resize to the output size, as in the MLP decoder (resolution-matched CNN decoder control)

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EEEAC2_CNN3LR, self).__init__(num_channels, train_enc, load_weight, output_size, readout)
        self.head = Decoder_cnn(channels=[960, 112, 40, 24, 16, 16], act="Swish", output_size=output_size, readout=readout, n_scales=3,
                                upsampling=[True, True, False, False, False, False])

class EEEAC2_MLP(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EEEAC2_MLP, self).__init__()

        self.num_channels = num_channels
        self.eeeac2 =  darmo.create_model("eeea_c2", num_classes=1000, pretrained=True, auxiliary=True)

        for param in self.eeeac2.parameters():
            param.requires_grad = train_enc

        del self.eeeac2.feature_mix_layer 
        del self.eeeac2.classifier 

        self.head = Decoder_mlp(channels=[960, 112, 40, 24, 16, 16], act="Swish", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.eeeac2.first_conv(x)
        out1 = x
        for i in range(len(self.eeeac2.blocks)):
            x = self.eeeac2.blocks[i](x)
            if i == 3:
                out2 = x
            elif i == 6:
                out3 = x
            elif i == 14:
                out4 = x

        x = self.eeeac2.final_expand_layer(x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x


class EEEAC2_MLPDW(EEEAC2_MLP):
    # EEEAC2_MLP with one depthwise 3x3 convolution after the 1x1 fusion at 1/8 (minimal learned spatial mixing control)

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EEEAC2_MLPDW, self).__init__(num_channels, train_enc, load_weight, output_size, readout)
        self.head = Decoder_mlp(channels=[960, 112, 40, 24, 16, 16], act="Swish", output_size=output_size, readout=readout, spatial_mix=True)

class EEEAC2_Tran(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EEEAC2_Tran, self).__init__()

        self.num_channels = num_channels
        self.eeeac2 =  darmo.create_model("eeea_c2", num_classes=1000, pretrained=True, auxiliary=True)

        for param in self.eeeac2.parameters():
            param.requires_grad = train_enc

        del self.eeeac2.feature_mix_layer 
        del self.eeeac2.classifier 

        self.head = Decoder_tran(channels=[960, 112, 40, 24, 16, 16], act="Swish", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.eeeac2.first_conv(x)
        out1 = x
        for i in range(len(self.eeeac2.blocks)):
            x = self.eeeac2.blocks[i](x)
            if i == 3:
                out2 = x
            elif i == 6:
                out3 = x
            elif i == 14:
                out4 = x

        x = self.eeeac2.final_expand_layer(x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x




class EEEAC1(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EEEAC1, self).__init__()

        self.num_channels = num_channels
        self.model =  darmo.create_model("eeea_c1", num_classes=1000, pretrained=True, auxiliary=True)

        # for param in self.model.parameters():
        #     param.requires_grad = train_enc

        del self.model.feature_mix_layer 
        del self.model.classifier  

        self.head = Decoder(channels=[960, 112, 40, 24, 16, 16], act="Swish", output_size=output_size, readout=readout)

    def forward(self, x):
        x = self.model.first_conv(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)
            if i == 2:
                out2 = x
            elif i == 4:
                out3 = x
            elif i == 8:
                out4 = x
        x = self.model.final_expand_layer(x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class GhostNet_CNN(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(GhostNet_CNN, self).__init__()

        self.model = torch.hub.load('huawei-noah/ghostnet', 'ghostnet_1x', pretrained=True)
        
        del self.model.global_pool
        del self.model.conv_head
        del self.model.act2
        del self.model.classifier
        
        self.head = Decoder_cnn(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)
        x = self.model.bn1(x)
        x = self.model.act1(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)
            if i == 2:
                out2 = x
            elif i == 4:
                out3 = x
            elif i == 6:
                out4 = x
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class GhostNet_MLP(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(GhostNet_MLP, self).__init__()

        self.model = torch.hub.load('huawei-noah/ghostnet', 'ghostnet_1x', pretrained=True)
        
        del self.model.global_pool
        del self.model.conv_head
        del self.model.act2
        del self.model.classifier
        
        self.head = Decoder_mlp(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)
        x = self.model.bn1(x)
        x = self.model.act1(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)
            if i == 2:
                out2 = x
            elif i == 4:
                out3 = x
            elif i == 6:
                out4 = x
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class GhostNet_Tran(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(GhostNet_Tran, self).__init__()

        self.model = torch.hub.load('huawei-noah/ghostnet', 'ghostnet_1x', pretrained=True)
        
        del self.model.global_pool
        del self.model.conv_head
        del self.model.act2
        del self.model.classifier
        
        self.head = Decoder_tran(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)
        x = self.model.bn1(x)
        x = self.model.act1(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)
            if i == 2:
                out2 = x
            elif i == 4:
                out3 = x
            elif i == 6:
                out4 = x
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class MobileNetV3_Tran(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV3_Tran, self).__init__()

        self.model = models.mobilenet_v3_large(pretrained=True).features

        self.head = Decoder_tran(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        for i in range(len(self.model)):
            x = self.model[i](x)      
            if i == 0:
                out1 = x
            elif i == 3:
                out2 = x
            elif i == 6:
                out3 = x
            elif i == 12:
                out4 = x
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class MobileNetV3_MLP(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV3_MLP, self).__init__()

        self.model = models.mobilenet_v3_large(pretrained=True).features

        self.head = Decoder_mlp(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        for i in range(len(self.model)):
            x = self.model[i](x)      
            if i == 0:
                out1 = x
            elif i == 3:
                out2 = x
            elif i == 6:
                out3 = x
            elif i == 12:
                out4 = x
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class MobileNetV3_CNN(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV3_CNN, self).__init__()

        self.model = models.mobilenet_v3_large(pretrained=True).features

        self.head = Decoder_cnn(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        for i in range(len(self.model)):
            x = self.model[i](x)      
            if i == 0:
                out1 = x
            elif i == 3:
                out2 = x
            elif i == 6:
                out3 = x
            elif i == 12:
                out4 = x
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class EfficientNet_cnn(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EfficientNet_cnn, self).__init__()

        #self.model = timm.create_model('tf_efficientnet_b0', pretrained=True) 
        self.model = timm.create_model('tf_efficientnet_b0.aa_in1k', pretrained=True)

        del self.model.global_pool
        del self.model.classifier

        self.head = Decoder_cnn(channels=[1280, 112, 40, 24, 32, 32], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)  
        x = self.model.bn1(x)  
        #x = self.model.act1(x)  
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)            
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
        x = self.model.conv_head(x)  
        x = self.model.bn2(x)  
        #x = self.model.act2(x)  
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x


class EfficientNet_mlp(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EfficientNet_mlp, self).__init__()

        #self.model = timm.create_model('tf_efficientnet_b0', pretrained=True) 
        self.model = timm.create_model('tf_efficientnet_b0.aa_in1k', pretrained=True) 

        del self.model.global_pool
        del self.model.classifier

        self.head = Decoder_mlp(channels=[1280, 112, 40, 24, 32, 32], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)  
        x = self.model.bn1(x)  
        #x = self.model.act1(x)  
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)            
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
        x = self.model.conv_head(x)  
        x = self.model.bn2(x)  
        #x = self.model.act2(x)  
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x


class EfficientNetB4_cnn(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple", weights='tf_efficientnet_b4.aa_in1k'):
        super(EfficientNetB4_cnn, self).__init__()

        #self.model = timm.create_model('tf_efficientnet_b4', pretrained=True)
        self.model = timm.create_model(weights, pretrained=True)


        del self.model.global_pool
        del self.model.classifier

        self.head = Decoder_cnn(channels=[1792, 160, 56, 32, 48, 48], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)  
        x = self.model.bn1(x)  
        #x = self.model.act1(x)  
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)            
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
        x = self.model.conv_head(x)  
        x = self.model.bn2(x)  
        #x = self.model.act2(x)  
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class EfficientNetB4_mlp(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple", weights='tf_efficientnet_b4.aa_in1k'):
        super(EfficientNetB4_mlp, self).__init__()

        #self.model = timm.create_model('tf_efficientnet_b4', pretrained=True)
        self.model = timm.create_model(weights, pretrained=True) 

        del self.model.global_pool
        del self.model.classifier

        self.head = Decoder_mlp(channels=[1792, 160, 56, 32, 48, 48], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)  
        x = self.model.bn1(x)  
        #x = self.model.act1(x)  
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)            
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
        x = self.model.conv_head(x)  
        x = self.model.bn2(x)  
        #x = self.model.act2(x)  
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x        


class EfficientNetB4_Tran(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EfficientNetB4_Tran, self).__init__()

        #self.model = timm.create_model('tf_efficientnet_b4', pretrained=True)
        self.model = timm.create_model('tf_efficientnet_b4.aa_in1k', pretrained=True) 

        del self.model.global_pool
        del self.model.classifier

        self.head = Decoder_tran(channels=[1792, 160, 56, 32, 48, 48], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)  
        x = self.model.bn1(x)  
        #x = self.model.act1(x)  
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)            
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
        x = self.model.conv_head(x)  
        x = self.model.bn2(x)  
        #x = self.model.act2(x)  
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x      

class EfficientNetB7(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EfficientNetB7, self).__init__()

        self.model = timm.create_model('tf_efficientnet_b7', pretrained=True) 

        del self.model.global_pool
        del self.model.classifier

        self.head = Decoder_cnn(channels=[2560, 224, 80, 48, 64, 64], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.conv_stem(x)  
        x = self.model.bn1(x)  
        #x = self.model.act1(x)  
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)            
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
        x = self.model.conv_head(x)  
        x = self.model.bn2(x)  
        #x = self.model.act2(x)  
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class tresnet(nn.Module):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, pretrained='21k', output_size=(480,640)):
        super(tresnet, self).__init__()
        self.output_size = output_size
        self.num_channels = num_channels
        if pretrained == '21k':
            self.resnet = timm.create_model('tresnet_m_miil_in21k', pretrained=True) 
        else: 
            self.resnet = timm.create_model('tresnet_m', pretrained=True) 
        print("Loaded pre-trained: ", pretrained)
        
        for param in self.resnet.parameters():
            param.requires_grad = train_enc
        
        self.conv_layer1 = nn.Sequential(
            self.resnet.body.SpaceToDepth,
            self.resnet.body.conv1,
        )

        self.conv_layer2 = self.resnet.body.layer1
        
        self.conv_layer3 = self.resnet.body.layer2
        self.conv_layer4 = self.resnet.body.layer3
        self.conv_layer5 = self.resnet.body.layer4

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        self.deconv_layer0 = nn.Sequential(
            nn.Conv2d(in_channels=2048, out_channels=1024, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 2048, out_channels = 128, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 256, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.UpsamplingBilinear2d(scale_factor=1)
        )
        self.deconv_layer4 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.Conv2d(in_channels = 64, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = 64, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )

        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    
    def forward(self, images):
        batch_size = images.size(0)

        out1 = self.conv_layer1(images)
        #print(out1.size())
        out2 = self.conv_layer2(out1)
        #print(out2.size())
        out3 = self.conv_layer3(out2)
        #print(out3.size())
        out4 = self.conv_layer4(out3)
        #print(out4.size())
        out5 = self.conv_layer5(out4)
        #print(out5.size())

        out5 = self.deconv_layer0(out5)
        #assert out5.size() == (batch_size, 1024, 16, 16)

        x = torch.cat((out5,out4), 1)
        #assert x.size() == (batch_size, 2048, 16, 16)
        x = self.deconv_layer1(x)
        #assert x.size() == (batch_size, 512, 32, 32)
        
        x = torch.cat((x, out3), 1)
        #assert x.size() == (batch_size, 1024, 32, 32)
        x = self.deconv_layer2(x)
        #assert x.size() == (batch_size, 256, 64, 64)

        x = torch.cat((x, out2), 1)
        #assert x.size() == (batch_size, 512, 64, 64)
        x = self.deconv_layer3(x)
        #assert x.size() == (batch_size, 64, 128, 128)
        x = torch.cat((x, out1), 1)
        #assert x.size() == (batch_size, 128, 128, 128)
        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)
        #assert x.size() == (batch_size, 1, 256, 256)

        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)

        if not self.training:
            x = self.blur(x)
            
        x = x.squeeze(1)
        return x

class MobileNetV3_21k(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV3_21k, self).__init__()

        self.model = timm.create_model('mobilenetv3_large_100_miil_in21k', pretrained=True)

        del self.model.global_pool
        del self.model.conv_head
        del self.model.act2
        del self.model.flatten
        del self.model.classifier

        self.stem = nn.Sequential(
            self.model.conv_stem,
            self.model.bn1,
            self.model.act1,
        )

        self.head = Decoder(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.stem(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x) 
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
            elif i == 6:
                out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class MobileNetV3_1k_CNN(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV3_1k_CNN, self).__init__()

        self.model = timm.create_model('mobilenetv3_large_100_miil', pretrained=True)

        del self.model.global_pool
        del self.model.conv_head
        del self.model.act2
        del self.model.flatten
        del self.model.classifier

        self.stem = nn.Sequential(
            self.model.conv_stem,
            self.model.bn1,
            #self.model.act1,
        )

        self.head = Decoder_cnn(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.stem(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x) 
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
            elif i == 6:
                out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x


class MobileNetV3_1k_MLP(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV3_1k_MLP, self).__init__()

        self.model = timm.create_model('mobilenetv3_large_100_miil', pretrained=True)

        del self.model.global_pool
        del self.model.conv_head
        del self.model.act2
        del self.model.flatten
        del self.model.classifier

        self.stem = nn.Sequential(
            self.model.conv_stem,
            self.model.bn1,
            #self.model.act1,
        )

        self.head = Decoder_mlp(channels=[960, 112, 40, 24, 16, 16], act="ReLU", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.stem(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x) 
            if i == 1:
                out2 = x
            elif i == 2:
                out3 = x
            elif i == 4:
                out4 = x
            elif i == 6:
                out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x


class OFA595_CNN(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(OFA595_CNN, self).__init__()

        self.num_channels = num_channels
        self.model =  darmo.create_model("ofa595_1k", num_classes=1000, pretrained=True, auxiliary=True)

        for param in self.model.parameters():
            param.requires_grad = train_enc

        del self.model.feature_mix_layer 
        del self.model.classifier 

        self.head = Decoder_cnn(channels=[1152, 136, 48, 32, 24, 24], act="Swish", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.first_conv(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)
            if i == 3:
                out2 = x
            elif i == 7:
                out3 = x
            elif i == 15:
                out4 = x

        x = self.model.final_expand_layer(x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x

class OFA595_MLP(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(OFA595_MLP, self).__init__()

        self.num_channels = num_channels
        self.model =  darmo.create_model("ofa595_1k", num_classes=1000, pretrained=True, auxiliary=True)

        for param in self.model.parameters():
            param.requires_grad = train_enc

        del self.model.feature_mix_layer 
        del self.model.classifier 

        self.head = Decoder_mlp(channels=[1152, 136, 48, 32, 24, 24], act="Swish", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.first_conv(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)
            if i == 3:
                out2 = x
            elif i == 7:
                out3 = x
            elif i == 15:
                out4 = x

        x = self.model.final_expand_layer(x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x
    
class OFA595_Tran(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(OFA595_Tran, self).__init__()

        self.num_channels = num_channels
        self.model =  darmo.create_model("ofa595_1k", num_classes=1000, pretrained=True, auxiliary=True)

        for param in self.model.parameters():
            param.requires_grad = train_enc

        del self.model.feature_mix_layer 
        del self.model.classifier 

        self.head = Decoder_tran(channels=[1152, 136, 48, 32, 24, 24], act="Swish", output_size=output_size, readout=readout) 

    def forward(self, x):
        x = self.model.first_conv(x)
        out1 = x
        for i in range(len(self.model.blocks)):
            x = self.model.blocks[i](x)
            if i == 3:
                out2 = x
            elif i == 7:
                out3 = x
            elif i == 15:
                out4 = x

        x = self.model.final_expand_layer(x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x



class ResNetModel1k(nn.Module):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, pretrained='1k', output_size=(480,640)):
        super(ResNetModel1k, self).__init__()
        self.output_size = output_size
        self.num_channels = num_channels
        self.model = models.resnet50(pretrained=bool(load_weight))

        print("Loaded pre-trained: ", pretrained)
        
        for param in self.model.parameters():
            param.requires_grad = train_enc
        
        self.conv_layer1 = nn.Sequential(
            self.model.conv1,
            self.model.bn1,
            self.model.relu
        )
        self.conv_layer2 = nn.Sequential(
            self.model.maxpool,
            self.model.layer1
        )
        self.conv_layer3 = self.model.layer2
        self.conv_layer4 = self.model.layer3
        self.conv_layer5 = self.model.layer4

        self.linear_upsampling = nn.UpsamplingBilinear2d(scale_factor=2)
        self.deconv_layer0 = nn.Sequential(
            nn.Conv2d(in_channels=2048, out_channels=1024, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 2048, out_channels = 512, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 1024, out_channels = 256, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer3 = nn.Sequential(
            nn.Conv2d(in_channels = 512, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer4 = nn.Sequential(
            nn.Conv2d(in_channels = 128, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            self.linear_upsampling
        )
        self.deconv_layer5 = nn.Sequential(
            nn.Conv2d(in_channels = 64, out_channels = 64, kernel_size = 3, padding = 1, bias = True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = 64, out_channels = 1, kernel_size = 3, padding = 1, bias = True),
            nn.Sigmoid()
        )

        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    
    def forward(self, images):
        batch_size = images.size(0)

        out1 = self.conv_layer1(images)
        out2 = self.conv_layer2(out1)
        out3 = self.conv_layer3(out2)
        out4 = self.conv_layer4(out3)
        out5 = self.conv_layer5(out4)

        out5 = self.deconv_layer0(out5)

        x = torch.cat((out5,out4), 1)

        x = self.deconv_layer1(x)

        x = torch.cat((x, out3), 1)

        x = self.deconv_layer2(x)

        x = torch.cat((x, out2), 1)

        x = self.deconv_layer3(x)

        x = torch.cat((x, out1), 1)

        x = self.deconv_layer4(x)
        x = self.deconv_layer5(x)

        x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)

        if not self.training:
            x = self.blur(x)
            
        x = x.squeeze(1)
        return x


class ResT(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(ResT, self).__init__()

        self.model = darmo.create_model("rest_large", num_classes=1000, pretrained=True,)

        del self.model.avg_pool
        del self.model.head

        lite  = [512, 256, 128, 64, 64, 64]
        large = [768, 384, 192, 96, 96, 96]
        self.head = Decoder(channels=large, act="ReLU", 
                    output_size=output_size, readout=readout,
                    upsampling=[True, True, True, False, True, True]) 

    def forward(self, x):
        h, w = x.size(2), x.size(3)
        x = self.model.stem(x)
        out1 = x
        B, _, H, W = x.shape
        x = x.flatten(2).permute(0, 2, 1)

        # stage 1
        for blk in self.model.stage1:
            x = blk(x, H, W)
        x = x.permute(0, 2, 1).reshape(B, -1, H, W)
        out2 = x

        # stage 2
        x, (H, W) = self.model.patch_embed_2(x)
        for blk in self.model.stage2:
            x = blk(x, H, W)
        x = x.permute(0, 2, 1).reshape(B, -1, H, W)
        out3 = x

        # stage 3
        x, (H, W) = self.model.patch_embed_3(x)
        for blk in self.model.stage3:
            x = blk(x, H, W)
        x = x.permute(0, 2, 1).reshape(B, -1, H, W)
        out4 = x

        # stage 4
        x, (H, W) = self.model.patch_embed_4(x)
        for blk in self.model.stage4:
            x = blk(x, H, W)
        x = self.model.norm(x)

        x = x.permute(0, 2, 1).reshape(B, -1, H, W)

        out5 = x

        x = self.head(out1, out2, out3, out4, out5)
        return x
    

import torch
import torch.nn as nn

class BLIP2SaliencyNet(nn.Module):
    def __init__(self,  num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(BLIP2SaliencyNet, self).__init__()
        from transformers import Blip2Processor, Blip2Model

        self.model_name="Salesforce/blip2-opt-2.7b"
        # โหลด BLIP-2 processor และ model
        self.processor = Blip2Processor.from_pretrained(self.model_name)
        self.blip2 = Blip2Model.from_pretrained(self.model_name).vision_model

        # จำนวน channel ของ vision encoder
        self.in_channels = self.blip2.config.hidden_size

        # Decoder network สำหรับ saliency map
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(self.in_channels, 512, 3, stride=2, padding=1, output_padding=1),  # 16 → 32
            nn.ReLU(),
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),               # 32 → 64
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),               # 64 → 128
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),                # 128 → 256
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1),                                                      # [B, 1, H, W]
            nn.Sigmoid()
        )

        self.output_size = output_size

        self.blur = kornia.filters.GaussianBlur2d((11, 11), (10.5, 10.5))
    

    def forward(self, images):
        """
        images: torch.Tensor ขนาด [B, 3, H, W]
        """
        device = next(self.parameters()).device

        if isinstance(images, torch.Tensor):
            # แปลงกลับเป็น list ของ PIL (BLIP-2 รองรับ PIL หรือ raw images)
            from torchvision.transforms.functional import to_pil_image
            images_pil = [to_pil_image(img.cpu()) for img in images]
        else:
            raise TypeError("Input must be torch.Tensor of shape [B, 3, H, W]")

        # ใช้ processor เตรียม input ให้ BLIP-2
        inputs = self.processor(images=images_pil, return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            vision_feats = self.blip2(**inputs).last_hidden_state  # [B, N+1, C]

        # เอา CLS token ออก → reshape เป็น spatial
        vision_feats = vision_feats[:, 1:, :]  # [B, N, C]
        B, N, C = vision_feats.shape
        H = W = int(N ** 0.5)
        assert H * W == N, f"Cannot reshape N={N} into square (H=W)"
        vision_feats = vision_feats.transpose(1, 2).reshape(B, C, H, W)

        # ส่งเข้า decoder → saliency map
        saliency = self.decoder(vision_feats)

        # resize เป็นขนาด output ที่กำหนด
        saliency = nn.functional.interpolate(saliency, size=self.output_size, mode='bilinear', align_corners=False)
        if not self.training:
            saliency = self.blur(saliency)
        saliency = saliency.squeeze(1)
        return saliency  # [B, 1, H, W]


class EfficientViT_B1_CNN(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EfficientViT_B1_CNN, self).__init__()

        # MIT EfficientViT-B1 (Cai et al., ICCV 2023); stem + 4 stages, classification head removed
        self.model = timm.create_model('efficientvit_b1.r288_in1k', pretrained=bool(load_weight))
        del self.model.head

        self.head = Decoder_cnn(channels=[256, 128, 64, 32, 16, 16], act="Swish", output_size=output_size, readout=readout)

    def forward(self, x):
        x = self.model.stem(x)
        out1 = x
        x = self.model.stages[0](x)
        out2 = x
        x = self.model.stages[1](x)
        out3 = x
        x = self.model.stages[2](x)
        out4 = x
        x = self.model.stages[3](x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x


class EfficientViT_B1_MLP(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(EfficientViT_B1_MLP, self).__init__()

        # MIT EfficientViT-B1 (Cai et al., ICCV 2023); stem + 4 stages, classification head removed
        self.model = timm.create_model('efficientvit_b1.r288_in1k', pretrained=bool(load_weight))
        del self.model.head

        self.head = Decoder_mlp(channels=[256, 128, 64, 32, 16, 16], act="Swish", output_size=output_size, readout=readout)

    def forward(self, x):
        x = self.model.stem(x)
        out1 = x
        x = self.model.stages[0](x)
        out2 = x
        x = self.model.stages[1](x)
        out3 = x
        x = self.model.stages[2](x)
        out4 = x
        x = self.model.stages[3](x)
        out5 = x
        x = self.head(out1, out2, out3, out4, out5)
        return x


class DINOv2_B_MLP(nn.Module):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple",
                 blocks=(5, 8, 11), patch_grid=28, arch='vit_base_patch14_reg4_dinov2.lvd142m', dim=768):
        super(DINOv2_B_MLP, self).__init__()

        # DINOv2 ViT-B/14 with 4 registers (Oquab et al., TMLR 2024; Darcet et al., ICLR 2024), frozen.
        # The input (ImageNet-normalized, any size) is resized to patch_grid * 14 pixels (392 -> 28 x 28 tokens).
        # out3, out4, out5 are the normed patch tokens of blocks 6, 9 and 12 (0-based 5, 8, 11), each 768 x 28 x 28,
        # read by the unchanged MLP decoder; only the decoder is trained.
        self.model = timm.create_model(arch, pretrained=bool(load_weight), img_size=patch_grid * 14, num_classes=0)
        for p in self.model.parameters():
            p.requires_grad = False
        self.blocks = tuple(blocks)
        self.input_px = patch_grid * 14

        self.head = Decoder_mlp(channels=[dim, dim, dim, 32, 16, 16], act="Swish", output_size=output_size, readout=readout)

    def train(self, mode=True):
        super(DINOv2_B_MLP, self).train(mode)
        self.model.eval()
        return self

    def forward(self, x):
        x = F.interpolate(x, size=(self.input_px, self.input_px), mode='bilinear', align_corners=False)
        with torch.no_grad():
            out3, out4, out5 = self.model.get_intermediate_layers(x, n=self.blocks, reshape=True, norm=True)
        x = self.head(None, None, out3, out4, out5)
        return x


class DINOv2_L_MLP(DINOv2_B_MLP):

    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        # DINOv2 ViT-L/14 with 4 registers, frozen, with the token grid (28 x 28) and the relative depths of
        # DINOv2_B_MLP: blocks 12, 18 and 24 of 24 (0-based 11, 17, 23), each 1024 x 28 x 28.
        super(DINOv2_L_MLP, self).__init__(num_channels, train_enc, load_weight, output_size, readout,
                                           blocks=(11, 17, 23), patch_grid=28,
                                           arch='vit_large_patch14_reg4_dinov2.lvd142m', dim=1024)


class _TimmFeatures5(nn.Module):
    """Five encoder outputs (1/2, 1/4, 1/8, 1/16, 1/32) of a timm backbone, read by Decoder_cnn or Decoder_mlp.
    MobileNetV4 gives all five with features_only. StarNet gives four stages from 1/4; its stem output (1/2) is the first."""

    def __init__(self, arch, decoder, act="ReLU", load_weight=1, output_size=(480,640), readout="simple"):
        super(_TimmFeatures5, self).__init__()
        self.stem_first = arch.startswith('starnet')
        if self.stem_first:
            self.model = timm.create_model(arch, pretrained=bool(load_weight))
            del self.model.head, self.model.norm
            chs = [self.model.stem[0].conv.out_channels] + [f['num_chs'] for f in self.model.feature_info]
        else:
            self.model = timm.create_model(arch, pretrained=bool(load_weight), features_only=True)
            chs = list(self.model.feature_info.channels())
        assert len(chs) == 5, chs
        self.head = decoder(channels=[chs[4], chs[3], chs[2], chs[1], chs[0], 16], act=act, output_size=output_size, readout=readout)

    def forward(self, x):
        if self.stem_first:
            s = self.model.stem(x)
            feats = [s]
            x = s
            for st in self.model.stages:
                x = st(x)
                feats.append(x)
        else:
            feats = self.model(x)
        out1, out2, out3, out4, out5 = feats
        return self.head(out1, out2, out3, out4, out5)


class MobileNetV4M_CNN(_TimmFeatures5):
    # MobileNetV4-Conv-Medium (Qin et al., ECCV 2024), ImageNet-1k weights
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV4M_CNN, self).__init__('mobilenetv4_conv_medium.e500_r256_in1k', Decoder_cnn, "ReLU", load_weight, output_size, readout)


class MobileNetV4M_MLP(_TimmFeatures5):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MobileNetV4M_MLP, self).__init__('mobilenetv4_conv_medium.e500_r256_in1k', Decoder_mlp, "ReLU", load_weight, output_size, readout)


class StarNetS2_CNN(_TimmFeatures5):
    # StarNet-S2 (Ma et al., CVPR 2024), ImageNet-1k weights
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(StarNetS2_CNN, self).__init__('starnet_s2.in1k', Decoder_cnn, "ReLU", load_weight, output_size, readout)


class StarNetS2_MLP(_TimmFeatures5):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(StarNetS2_MLP, self).__init__('starnet_s2.in1k', Decoder_mlp, "ReLU", load_weight, output_size, readout)


class _Timm2025(nn.Module):
    """Five encoder outputs (1/2 ... 1/32) of a 2025 timm backbone (needs timm >= 1.0.31) for Decoder_cnn or Decoder_mlp.
    The 1/2 output is the activation after the first stem convolution (forward hook); the 1/4 ... 1/32 outputs are the four
    stages. MambaOut runs its stages channels-last; its outputs are permuted to NCHW for the decoder."""

    def __init__(self, arch, half_act, nhwc, decoder, act="ReLU", load_weight=1, output_size=(480,640), readout="simple"):
        super(_Timm2025, self).__init__()
        self.model = timm.create_model(arch, pretrained=bool(load_weight))
        for name in ('head', 'head_drop', 'norm', 'global_pool'):
            if hasattr(self.model, name):
                delattr(self.model, name)
        self.nhwc = nhwc
        self._half = None
        getattr(self.model.stem, half_act).register_forward_hook(self._grab)
        with torch.no_grad():
            chs = [t.shape[1] for t in self._features(torch.zeros(1, 3, 64, 64))]
        self.head = decoder(channels=[chs[4], chs[3], chs[2], chs[1], chs[0], 16], act=act, output_size=output_size, readout=readout)

    def _grab(self, module, inp, out):
        self._half = out

    def _nchw(self, t, c_last):
        return t.permute(0, 3, 1, 2).contiguous() if c_last else t

    def _features(self, x):
        x = self.model.stem(x)
        h = self._half  # NCHW for both backbones (checked 2026-12-02)
        feats = [h]
        for st in self.model.stages:
            x = st(x)
            feats.append(self._nchw(x, self.nhwc))
        return feats

    def forward(self, x):
        out1, out2, out3, out4, out5 = self._features(x)
        return self.head(out1, out2, out3, out4, out5)


class IFormerS_CNN(_Timm2025):
    # iFormer-S (Zheng, ICLR 2025), ImageNet-1k weights
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(IFormerS_CNN, self).__init__('iformer_s.in1k', 'act1', False, Decoder_cnn, "ReLU", load_weight, output_size, readout)


class IFormerS_MLP(_Timm2025):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(IFormerS_MLP, self).__init__('iformer_s.in1k', 'act1', False, Decoder_mlp, "ReLU", load_weight, output_size, readout)


class MambaOutFemto_CNN(_Timm2025):
    # MambaOut-Femto (Yu and Wang, CVPR 2025), ImageNet-1k weights
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MambaOutFemto_CNN, self).__init__('mambaout_femto.in1k', 'act', True, Decoder_cnn, "ReLU", load_weight, output_size, readout)


class MambaOutFemto_MLP(_Timm2025):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super(MambaOutFemto_MLP, self).__init__('mambaout_femto.in1k', 'act', True, Decoder_mlp, "ReLU", load_weight, output_size, readout)


class TimmAuto(nn.Module):
    """Five encoder outputs (1/2 ... 1/32) of any hierarchical timm backbone (features_only) for Decoder_cnn or Decoder_mlp.
    The 1/4 ... 1/32 outputs are the last feature level at each reduction. The 1/2 output is the 1/2 feature level if timm
    exposes one; otherwise the output of the last NCHW module at 1/2 resolution found by a probe pass (forward hook); for
    backbones with no 1/2 tensor at all (patchify stem) it is the 1/4 output upsampled by two (half_mode 'up').
    The MLP decoder uses only the 1/8, 1/16 and 1/32 outputs."""

    def __init__(self, arch, decoder, act="ReLU", load_weight=1, output_size=(480,640), readout="simple"):
        super(TimmAuto, self).__init__()
        self.model = timm.create_model(arch, pretrained=bool(load_weight), features_only=True)
        if arch in TIMM_AUTO_UNFUSED:  # torch 2.0.1 SDPA rejects its non-contiguous query on CUDA; math path, same function
            for m in self.model.modules():
                if hasattr(m, 'fused_attn'):
                    m.fused_attn = False
        red = list(self.model.feature_info.reduction())
        self.idx = {r: max(i for i, x in enumerate(red) if x == r) for r in (4, 8, 16, 32)}
        self._half, self.half_mode, self._hook_name = None, 'level', None
        was = self.model.training
        self.model.eval()
        with torch.no_grad():  # channels-last if dims 1-2 are the spatial size of a 64 x 96 probe
            fs = self.model(torch.zeros(1, 3, 64, 96))
        self.model.train(was)
        self.clast = {r: tuple(fs[self.idx[r]].shape[1:3]) == (64 // r, 96 // r) for r in (4, 8, 16, 32)}
        if 2 in red:
            self.idx[2] = max(i for i, x in enumerate(red) if x == 2)
        else:
            self.half_mode = self._find_half()
        with torch.no_grad():
            chs = [t.shape[1] for t in self._features(torch.zeros(1, 3, 64, 96))]
        self.head = decoder(channels=[chs[4], chs[3], chs[2], chs[1], chs[0], 16], act=act, output_size=output_size, readout=readout)

    def _find_half(self):
        seen, hooks = [], []
        for name, m in self.model.named_modules():
            if name:
                hooks.append(m.register_forward_hook(lambda mod, i, o, n=name: seen.append((n, o))))
        was = self.model.training
        self.model.eval()
        with torch.no_grad():
            self.model(torch.zeros(1, 3, 64, 96))
        self.model.train(was)
        for h in hooks:
            h.remove()
        last = None
        for n, o in seen:
            if not (torch.is_tensor(o) and o.dim() == 4):
                continue
            if o.shape[2] == 16 and o.shape[3] == 24:  # first NCHW 1/4 tensor ends the search
                break
            if o.shape[2] == 32 and o.shape[3] == 48:
                last = n
        if last is None:
            return 'up'
        self._hook_name = last
        dict(self.model.named_modules())[last].register_forward_hook(self._grab)
        return 'hook'

    def _grab(self, module, inp, out):
        self._half = out

    @staticmethod
    def _nchw(t, c_last):  # some timm models (MambaOut) return channels-last feature maps
        return t.permute(0, 3, 1, 2).contiguous() if c_last else t

    def _features(self, x):
        fs = self.model(x)
        f4, f8, f16, f32 = (self._nchw(fs[self.idx[r]], self.clast[r]) for r in (4, 8, 16, 32))
        if self.half_mode == 'level':
            h = fs[self.idx[2]]
        elif self.half_mode == 'hook':
            h = self._half
        else:
            h = F.interpolate(f4, scale_factor=2, mode='bilinear', align_corners=False)
        return [h, f4, f8, f16, f32]

    def forward(self, x):
        out1, out2, out3, out4, out5 = self._features(x)
        return self.head(out1, out2, out3, out4, out5)


# R18 screen: short name -> timm architecture (pretrained tag). Classes TA_<key>_CNN / TA_<key>_MLP are generated below.
TIMM_AUTO = {
    # compact (student candidates)
    'mnv4s': 'mobilenetv4_conv_small.e2400_r224_in1k', 'mnv4m': 'mobilenetv4_conv_medium.e500_r256_in1k',
    'mnv4hm': 'mobilenetv4_hybrid_medium.ix_e550_r384_in1k',
    'stars1': 'starnet_s1.in1k', 'stars2': 'starnet_s2.in1k', 'stars3': 'starnet_s3.in1k', 'stars4': 'starnet_s4.in1k',
    'repvit09': 'repvit_m0_9.dist_450e_in1k', 'repvit11': 'repvit_m1_1.dist_450e_in1k', 'repvit15': 'repvit_m1_5.dist_450e_in1k',
    'ghostv3': 'ghostnetv3_100.in1k',
    'iformert': 'iformer_t.in1k', 'iformers': 'iformer_s.in1k', 'iformerm': 'iformer_m.in1k',
    'mci0': 'fastvit_mci0.apple_mclip2_dfndr2b', 'mci2': 'fastvit_mci2.apple_mclip2_dfndr2b',
    'hgv2b0': 'hgnetv2_b0.ssld_stage2_ft_in1k', 'hgv2b1': 'hgnetv2_b1.ssld_stage2_ft_in1k', 'hgv2b2': 'hgnetv2_b2.ssld_stage2_ft_in1k',
    'mokobe': 'mambaout_kobe.in1k', 'mofemto': 'mambaout_femto.in1k',
    # large (teacher candidates)
    'cnxt_dv3': 'convnext_tiny.dinov3_lvd1689m', 'cnxs_dv3': 'convnext_small.dinov3_lvd1689m', 'cnxb_dv3': 'convnext_base.dinov3_lvd1689m',
    'mosmall': 'mambaout_small.in1k', 'mobase': 'mambaout_base.in1k',
    'iformerl': 'iformer_l.in1k', 'iformerh': 'iformer_h.in1k',
    'rdnets': 'rdnet_small.nv_in1k', 'rdnetb': 'rdnet_base.nv_in1k',
    'hgv2b5': 'hgnetv2_b5.ssld_stage2_ft_in1k', 'hgv2b6': 'hgnetv2_b6.ssld_stage2_ft_in1k',
    'mnv4hl': 'mobilenetv4_hybrid_large.ix_e600_r384_in1k',
    'mci3': 'fastvit_mci3.apple_mclip2_dfndr2b', 'mci4': 'fastvit_mci4.apple_mclip2_dfndr2b',
}


TIMM_AUTO_UNFUSED = {'iformer_t.in1k'}


def _make_ta(key, arch, dec):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        TimmAuto.__init__(self, arch, Decoder_cnn if dec == 'CNN' else Decoder_mlp, "ReLU", load_weight, output_size, readout)
    return type('TA_%s_%s' % (key, dec), (TimmAuto,), {'__init__': __init__})


for _k, _a in TIMM_AUTO.items():
    for _d in ('CNN', 'MLP'):
        globals()['TA_%s_%s' % (_k, _d)] = _make_ta(_k, _a, _d)


# R18 Addendum D: the same EfficientNet-B4 networks initialized from Noisy Student (JFT-300M) weights instead of aa_in1k
class EfficientNetB4NS_cnn(EfficientNetB4_cnn):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super().__init__(num_channels, train_enc, load_weight, output_size, readout, weights='tf_efficientnet_b4.ns_jft_in1k')

class EfficientNetB4NS_mlp(EfficientNetB4_mlp):
    def __init__(self, num_channels=3, train_enc=False, load_weight=1, output_size=(480,640), readout="simple"):
        super().__init__(num_channels, train_enc, load_weight, output_size, readout, weights='tf_efficientnet_b4.ns_jft_in1k')
