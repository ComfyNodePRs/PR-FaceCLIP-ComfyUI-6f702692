import torch
from PIL import Image
from torchvision.transforms import ToTensor
from comfyui_faceclip.faceclip_node import FaceCLIPTextImageEncode


def main():
    if not torch.cuda.is_available():
        print('CUDA not available; encode test skipped.')
        return
    node = FaceCLIPTextImageEncode()
    img = Image.open('asset/0001_female.png').convert('RGB')
    t = ToTensor()(img).unsqueeze(0).permute(0,2,3,1).contiguous()
    embeds, pooled = node.encode(t, 'A cinematic portrait', 'cuda')
    print('Embeds shape:', embeds.shape)
    print('Pooled shape:', pooled.shape)

if __name__ == '__main__':
    main()
