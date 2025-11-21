import torch
from PIL import Image
from torchvision.transforms import ToTensor
from comfyui_faceclip.generation_node import FaceCLIPSDXLGenerate

def main():
    if not torch.cuda.is_available():
        print('CUDA not available; generate test skipped.')
        return
    node = FaceCLIPSDXLGenerate()
    img = Image.open('asset/0001_female.png').convert('RGB')
    t = ToTensor()(img).unsqueeze(0).permute(0,2,3,1).contiguous()
    images = node.generate(
        face_image=t,
        prompt='A cinematic portrait of the person in dramatic lighting',
        negative_prompt='',
        num_images=1,
        width=864,
        height=1152,
        seed=12345,
        steps=20,
        guidance=7.0,
        device='cuda'
    )[0]
    print('Generated batch shape:', images.shape)

if __name__ == '__main__':
    main()
