# Slim copy of FaceCLIP SDXL generation node
import os
import sys
from typing import List
import torch
from huggingface_hub import hf_hub_download
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
from PIL import Image

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_GROUNDING_PATH = os.path.join(_ROOT, 'core', 'face_clip', 'GroundingDINO')
if os.path.exists(_GROUNDING_PATH) and _GROUNDING_PATH not in sys.path:
    sys.path.append(_GROUNDING_PATH)

from core.face_clip.face_clip import FaceCLIP_L_G_Wrapper, TextModelOutput

_REPO_ID = 'ByteDance/FaceCLIP'
_ENCODER_FILE = 'model/face_clip_encoder.pt'
_UNET_FILE = 'model/unet.pt'
_CACHE = {'encoder': None, 'pipeline': None}

DEFAULT_NEGATIVE = (
    'nude, worst quality, low quality, normal quality, nsfw, abstract, glitch, deformed, '
    'mutated, ugly, disfigured, text, watermark, bad hands, error, jpeg artifacts, blurry, '
    'missing fingers, poorly drawn face, ugly eyes, imperfect eyes, deformed pupils, deformed iris, bad anatomy'
)


def _download(filename: str):
    if not os.path.exists(filename):
        hf_hub_download(_REPO_ID, filename=filename, local_dir='./')


def _load(device: str):
    if device != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Generation requires CUDA GPU.')
    if _CACHE['encoder'] is None:
        _download(_ENCODER_FILE)
        enc = FaceCLIP_L_G_Wrapper()
        sd = torch.load(_ENCODER_FILE, map_location='cpu')
        sd = {k.replace('model.', ''): v for k,v in sd.items()}
        enc.load_state_dict(sd)
        enc.to(device).eval()
        _CACHE['encoder'] = enc
    if _CACHE['pipeline'] is None:
        _download(_UNET_FILE)
        unet_sd = torch.load(_UNET_FILE, map_location='cpu')
        unet = UNet2DConditionModel.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', subfolder='unet', torch_dtype=torch.bfloat16)
        unet.load_state_dict(unet_sd)
        unet.eval()
        pipe = StableDiffusionXLPipeline.from_pretrained(
            'stabilityai/stable-diffusion-xl-base-1.0', unet=unet, torch_dtype=torch.bfloat16, variant='fp16', use_safetensors=True
        ).to(device)
        _CACHE['pipeline'] = pipe
    return _CACHE['encoder'], _CACHE['pipeline']


class FaceCLIPSDXLGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'face_image': ('IMAGE',),
                'prompt': ('STRING', {'default': 'A portrait photo.'}),
                'negative_prompt': ('STRING', {'default': ''}),
                'num_images': ('INT', {'default': 1, 'min':1, 'max':8}),
                'width': ('INT', {'default':864,'min':256,'max':2048,'step':8}),
                'height': ('INT', {'default':1152,'min':256,'max':2048,'step':8}),
                'seed': ('INT', {'default':453563,'min':0,'max':2**32-1}),
                'steps': ('INT', {'default':30,'min':10,'max':200}),
                'guidance': ('FLOAT', {'default':7.0,'min':0.0,'max':30.0}),
                'device': ('STRING', {'default':'cuda'}),
            }
        }
    RETURN_TYPES = ('IMAGE',)
    RETURN_NAMES = ('images',)
    FUNCTION = 'generate'
    CATEGORY = 'FaceCLIP'

    def generate(self, face_image: torch.Tensor, prompt: str, negative_prompt: str, num_images: int,
                 width: int, height: int, seed: int, steps: int, guidance: float, device: str='cuda'):
        encoder, pipe = _load(device)
        if face_image.dim() != 4 or face_image.shape[-1] != 3:
            raise ValueError(f'Expected (B,H,W,3) face_image, got {tuple(face_image.shape)}')
        b = face_image.shape[0]
        faces: List[torch.Tensor] = [face_image[i].permute(2,0,1).contiguous().to(device).float() for i in range(b)]
        face_mask = torch.ones(b, dtype=torch.bool, device=device)
        zero_faces = [torch.zeros_like(f) for f in faces]
        prompts = [prompt]*b
        neg_full = DEFAULT_NEGATIVE + (', ' + negative_prompt if negative_prompt else '')
        neg_prompts = [neg_full]*b
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            pos: TextModelOutput = encoder(faces, face_mask, prompts, device=device)
            neg: TextModelOutput = encoder(zero_faces, ~face_mask, neg_prompts, device=device)
        gen = torch.Generator(device=device).manual_seed(seed)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            out = pipe(prompt_embeds=pos.embeddings,
                       negative_prompt_embeds=neg.embeddings,
                       pooled_prompt_embeds=pos.pooled[-1],
                       negative_pooled_prompt_embeds=neg.pooled[-1],
                       num_images_per_prompt=num_images,
                       height=height,
                       width=width,
                       num_inference_steps=steps,
                       guidance_scale=guidance,
                       generator=gen)
        imgs: List[Image.Image] = out.images
        import numpy as np
        tensors = [torch.from_numpy(np.array(im).astype('float32')/255.0) for im in imgs]
        batch = torch.stack(tensors, dim=0)
        return (batch,)

NODE_CLASS_MAPPINGS = {'FaceCLIPSDXLGenerate': FaceCLIPSDXLGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {'FaceCLIPSDXLGenerate': 'FaceCLIP SDXL Generate'}
