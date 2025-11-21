# Slim copy of FaceCLIP encode node for standalone ComfyUI package
import os
import sys
import torch
from typing import List
from huggingface_hub import hf_hub_download

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_GROUNDING_PATH = os.path.join(_ROOT, 'core', 'face_clip', 'GroundingDINO')
if os.path.exists(_GROUNDING_PATH) and _GROUNDING_PATH not in sys.path:
    sys.path.append(_GROUNDING_PATH)

# Import from original repository path expectation; for slim package user must place this folder
# inside ComfyUI/custom_nodes and keep FaceCLIP repo root above or vendor required modules.
from core.face_clip.face_clip import FaceCLIP_L_G_Wrapper, TextModelOutput

_FACECLIP_ENCODER = None
_REPO_ID = 'ByteDance/FaceCLIP'
_MODEL_FILE = 'model/face_clip_encoder.pt'


def load_faceclip_encoder(device: str = 'cuda') -> FaceCLIP_L_G_Wrapper:
    global _FACECLIP_ENCODER
    if _FACECLIP_ENCODER is not None:
        return _FACECLIP_ENCODER
    if not os.path.exists(_MODEL_FILE):
        hf_hub_download(_REPO_ID, filename='model/face_clip_encoder.pt', local_dir='./')
    encoder = FaceCLIP_L_G_Wrapper()
    state_dict = torch.load(_MODEL_FILE, map_location='cpu')
    state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
    encoder.load_state_dict(state_dict)
    encoder.to(device)
    encoder.eval()
    _FACECLIP_ENCODER = encoder
    return _FACECLIP_ENCODER


class FaceCLIPTextImageEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'image': ('IMAGE',),
                'text': ('STRING', {'default': 'A portrait.'}),
                'device': ('STRING', {'default': 'cuda'}),
            }
        }

    RETURN_TYPES = ('FACECLIP_EMBEDS', 'FACECLIP_POOLED')
    RETURN_NAMES = ('faceclip_embeddings', 'faceclip_pooled')
    FUNCTION = 'encode'
    CATEGORY = 'FaceCLIP'

    def encode(self, image: torch.Tensor, text: str, device: str = 'cuda'):
        if device != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('FaceCLIP encoder requires CUDA GPU.')
        encoder = load_faceclip_encoder(device)
        if image.dim() != 4 or image.shape[-1] != 3:
            raise ValueError(f'Expected (B,H,W,3) image tensor, got {tuple(image.shape)}')
        batch_size = image.shape[0]
        face_images: List[torch.Tensor] = [image[i].permute(2,0,1).contiguous().to(device).float() for i in range(batch_size)]
        face_exist_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        text_list = [text]*batch_size
        output: TextModelOutput = encoder(face_images, face_exist_mask, text_list, device=device)
        return (output.embeddings, output.pooled[-1])


NODE_CLASS_MAPPINGS = {'FaceCLIPTextImageEncode': FaceCLIPTextImageEncode}
NODE_DISPLAY_NAME_MAPPINGS = {'FaceCLIPTextImageEncode': 'FaceCLIP Encode (Image+Text)'}
