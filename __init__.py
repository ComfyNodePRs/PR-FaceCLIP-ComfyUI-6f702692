"""Root package initializer for FaceCLIP-ComfyUI custom nodes.

Exposes NODE_CLASS_MAPPINGS and NODE_DISPLAY_NAME_MAPPINGS so ComfyUI's
dynamic loader can import this folder as a Python package.

If you see ModuleNotFoundError for `core.face_clip.face_clip`, ensure
the original FaceCLIP repository is also present (e.g. cloned adjacent
to this slim package) or vendor the required `core/` subtree here.
"""

from comfyui_faceclip import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: F401
