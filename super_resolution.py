import sys
import types
import numpy as np

try:
    from torchvision.transforms.functional import rgb_to_grayscale
except ImportError:
    raise

functional_tensor = types.ModuleType(
    "torchvision.transforms.functional_tensor"
)
functional_tensor.rgb_to_grayscale = rgb_to_grayscale

sys.modules["torchvision.transforms.functional_tensor"] = functional_tensor

from functools import lru_cache
import torch
import cv2
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"

MODEL_NAME = "RealESRGAN_x4plus_anime_6B.pth"
MODEL_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    f"v0.2.2.4/{MODEL_NAME}"
)
MODEL_PATH = WEIGHTS_DIR / MODEL_NAME


def download_model():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        print(f"Pobieranie modelu {MODEL_NAME}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Pobieranie zakończone.")

# !!!
# pip install realesrgan
# !!!

SCALE = 4

@lru_cache(maxsize=1)
def get_realesrgan_model():

    download_model()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=6,
        num_grow_ch=32,
        scale=4
    )

    upscaler = RealESRGANer(
        scale=SCALE,
        model_path=str(MODEL_PATH),
        model=model,
        tile=400,
        tile_pad=10,
        pre_pad=0,
        half=(device.type == "cuda"),
        device=device
    )

    return upscaler



def upscale(image):
    upscaler = get_realesrgan_model()

    if not isinstance(image, np.ndarray):
        image = np.array(image)

    # PIL RGB -> OpenCV BGR
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    output, _ = upscaler.enhance(image, outscale=SCALE)

    # OpenCV BGR -> RGB
    output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

    return output


# STARE

# from functools import lru_cache

# import torch

# from py_real_esrgan.model import RealESRGAN

# SUPER_RESOLUTION_SCALE = 4


# @lru_cache(maxsize=None)
# def get_realesrgan_model():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = RealESRGAN(device, scale=SUPER_RESOLUTION_SCALE)
#     # model.load_weights()
#     model.load_weights("weights/RealESRGAN_x4.pth", download=True)

#     return model


# def upscale(image):
#     return get_realesrgan_model().predict(image)