from functools import lru_cache
import torch
import cv2
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

# !!!
# pip install realesrgan
# !!!

SCALE = 4
MODEL = "weights/RealESRGAN_x4plus_anime_6B.pth" # Jak to zadziała to XD


@lru_cache(maxsize=None)
def get_realesrgan_model():
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    upscaler = RealESRGANer(
        scale=SCALE,
        model_path=MODEL,
        model=model,
        tile=0,  # Możesz ustawić na 400 jeśli brakuje VRAM
        tile_pad=10,
        pre_pad=0,
        device=device,
    )
    return upscaler


def upscale(image):
    upscaler = get_realesrgan_model()
    output, _ = upscaler.enhance(image, outscale=SCALE)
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
