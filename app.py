import os
import io
import sys
import time
from pathlib import Path

import cv2
import torch
import numpy as np
from PIL import Image
from torchvision.transforms.functional import normalize
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import Response

CODEFORMER_DIR = Path(__file__).parent / "CodeFormer"
UPSCALE = 4
NUM_CPU_THREADS = os.cpu_count() or 4

sys.path.insert(0, str(CODEFORMER_DIR))
os.chdir(str(CODEFORMER_DIR))

torch.set_num_threads(NUM_CPU_THREADS)

from basicsr.utils import img2tensor, tensor2img
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.utils.download_util import load_file_from_url
from facelib.utils.face_restoration_helper import FaceRestoreHelper

try:
    from basicsr.archs.swinir_arch import SwinIR
    swinir_arch_available = True
except ImportError:
    swinir_arch_available = False

app = FastAPI(title="Face Restoration Microservice")
device = torch.device("cpu")

print(f"Loading CodeFormer pipeline using {NUM_CPU_THREADS} CPU threads...")
_start = time.time()

CODEFORMER_WEIGHTS_URL = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"
DETECTION_WEIGHTS_URL = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth"
PARSING_WEIGHTS_URL = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth"

if not Path("weights/CodeFormer/codeformer.pth").exists():
    load_file_from_url(url=CODEFORMER_WEIGHTS_URL, model_dir="weights/CodeFormer", progress=True)
if not Path("weights/facelib/detection_Resnet50_Final.pth").exists():
    load_file_from_url(url=DETECTION_WEIGHTS_URL, model_dir="weights/facelib", progress=True)
if not Path("weights/facelib/parsing_parsenet.pth").exists():
    load_file_from_url(url=PARSING_WEIGHTS_URL, model_dir="weights/facelib", progress=True)

net = ARCH_REGISTRY.get("CodeFormer")(
    dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
    connect_list=["32", "64", "128", "256"],
).to(device)
_checkpoint = torch.load("weights/CodeFormer/codeformer.pth", map_location=device)
net.load_state_dict(_checkpoint["params_ema"])
net.eval()

use_swinir = False
swinir_weights_path = Path("weights/swinir/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth")
SWINIR_WINDOW_SIZE = 8

if swinir_arch_available and swinir_weights_path.exists():
    try:
        bg_net = ARCH_REGISTRY.get("SwinIR")(
            upscale=UPSCALE, in_chans=3, img_size=64, window_size=SWINIR_WINDOW_SIZE,
            img_range=1.0, depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
            upsampler="nearest+conv", resi_connection="1conv",
        ).to(device)
        _swinir_checkpoint = torch.load(str(swinir_weights_path), map_location=device)
        if isinstance(_swinir_checkpoint, dict) and (
            "params_ema" in _swinir_checkpoint or "params" in _swinir_checkpoint
        ):
            param_key = "params_ema" if "params_ema" in _swinir_checkpoint else "params"
            bg_net.load_state_dict(_swinir_checkpoint[param_key])
        else:
            bg_net.load_state_dict(_swinir_checkpoint)
        bg_net.eval()
        use_swinir = True
        print("SwinIR model loaded.")
    except Exception as e:
        print(f"SwinIR load failed ({e}). Falling back to Lanczos resampling.")
else:
    print("SwinIR weights not found. Falling back to Lanczos resampling.")

face_helper = FaceRestoreHelper(
    UPSCALE, face_size=512, crop_ratio=(1, 1),
    det_model="retinaface_resnet50", save_ext="png",
    use_parse=True, device=device,
)

print(f"Startup complete in {time.time() - _start:.1f} seconds.")


def enhance_background(img, scale=4):
    if not use_swinir:
        h, w = img.shape[:2]
        return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)

    window_size = SWINIR_WINDOW_SIZE
    img_tensor = img2tensor(img / 255.0, bgr2rgb=True, float32=True).unsqueeze(0).to(device)
    _, _, h_old, w_old = img_tensor.size()
    h_pad = (h_old // window_size + 1) * window_size - h_old
    w_pad = (w_old // window_size + 1) * window_size - w_old
    img_tensor = torch.cat([img_tensor, torch.flip(img_tensor, [2])], 2)[:, :, : h_old + h_pad, :]
    img_tensor = torch.cat([img_tensor, torch.flip(img_tensor, [3])], 3)[:, :, :, : w_old + w_pad]

    with torch.no_grad():
        output = bg_net(img_tensor)

    output = output[..., : h_old * scale, : w_old * scale]
    output_img = tensor2img(output.squeeze(0), rgb2bgr=True, min_max=(0, 1))
    return output_img.astype("uint8")


def restore_one_image(img, fidelity: float):
    face_helper.clean_all()
    face_helper.read_image(img)
    face_helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
    face_helper.align_warp_face()

    for cropped_face in face_helper.cropped_faces:
        cropped_face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
        normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        cropped_face_t = cropped_face_t.unsqueeze(0).to(device)

        with torch.no_grad():
            output = net(cropped_face_t, w=fidelity, adain=True)[0]
            restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
        restored_face = restored_face.astype("uint8")
        face_helper.add_restored_face(restored_face, cropped_face)

    bg_img = enhance_background(img, scale=UPSCALE)
    face_helper.get_inverse_affine(None)
    restored_img = face_helper.paste_faces_to_input_image(upsample_img=bg_img, draw_box=False)
    return restored_img


@app.get("/")
def read_root():
    return {"message": "CodeFormer Face Restoration API is running", "swinir_active": use_swinir}


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True, "swinir_active": use_swinir}


@app.post("/restore")
async def restore_face(image: UploadFile = File(...), fidelity: float = Form(0.7)):
    input_bytes = await image.read()
    pil_img = Image.open(io.BytesIO(input_bytes)).convert("RGB")
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    restored_img = restore_one_image(cv_img, fidelity)

    ok, buffer = cv2.imencode(".png", restored_img)
    return Response(content=buffer.tobytes(), media_type="image/png")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)