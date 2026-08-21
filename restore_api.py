import os
import sys
import time
import tempfile
import shutil
from pathlib import Path

import cv2
import torch
from torchvision.transforms.functional import normalize
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS

# ---- Adjust paths for your local directory ----
CODEFORMER_DIR = Path(r"C:\Users\Office\Desktop\ImageRestore2\codeformer")
UPSCALE = 4  # SwinIR's nearest+conv upsampler only supports x4 -- this MUST be 4
NUM_CPU_THREADS = os.cpu_count() or 4
# -----------------------------------------------------

sys.path.insert(0, str(CODEFORMER_DIR))
os.chdir(str(CODEFORMER_DIR))

# Optimize CPU thread allocation
torch.set_num_threads(NUM_CPU_THREADS)

from basicsr.utils import img2tensor, tensor2img
from basicsr.utils.registry import ARCH_REGISTRY
from facelib.utils.face_restoration_helper import FaceRestoreHelper

# ---- Safely Register SwinIR Architecture ----
try:
    from basicsr.archs.swinir_arch import SwinIR
    swinir_arch_available = True
except ImportError:
    swinir_arch_available = False
    print("Warning: basicsr.archs.swinir_arch module not found. SwinIR will fall back to Lanczos.")

app = Flask(__name__)
CORS(app)

device = torch.device("cpu")

print(f"Loading CodeFormer + SwinIR Non-GAN pipeline (using {NUM_CPU_THREADS} CPU threads)...")
_start = time.time()

# ---- 1. Load CodeFormer Network ONCE ----
net = ARCH_REGISTRY.get("CodeFormer")(
    dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
    connect_list=["32", "64", "128", "256"],
).to(device)
_checkpoint = torch.load("weights/CodeFormer/codeformer.pth", map_location=device)
net.load_state_dict(_checkpoint["params_ema"])
net.eval()

# ---- 2. Load SwinIR Transformer (Non-GAN Background) ONCE ----
use_swinir = False
swinir_weights_path = Path("weights/swinir/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth")
SWINIR_WINDOW_SIZE = 8  # must match the window_size the model was built/loaded with below

if swinir_arch_available and swinir_weights_path.exists():
    try:
        bg_net = ARCH_REGISTRY.get("SwinIR")(
            upscale=UPSCALE,
            in_chans=3,
            img_size=64,
            window_size=SWINIR_WINDOW_SIZE,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="nearest+conv",  # real-world SR checkpoints use this, NOT pixelshuffle
            resi_connection="1conv",
        ).to(device)

        _swinir_checkpoint = torch.load(str(swinir_weights_path), map_location=device)

        # Some SwinIR releases wrap weights in a "params"/"params_ema" key,
        # others are the raw state dict directly -- handle both.
        if isinstance(_swinir_checkpoint, dict) and (
            "params_ema" in _swinir_checkpoint or "params" in _swinir_checkpoint
        ):
            param_key = "params_ema" if "params_ema" in _swinir_checkpoint else "params"
            bg_net.load_state_dict(_swinir_checkpoint[param_key])
        else:
            bg_net.load_state_dict(_swinir_checkpoint)

        bg_net.eval()
        use_swinir = True
        print("SwinIR model loaded successfully.")
    except Exception as e:
        print(f"Failed to load SwinIR state dict ({e}). Falling back to Lanczos resampling.")
else:
    print(f"SwinIR weights or architecture missing. Falling back to Lanczos resampling.")

# ---- 3. Load Face Helper ONCE ----
face_helper = FaceRestoreHelper(
    UPSCALE,
    face_size=512,
    crop_ratio=(1, 1),
    det_model="retinaface_resnet50",
    save_ext="png",
    use_parse=True,
    device=device,
)

print(f"Initialization complete in {time.time() - _start:.1f} seconds. Server ready.")


def enhance_background(img, scale=4):
    """Upscales image background using SwinIR Transformer or Lanczos fallback."""
    if not use_swinir:
        h, w = img.shape[:2]
        return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)

    window_size = SWINIR_WINDOW_SIZE
    img_tensor = img2tensor(img / 255.0, bgr2rgb=True, float32=True).unsqueeze(0).to(device)

    # SwinIR needs dimensions padded to a multiple of window_size, or the
    # output texture gets corrupted/misaligned (blocky, smeared detail).
    _, _, h_old, w_old = img_tensor.size()
    h_pad = (h_old // window_size + 1) * window_size - h_old
    w_pad = (w_old // window_size + 1) * window_size - w_old
    img_tensor = torch.cat([img_tensor, torch.flip(img_tensor, [2])], 2)[:, :, : h_old + h_pad, :]
    img_tensor = torch.cat([img_tensor, torch.flip(img_tensor, [3])], 3)[:, :, :, : w_old + w_pad]

    with torch.no_grad():
        output = bg_net(img_tensor)

    # Crop back to the real output size (undo the padding, scaled up)
    output = output[..., : h_old * scale, : w_old * scale]

    output_img = tensor2img(output.squeeze(0), rgb2bgr=True, min_max=(0, 1))
    return output_img.astype("uint8")


def restore_one_image(input_path: str, fidelity: float) -> str:
    """Runs face restoration with CodeFormer and Non-GAN background scaling."""
    face_helper.clean_all()

    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image file at {input_path}")

    face_helper.read_image(img)
    face_helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
    face_helper.align_warp_face()

    # Process faces with CodeFormer
    for cropped_face in face_helper.cropped_faces:
        cropped_face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
        normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        cropped_face_t = cropped_face_t.unsqueeze(0).to(device)

        with torch.no_grad():
            output = net(cropped_face_t, w=fidelity, adain=True)[0]
            restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
        restored_face = restored_face.astype("uint8")
        face_helper.add_restored_face(restored_face, cropped_face)

    # Non-GAN Background Enhancement
    bg_img = enhance_background(img, scale=UPSCALE)

    # Blend faces back onto improved background
    face_helper.get_inverse_affine(None)
    restored_img = face_helper.paste_faces_to_input_image(
        upsample_img=bg_img, draw_box=False
    )

    output_path = str(Path(tempfile.gettempdir()) / f"restored_{Path(input_path).name}")
    cv2.imwrite(output_path, restored_img)
    return output_path


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models_loaded": True, "swinir_active": use_swinir})


@app.route("/restore", methods=["POST"])
def restore():
    if "image" not in request.files:
        return jsonify({"error": "No 'image' file in the request"}), 400

    fidelity = float(request.form.get("fidelity", 0.7))
    image_file = request.files["image"]

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = str(Path(tmpdir) / image_file.filename)
        image_file.save(input_path)

        try:
            _t0 = time.time()
            output_path = restore_one_image(input_path, fidelity)
            print(f"Restored in {time.time() - _t0:.1f}s")
        except Exception as e:
            return jsonify({"error": "Restoration failed", "details": str(e)}), 500

        result_copy = str(Path(tempfile.gettempdir()) / f"result_{Path(output_path).name}")
        shutil.copy(output_path, result_copy)

    return send_file(result_copy, mimetype="image/png")


if __name__ == "__main__":
    print("Restoration API running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
