"""AgriDepth: standalone Gradio demo using the pretrained PyTorch checkpoint."""
import tempfile
import time

import cv2
import gradio as gr
import torch
from PIL import Image
from transformers import pipeline

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEVICE = 0 if torch.cuda.is_available() else -1
COLORMAPS = {
    "Inferno": cv2.COLORMAP_INFERNO,
    "Jet": cv2.COLORMAP_JET,
    "Turbo": cv2.COLORMAP_TURBO,
}

# Load once; reuse fixed model parameters for every request.
depth_model = pipeline("depth-estimation", model=MODEL_ID, device=DEVICE)


def resize_image(img, max_size=480):
    """Limit the longest image dimension without changing the aspect ratio."""
    width, height = img.size
    scale = min(1, max_size / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return img.resize(size, Image.Resampling.LANCZOS)


def generate_depth(img, mode, colour_map):
    if img is None:
        raise gr.Error("Please upload an image.")
    img = img.convert("RGB")
    original_size = img.size
    if mode == "Optimized":
        img = resize_image(img)

    # Time the prediction pipeline, not the web interface or color mapping.
    if DEVICE >= 0:
        torch.cuda.synchronize(DEVICE)
    start = time.perf_counter()
    prediction = depth_model(img)
    if DEVICE >= 0:
        torch.cuda.synchronize(DEVICE)
    latency = time.perf_counter() - start

    depth = prediction["predicted_depth"].detach().cpu().numpy()
    normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX,
                               dtype=cv2.CV_8U)
    coloured = cv2.applyColorMap(normalized, COLORMAPS[colour_map])
    output = Image.fromarray(cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB))

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as file:
        download_path = file.name
    output.save(download_path)

    metrics = (
        f"Original resolution: {original_size}\n"
        f"Processing resolution: {img.size}\n"
        f"Pipeline latency: {latency * 1000:.2f} ms\n"
        f"Estimated FPS: {1 / latency:.2f}\n"
        "Depth type: Relative inverse depth (not metres)"
    )
    return output, metrics, download_path


def build_demo():
    return gr.Interface(
        fn=generate_depth,
        inputs=[
            gr.Image(type="pil", label="Upload an image"),
            gr.Radio(["Original", "Optimized"], value="Optimized",
                     label="Processing mode"),
            gr.Dropdown(list(COLORMAPS), value="Inferno", label="Colour map"),
        ],
        outputs=[
            gr.Image(label="Predicted depth map"),
            gr.Textbox(label="Performance metrics", lines=5),
            gr.File(label="Download depth map"),
        ],
        title="AgriDepth",
        description=("Monocular depth estimation for agricultural environments "
                     "using Depth Anything V2. Predictions are relative, not "
                     "physical distances. Not validated for safety-critical navigation."),
    )


if __name__ == "__main__":
    build_demo().launch()
