# AgriDepth

**Efficient monocular depth estimation for agricultural robotics**

<img width="2235" height="2965" alt="agridepth_comparison" src="https://github.com/user-attachments/assets/ad1a2a05-c2a2-41d9-bec4-d8de1eb53be8" />


[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face-FFCC4D)](https://huggingface.co/spaces/Ro5ey/AgriDepth) ![Python](https://img.shields.io/badge/Python-ML%20pipeline-3776AB) ![ONNX](https://img.shields.io/badge/ONNX-Browser%20inference-005CED)

AgriDepth investigates whether reducing camera image resolution can improve the speed of monocular depth estimation while preserving relative depth ordering in agricultural scenes. It uses the pretrained Depth Anything V2 Small model, with a DINOv2 backbone and a DPT depth decoder. No model training or fine-tuning was performed.

**Live application:** [Try AgriDepth](https://huggingface.co/spaces/Ro5ey/AgriDepth)

## Motivation

Agricultural robots need timely spatial information about their surroundings. A monocular camera can provide dense predicted depth information at relatively low hardware cost, but image resolution and computation affect processing latency. This project explores that trade-off as a preliminary step toward camera-based robotic perception, potentially complementing metric measurements from LiDAR.

## Results

Across five agricultural photographs, limiting the longest image dimension to 480 pixels while preserving aspect ratio produced:

- **2.27x mean per-image pipeline speedup**
- **24.88 FPS mean estimated optimized throughput**
- **0.9913 mean Spearman rank correlation** with original-resolution predictions
- **40.29 ms mean optimized pipeline latency**

| Scene | Original input (W x H) | Optimized input (W x H) | Original latency (ms) | Optimized latency (ms) | Original FPS | Optimized FPS | Speedup | Spearman rho |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crop rows | 960 x 624 | 480 x 312 | 93.15 | 37.52 | 10.73 | 26.65 | 2.48x | 0.9980 |
| Tractor | 960 x 640 | 480 x 320 | 90.69 | 40.41 | 11.03 | 24.75 | 2.24x | 0.9859 |
| Greenhouse | 960 x 1438 | 320 x 480 | 100.62 | 39.73 | 9.94 | 25.17 | 2.53x | 0.9881 |
| Livestock field | 960 x 640 | 480 x 320 | 90.65 | 39.96 | 11.03 | 25.03 | 2.27x | 0.9864 |
| Muddy track | 480 x 640 | 360 x 480 | 79.43 | 43.82 | 12.59 | 22.82 | 1.81x | 0.9979 |

These results are from the **Python/PyTorch pipeline on a Tesla T4**, not the quantized browser application. FPS is estimated from reciprocal mean single-image pipeline latency, not measured live-video throughput. Mean FPS, speedup and correlation are arithmetic averages of the five per-image results.

**Result files:** [Experimental CSV](results/agridepth_results.csv) · [Depth comparison PNG](results/agridepth_comparison.png)

A separate preliminary flower-image experiment reduced the input from 5184 x 3456 to 480 x 320, obtaining 511.03 ms versus 41.53 ms (12.30x speedup) with a Spearman correlation of 0.9828. This result is not part of the five-scene averages.

## Architecture

```mermaid
flowchart TD
    A[RGB photograph] --> B[Original or aspect-ratio-preserving resize]
    B --> C[Model image processor]
    C --> D[DINOv2 encoder: patch embeddings and contextual features]
    D --> E[DPT depth decoder]
    E --> F[Post-processing: relative inverse-depth prediction]
    F --> G[Normalize and visualize]
    G --> H[Colour depth map and PNG export]
    F --> I[Compare depth ordering at matching resolution]
    B --> J[Time prediction pipeline]
    J --> K[Latency and estimated FPS]
```

The PyTorch checkpoint contains 24,785,089 parameters. The encoder uses 14 x 14 image patches; the decoder generates dense depth predictions. Changing a colour map is a visualization operation, not a change to the model's learned parameters.

## Experimental methodology

1. Use five photographs covering crop rows, a tractor, a greenhouse, a livestock field and a muddy farm track.
2. Generate reference predictions at the original input resolutions and optimized predictions with longest side capped at 480 pixels, preserving aspect ratio using Lanczos resizing.
3. Perform two warm-up calls and ten timed sequential pipeline calls per image and resolution (100 timed calls total), synchronizing CUDA for timing.
4. Record average latency and calculate estimated FPS as the reciprocal of mean latency. Speedup is the ratio of original to optimized mean latency.
5. Resize reference depth predictions to the optimized output dimensions using OpenCV area interpolation and compute Spearman rank correlation between corresponding pixels.
6. Compare depth maps visually using an Inferno colour map.

Timing includes Hugging Face pipeline preprocessing, model forward pass and post-processing, but excludes the external resolution resize, separate visualization, image upload and browser rendering. Spearman correlation assesses agreement with the model's own reference prediction; it does not measure absolute depth accuracy.

## Two implementations

| Python research pipeline | Static browser application |
|---|---|
| PyTorch + Hugging Face Transformers | Transformers.js + ONNX Runtime WASM |
| Original Depth Anything V2 Small checkpoint | Quantized q8 ONNX checkpoint |
| Kaggle benchmarks and Gradio interface | Free Static Space; runs locally in the visitor's browser |
| Inference on CPU or available CUDA GPU | No Python server or API key required |

The browser app caches predictions so switching colour maps does not require a new inference. Its latency depends on the visitor's hardware and runtime. The quantized browser model has not been benchmarked against the PyTorch reference in this project.

## Repository contents

| File | Purpose |
|---|---|
| [agridepth-monocular-depth-estimation.ipynb](agridepth-monocular-depth-estimation.ipynb) | Kaggle experimental notebook |
| [app.py](app.py) | Standalone Python/Gradio implementation |
| [index.html](index.html) | Static browser implementation used by the live Space |
| [requirements.txt](requirements.txt) | Python dependencies |
| [results/agridepth_results.csv](results/agridepth_results.csv) | Measured agricultural scene results |
| [results/agridepth_comparison.png](results/agridepth_comparison.png) | Visual comparison of original and optimized predictions |
| [image_sources.md](image_sources.md) | Test photograph attribution (source and license details pending) |
| [.gitignore](.gitignore) | Ignored local and generated files |
| [LICENSE](LICENSE) | Apache License 2.0 for original project code |

## Run locally

Python 3.10+ is recommended for broad dependency compatibility. The first execution downloads the model weights. Install the appropriate CUDA-enabled PyTorch build if GPU inference is required (see [PyTorch installation instructions](https://pytorch.org/get-started/locally/)).

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open the local Gradio URL printed in your terminal. Upload an RGB image, choose original or optimized resolution and generate its relative depth map. The standalone app uses the same basic pipeline as the Kaggle demonstration, but its exact environment should be tested separately.

To reproduce the notebook experiment, attach the original five test images to Kaggle (or adjust the input directory), enable internet access and select the intended hardware. Run the cells in order. The original Kaggle dataset is not bundled here.

### Experimental environment (recorded in Kaggle)

| Component | Version / device |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.20.2 |
| OpenCV | 4.14.0 |
| Python checkpoint | `depth-anything/Depth-Anything-V2-Small-hf` |
| Browser checkpoint | `onnx-community/depth-anything-v2-small` |
| Browser library | Transformers.js 3.8.1 |

## Limitations and future work

- Predictions are relative inverse depth, not distances in metres. They cannot directly support metric obstacle thresholds.
- Five images constitute a small exploratory test set; results cannot establish broad agricultural generalization.
- There is no ground-truth depth sensor or calibrated distance reference. High rank correlation can occur even when both predictions contain errors; large smooth regions may dominate the metric.
- No live robotic navigation, obstacle avoidance or safety validation was performed.
- Future work could include ground-truth depth evaluation, object-level and boundary-specific metrics, camera/LiDAR alignment and benchmarking on an actual mobile robot.

## References and attribution

- [Depth Anything V2 (paper)](https://arxiv.org/abs/2406.09414)
- [Depth Anything V2 Small — PyTorch checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
- [Depth Anything V2 Small — ONNX checkpoint](https://huggingface.co/onnx-community/depth-anything-v2-small)
- [DINOv2 (paper)](https://arxiv.org/abs/2304.07193)
- [Transformers.js](https://huggingface.co/docs/transformers.js)

The pretrained models are third-party work. Photograph creators and applicable image licenses must be credited separately in `image_sources.md`; the repository's code license does not relicense those photographs or pretrained weights.

## License

Copyright © 2026 Rosemary Ojoawo. The original AgriDepth code is licensed under the [Apache License 2.0](LICENSE). Third-party model weights, dependencies, source photographs and reproduced image content remain subject to their respective licenses. Photograph attribution is not yet complete; consult [image_sources.md](image_sources.md) before redistributing the image content.

Developed by **Rosemary Ojoawo**.
