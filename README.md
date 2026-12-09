# 3D Face Reconstruction from a Single 2D Image — FaceLift

Practical assignment — Computer Vision, Riga Technical University
**Author:** Geoffroy-Junior Gankoue-Dzon

| | |
|---|---|
| Method | **FaceLift** — *Learning Generalizable Single Image 3D Face Reconstruction from Synthetic Heads* (Lyu, Zhou, Yang, Shu, ICCV 2025) |
| Original project | <https://github.com/weijielyu/FaceLift>, used at commit `0a9420c1480db1e22daa6dee192b76a013295992` |
| Native output | full-head **3D Gaussians** (`gaussians.ply`) + 360° renders (`turntable.mp4`) |
| Environment | Google Colab, NVIDIA Tesla T4 (15 GB) |
| Notebook | [`FaceLift_Colab.ipynb`](FaceLift_Colab.ipynb) (all steps, in order) |

---

## 1. Method and choice

The assignment offers MICA (metric identity shape on the FLAME model), DECA (FLAME shape, expression and fine
surface detail) and FaceLift (a full-head 3D Gaussian representation rendered from any viewpoint).

**I chose FaceLift because:**
1. it reconstructs the **whole head** (hair, ears, back of the head), not only the face area of a parametric model;
2. it makes the difference between **observed and predicted** explicit: a multi-view diffusion model first
   *generates* 6 views of the head (front, front-right, right, back, left, front-left), and the 3D Gaussians are then
   reconstructed from these generated views;
3. its pretrained weights download automatically, while DECA and MICA require a FLAME licence account, and DECA is
   pinned to Python 3.7 / PyTorch 1.6, which are no longer available on Colab.

Trade-off: FaceLift is appearance-oriented and has **no metric scale**, unlike MICA.

**Pipeline:**
```
photo → background removal (rembg) → face detection (MTCNN) → crop/scale to 512×512
      → multi-view diffusion: 6 GENERATED views
      → GS-LRM transformer: 3D Gaussians (gaussians.ply)
      → Gaussian rasterizer: renders (output.png, turntable.mp4)
```
FaceLift is trained on synthetic heads and **always treats the input image as the front view**.

---

## 2. Repository content

```
FaceLift_Colab.ipynb        complete notebook (installation, preprocessing, runs, screenshots, check, analysis)
requirements-facelift.txt   pinned Python packages (Python 3.12)
scripts/check_detection.py  repeats FaceLift's own face detection (rembg + MTCNN, p > 0.8) on one image
scripts/extract_views.py    labelled screenshots, 3×2 grid and GIF from turntable.mp4
patches/facelift_changes.diff   exact diff of my changes to FaceLift
logs/                       run logs, preprocessing logs (JSON), pip freeze, GPU info, versions and commits
results/frontal/            result from frontal.jpg
results/profile_A/          result from profile.jpg
results/detection/          face detection evidence for both photos
results/check/              independent check (predicted vs real)
```
Not included: FaceLift's source (cloned at the pinned commit by the notebook), its pretrained weights (licence),
`gaussians.ply` / `turntable.mp4` (≈ 50 MB and 9 MB per run, kept on Google Drive), my original photographs
(submitted to ORTUS).

---

## 3. Environment

| Item | Value |
|---|---|
| Platform | Google Colab, Ubuntu 24.04.4, gcc 13.3 |
| GPU | NVIDIA Tesla T4, 15 360 MiB, compute capability 7.5, driver 580.82 |
| Colab default | Python 3.13.16, PyTorch 2.14.1 + CUDA 13.0 (**not used**, see below) |
| Python (isolated env) | 3.12.3, created with `uv` in `/content/fl312` |
| PyTorch | 2.4.0 + CUDA 12.1, torchvision 0.19.0 |
| Key packages | xformers 0.0.27.post2, diffusers 0.30.3, transformers 4.44.2, numpy 1.26.4, rembg 2.0.66, facenet-pytorch 2.6.0 (full list: `logs/pip_freeze.txt`) |
| CUDA compiler for the rasterizer | NVIDIA CUDA 12.4.131 (official redistributable archives) |
| diff-gaussian-rasterization | graphdeco-inria, commit `59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d` |
| FaceLift | commit `0a9420c1480db1e22daa6dee192b76a013295992` + `patches/facelift_changes.diff` |
| Run time (T4) | ≈ 2 min per image (39 s for the 50 diffusion steps) |

### Installation problems and solutions

| Problem | Solution |
|---|---|
| Colab provides **Python 3.13**; FaceLift's pinned versions (PyTorch 2.4.0, xformers 0.0.27, numpy 1.26) have no Python 3.13 packages | isolated **Python 3.12** environment created with `uv` |
| Colab's CUDA compiler is **13.0**, PyTorch 2.4.0 is built with CUDA **12**; the rasterizer must be compiled with the same major version | NVIDIA's CUDA **12.4.1** archives (`cuda_nvcc`, `cuda_cudart`, `cuda_cccl`) downloaded to `/content/cuda-12.4`; 12.4 instead of 12.1 because it supports gcc 13 |
| gcc 13 does not compile the rasterizer (`uint32_t` undeclared) | one line `#include <cstdint>` added to `cuda_rasterizer/rasterizer_impl.h` |
| `scikit-image==0.21.0` has no Python 3.12 package | 0.22.0 |
| the latest `rembg` needs numpy ≥ 2.3 and no longer installs `onnxruntime` | `rembg==2.0.66` + `onnxruntime==1.20.1`, `opencv-python-headless==4.10.0.84` |
| `facenet-pytorch` declares torch < 2.3 | installed with `--no-deps` (as in FaceLift's own setup script) |

### Changes to FaceLift (`patches/facelift_changes.diff`)

| File | Change | Reason |
|---|---|---|
| `gslrm/model/utils_transformer.py` (3 calls) | `op=(xops.fmha.flash.FwOp, xops.fmha.flash.BwOp)` → `op=None` | FlashAttention requires compute capability ≥ 8.0; the T4 has 7.5. xformers then selects a supported kernel; the attention computation is unchanged |
| `inference.py` | new `--no_auto_crop` flag | `--auto_crop` is declared with `action="store_true", default=True`, so face detection could never be disabled |
| `inference.py` | `[FALLBACK]` log line | when no face is detected FaceLift silently switches to a fallback; the line makes it visible in the log |

### External assets (downloaded automatically, not redistributed)

| Asset | Source |
|---|---|
| FaceLift weights (multi-view diffusion + GS-LRM) | HuggingFace [`wlyu/OpenFaceLift`](https://huggingface.co/wlyu/OpenFaceLift), downloaded on the first run into `FaceLift/checkpoints/` — Adobe Research License (non-commercial research) |
| VGG19 weights (548 MB) | downloaded by FaceLift on the first run |
| rembg U²-Net model (`u2net.onnx`, 176 MB) | downloaded by rembg on the first run |
| MTCNN weights | included in the `facenet-pytorch` package |

---

## 4. Photographs and preprocessing

### Photographs (originals submitted to ORTUS)

Both photos were taken in the same session (22 s apart), indoors, against a plain light wall.

| | `frontal.JPG` (IMG_6132) | `profile.JPG` (IMG_6141) |
|---|---|---|
| Pose | looking at the camera, head upright | head turned ≈ 90°, nose, lips and chin visible |
| Camera | iPhone 12 Pro **front camera** (2.71 mm f/2.2), slight zoom, 2316×3088 JPEG, no filter | same |
| Distance | ≈ 1 m, camera at eye level | same position, only the subject turned |
| Lighting | ceiling light | same |
| Expression | neutral, mouth closed, nothing covering the face | same |

### Preprocessing (applied to copies; logged in `logs/preprocessing_*.json`)

1. **EXIF orientation applied to the pixels.** The iPhone stores the image rotated (3088×2316) with EXIF
   orientation 5. FaceLift reads raw pixels and would otherwise see a sideways head.
2. **Mirror correction (horizontal flip).** The iPhone setting *Settings → Camera → Mirror Front Camera* was ON
   (checked on the phone), so the saved photo is a mirror image of my face. It is flipped back so the 3D model is
   not mirrored.
3. Conversion to 8-bit RGB, saved as lossless PNG (2316×3088).

No cropping, resizing, retouching or colour correction. FaceLift then applies its own preprocessing
(background removal, face detection, crop/scale to 512×512); the image actually given to the network is saved as
`input.png`.

---

## 5. How to reproduce

Open `FaceLift_Colab.ipynb` in Google Colab, select a **T4 GPU** runtime and run the cells in order
(upload `frontal.JPG` and `profile.JPG` when asked). Main steps and commands:

```bash
# isolated Python 3.12 environment + PyTorch 2.4.0
uv venv /content/fl312 --python 3.12 --seed
uv pip install --python /content/fl312/bin/python torch==2.4.0 torchvision==0.19.0
uv pip install --python /content/fl312/bin/python -r requirements-facelift.txt
uv pip install --python /content/fl312/bin/python --no-deps facenet-pytorch==2.6.0

# CUDA 12.4 compiler (cuda_nvcc 12.4.131, cuda_cudart 12.4.127, cuda_cccl 12.4.127) -> /content/cuda-12.4
# rasterizer: clone graphdeco-inria/diff-gaussian-rasterization (--recursive), add #include <cstdint>, then
CUDA_HOME=/content/cuda-12.4 TORCH_CUDA_ARCH_LIST=7.5 \
  uv pip install --python /content/fl312/bin/python --no-build-isolation /content/dgr

# FaceLift at the pinned commit + my changes (notebook cell "apply the 3 changes")
git clone https://github.com/weijielyu/FaceLift && git -C FaceLift checkout 0a9420c1480db1e22daa6dee192b76a013295992

# reconstructions (FaceLift default settings), one input folder per photo
cd /content/FaceLift
/content/fl312/bin/python inference.py -i /content/data/processed/frontal -o /content/outputs/frontal   --seed 4 --step_2D 50 --guidance_scale_2D 3.0
/content/fl312/bin/python inference.py -i /content/data/processed/profile -o /content/outputs/profile_A --seed 4 --step_2D 50 --guidance_scale_2D 3.0

# detection check and screenshots
/content/fl312/bin/python scripts/check_detection.py /content/data/processed/profile/profile.png profile
/content/fl312/bin/python scripts/extract_views.py /content/outputs/frontal/frontal/turntable.mp4 "Input: frontal.jpg" results/frontal
```

### Output locations

| Path | Content |
|---|---|
| `outputs/<run>/<name>/gaussians.ply` | native 3D Gaussian output (Google Drive) |
| `outputs/<run>/<name>/turntable.mp4` | 150 renders, 360° around the vertical axis (Google Drive) |
| `results/<run>/input.png` | the 512×512 image the network received |
| `results/<run>/multiview.png` | the views generated by the diffusion model |
| `results/<run>/output.png` | renders of the 3D Gaussians at the generation cameras |
| `results/<run>/views_grid.png`, `view_az*.png`, `turntable.gif` | labelled screenshots |
| `results/detection/`, `results/check/` | detection evidence, independent check |

---

## 6. Results

### 6.1 Input `frontal.jpg` — successful reconstruction

Face detected (MTCNN p = 1.0), no fallback, exit code 0.

Views generated by the diffusion model and renders of the 3D Gaussians:

![frontal multiview](results/frontal/multiview.png)
![frontal output](results/frontal/output.png)

Renders from the turntable (0° = front; azimuth measured from the first frame, elevation 0):

![frontal views](results/frontal/views_grid.png)

![frontal turntable](results/frontal/turntable.gif)

### 6.2 Input `profile.jpg` — runs, but invalid reconstruction

Face detected (MTCNN p = 0.9999), no fallback, exit code 0 (`logs/run_profile_A.log`).
The model treats the profile as the front view (first generated view = my profile):

![profile detection](results/detection/profile_detection.png)
![profile multiview](results/profile_A/multiview.png)
![profile views](results/profile_A/views_grid.png)

### 6.3 Independent check

![predicted vs real](results/check/predicted_vs_real.png)

---

## 7. Analysis

### 7.1 Result from `frontal.jpg` (successful reconstruction)

**Preserved.** The front and three-quarter views (0°, ±46°) resemble me: eye shape and spacing, nose width, lip
shape, skin tone, hairline, curly hair texture and the hoodie, which are directly visible in the input. In the
predicted profile, lip and chin projection are close to my real profile.

**Differences and likely causes** (compared with my real profile photo):
- **Nose** shorter and less projecting than in reality: depth cannot be observed in a frontal photo, so it comes
  from the model's prior (trained on synthetic heads).
- **Beard and sideburns** missing on the jaw and sides: seen edge-on and with low contrast (dark beard, ceiling
  light) in the frontal photo.
- **Head shape and hair**: rounder head, less pronounced back of the skull/nape, hair lower and rounder than mine.
  The back of the head is never visible in the input.
- **Viewpoint**: the predicted −91° view is not a true profile (part of the other side of the face is visible),
  because the model's front direction is not exactly aligned with my real head pose.
- **Lighting**: the ceiling-light highlight on my nose is baked into the texture (bright orange nose tip).
- **Rendering defects**: blur, white halos around curly hair (imperfect background removal), semi-transparent
  floaters behind the shoulders and at the bottom (180° view).

**Predicted regions**: face depth (nose, lips, chin projection), sides of the head, ears, jaw-side beard and
sideburns, back and top of the skull, back of the hair, neck.

### 7.2 Result from `profile.jpg` (runs, but invalid reconstruction)

**What happened.** The face was detected (p = 0.9999 > 0.8) and the run ended without error. My initial hypothesis
(detection failure) was wrong. However, FaceLift always assumes that the input is the **front view**: the first
generated view is my profile and the whole head is built around a frame rotated by ~90°. The input was also
off-centre, because FaceLift aligns the detected box (front half of the face only) like a frontal face.

**Preserved.** Only the observed side: the profile and near-profile views (nose shape, lips, chin, beard, ear).

**Differences.** The predicted front face is not mine (wider, flatter nose, invented light eye colour, wider and
asymmetric face), and the hair shows an invented hairstyle (twists at the back, a shaved line). Even the 0° render
is not my input photo: a profile close to my photo only appears around −46°.

**Predicted regions**: the other half of the face, frontal width of the face and nose, eyes and their colour, other
ear, back of the head and hair.

**Conclusion.** Not a technical crash but a *semantic failure*: the input violates the method's assumption of a
frontal view. It is reported as a failed reconstruction, not as a valid profile model.

### 7.3 Comparison and accuracy

- **Frontal vs profile**: each input only constrains the side it shows. The frontal input gives a good face but a
  wrong profile; the profile input gives a good profile but a wrong face. The beard, visible only in `profile.jpg`,
  appears on the face predicted from it but not on the profile predicted from `frontal.jpg`.
- **Plausibility ≠ accuracy**: a realistic render and a smooth rotation only show that the 3D Gaussians are
  consistent with the views *generated* by the diffusion model, not that they match my real head. The output has
  no metric scale, so no millimetres are reported. The comparison in 6.3 is visual and approximate (profile not
  exactly at 90°, different crop and lighting).
- **Proposed independent check**: scan my head with the iPhone 12 Pro depth sensor (TrueDepth/LiDAR) to obtain a
  metric reference mesh, align the reconstruction to it (scale + ICP), and measure surface distances on the
  predicted regions (nose projection, chin, back of the head).

### Known limitations
- The profile reconstruction is invalid (input assumption violated); combining both photos was not attempted
  (optional in the assignment).
- Results depend on the diffusion seed (`--seed 4`); another seed gives other invented details.
- The output is 3D Gaussians, not a mesh (no conversion, not required).

---

## 8. References and AI assistance

- W. Lyu, Y. Zhou, M.-H. Yang, Z. Shu. *FaceLift: Learning Generalizable Single Image 3D Face Reconstruction from
  Synthetic Heads.* ICCV 2025. <https://github.com/weijielyu/FaceLift> (code Apache-2.0, weights Adobe Research License).
- graphdeco-inria, diff-gaussian-rasterization: <https://github.com/graphdeco-inria/diff-gaussian-rasterization>
- rembg: <https://github.com/danielgatis/rembg> · facenet-pytorch (MTCNN): <https://github.com/timesler/facenet-pytorch>
- NVIDIA CUDA redistributables: <https://developer.download.nvidia.com/compute/cuda/redist/>
- **AI assistance:** Claude (Anthropic) was used as a step-by-step tutor: comparing the three methods, diagnosing the
  installation problems (Python 3.13, CUDA 13, T4 FlashAttention, gcc 13), explaining FaceLift's code, writing the
  helper scripts and helping with the documentation. I took the photographs, ran every notebook cell, made the
  observations used in the analysis, and reviewed and validated all the content.
