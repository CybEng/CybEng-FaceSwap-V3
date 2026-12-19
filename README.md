# CybEng FaceSwap V.3 (Linux GPU)

**CybEng FaceSwap V.3** is a standalone, GPU-accelerated desktop application for single- and multi-face identity replacement and neural facial restoration on Linux. Built on a pure **ONNX Runtime** pipeline with zero PyTorch overhead, it ships as a self-contained bundle that runs completely offline without requiring Python, `uv`, Conda, or a system-wide NVIDIA CUDA Toolkit installation.

![CybEng FaceSwap V.3 Screenshot](CE_FS_V3.png)

---

## Key Features

- **Multi-Face Source & Target Selection:** Automatically detects all faces in both the Source (donor) and Target (canvas) images, rendering resolution-scaled bounding boxes (`Green` = unselected, `Red` = selected) with high-contrast number badges (`1`, `2`, `3`, ...).
- **One-to-Many Swapping:** Pick any donor face via compact radio buttons and replace one or multiple target faces simultaneously via checkboxes.
- **Zero-PyTorch CodeFormer Sharpening:** Optional GPU-accelerated `codeformer.onnx` restoration upscales swapped faces to `512×512` with smooth elliptical Gaussian feather-blending.
- **Real-Time Controls:** Adjust **Blend Strength** (`0%–100%`) for instantaneous live previewing between raw and enhanced output, or tune **Identity Fidelity (`w`)** (`0.00–1.00`) to re-run GPU sharpening on release.
- **Interactive Zoom & Pan:** Scroll the mouse wheel over the result canvas to zoom (`10%–500%`), click-and-drag to pan, and double-click (or click **Reset Zoom**) to fit to window.
- **100% Self-Contained Linux Bundle:** Bundles Python 3.14, ONNX Runtime GPU, OpenCV, NVIDIA cuDNN/CUDA runtime libraries, and pre-configured ONNX models in one offline package.

---

## Technical Pipeline

1. **Detection & Embeddings (`buffalo_l`):** Uses InsightFace (`RetinaFace` + `ArcFace`) via ONNX Runtime to detect facial bounding boxes, 5-point landmarks, and 512-D identity embeddings.
2. **Identity Transfer (`inswapper_128.onnx`):** Runs on `CUDAExecutionProvider` to synthesize and align the selected donor identity onto each checked target face.
3. **Neural Restoration (`codeformer.onnx`):** Crops each swapped face with margin padding, normalizes to `[-1, 1]`, runs FP32 GPU inference at `512×512`, and blends the restored face back onto the canvas using a Gaussian-blurred elliptical mask.

---

## System Requirements

- **OS:** 64-bit Ubuntu / Debian-based Linux (`x86_64`)
- **GPU:** NVIDIA GPU (GTX / RTX series) with proprietary NVIDIA Linux drivers installed (verify by running `nvidia-smi` in a terminal)
- **Dependencies:** None — no Python, `uv`, or CUDA Toolkit required on the host machine
---

## Download & Installation

1. Open the **Releases** section in the right sidebar of this GitHub repository (or navigate to `/releases` on this repository page) and download all **5 archive parts** into the same folder:
   - `CybEng_FaceSwap_V3_Linux_GPU.tar.gz.part_aa`
   - `CybEng_FaceSwap_V3_Linux_GPU.tar.gz.part_ab`
   - `CybEng_FaceSwap_V3_Linux_GPU.tar.gz.part_ac`
   - `CybEng_FaceSwap_V3_Linux_GPU.tar.gz.part_ad`
   - `CybEng_FaceSwap_V3_Linux_GPU.tar.gz.part_ae`
2. Open a terminal in the folder where you downloaded the 5 parts and join + extract them in a single command:
   ```bash
   cat CybEng_FaceSwap_V3_Linux_GPU.tar.gz.part_* | tar -xz
   ```
   *(After extraction succeeds, you can delete the 5 `.part_*` files to save disk space.)*
3. Enter the extracted `CE_FS_GUI_Ver3` directory and run the desktop integration script once:
   ```bash
   cd CE_FS_GUI_Ver3
   chmod +x install_CybEng_FaceSwap_Ve.sh
   ./install_CybEng_FaceSwap_Ve.sh
   ```
   This registers **CybEng FaceSwap V.3** in your desktop Applications menu (`~/.local/share/applications/`) and creates a symlink at `~/.local/bin/CE_FS_GUI_Ver3` so you can launch it from any terminal.
4. Alternatively, launch the binary directly from its folder at any time:
   ```bash
   ./CE_FS_GUI_Ver3
   ```

---

## Quick Usage Guide

1. **Verify Models:** `inswapper_128.onnx` and `codeformer.onnx` are included and auto-detected on startup.
2. **Load Images:** Click **Browse Source...** (or enter a file path) to load the donor face image, and **Browse Target...** to load the destination image.
3. **Select Faces:**
   - Under **1. Donor Face**, click the numbered radio button corresponding to the source face you want to copy.
   - Under **2. Target Faces to Replace**, check one or more numbered boxes for the faces you want to replace.
4. **Swap & Refine:**
   - Click **Swap Selected Faces** to run GPU inference.
   - Toggle **Enable CodeFormer Sharpening**, drag **Blend Strength** for real-time blending, or adjust **Identity Fidelity (`w`)** and release to re-sharpen.
   - Scroll to zoom and drag to pan on the **Swapped Result** panel.
5. **Save:** Click **Save Result As...** to export the final image as `.png` or `.jpg`.
---

## Third-Party Components, Copyright Notices & Live Upstream Links

All third-party copyrights, trademarks, patents, and intellectual property rights are strictly respected and remain the sole and exclusive property of their respective owners and contributors. The author of CybEng FaceSwap V.3 asserts **no ownership, authorship, or proprietary claim whatsoever** over any bundled third-party libraries, runtimes, or pre-trained neural network weights, which are redistributed unmodified solely in accordance with their respective upstream license terms:


| Component | Included Files / Binaries | Copyright & License | Project & Direct License Links |
| :--- | :--- | :--- | :--- |
| **NVIDIA CUDA & cuDNN Runtime** | `_internal/nvidia/*/lib/*.so*` (`libcudnn`, `libcublas`, `libcudart`, `libcufft`, etc.) | Copyright © NVIDIA Corporation. Redistributed in object-code form under the NVIDIA Software License Agreement & cuDNN Supplement. | [NVIDIA cuDNN](https://nvidia.com) · [NVIDIA cuDNN EULA](https://docs.nvidia.com/cudnn/reference/eula) |
| **ONNX Runtime (GPU)** | `_internal/onnxruntime/*` (`libonnxruntime*.so`) | Copyright © Microsoft Corporation. Licensed under the **MIT License**. | [ONNX Runtime](https://onnxruntime.ai/) · [ONNX Runtime MIT License](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| **InsightFace (`buffalo_l` & `inswapper_128`)** | `insightface_models/models/buffalo_l/*.onnx`, `inswapper_128.onnx`, `_internal/insightface/*` | Copyright © DeepInsight / InsightFace Contributors. Code licensed under the **MIT License**; pre-trained `buffalo_l` and `inswapper_128.onnx` weights are strictly for **non-commercial research and personal use only**. | [InsightFace Official](https://www.insightface.ai/) · [InsightFace Repo & Terms](https://github.com/deepinsight/insightface) |
| **CodeFormer** | `codeformer.onnx` | Copyright © 2022 S-Lab, Nanyang Technological University. Licensed under the **S-Lab License 1.0** (**non-commercial use only**). | [CodeFormer Repo](https://github.com/sczhou/CodeFormer) · [S-Lab License 1.0](https://github.com/sczhou/CodeFormer/blob/master/LICENSE) |
| **OpenCV (`opencv-python`)** | `_internal/cv2/*` | Copyright © OpenCV Team & Contributors. Licensed under the **Apache License 2.0**. | [OpenCV Official](https://opencv.org) · [OpenCV Apache 2.0 License](https://github.com) |
| **Pillow (PIL Fork)** | `_internal/PIL/*` | Copyright © 2010–2026 Jeffrey A. Clark and Contributors. Licensed under the **MIT-CMU License**. | [Pillow Docs](https://python-pillow.org) · [Pillow MIT-CMU License](https://github.com) |
| **NumPy & SciPy** | `_internal/numpy/*`, `_internal/scipy/*` | Copyright © NumPy & SciPy Developers. Licensed under the **BSD 3-Clause License**. | [NumPy License](https://numpy.org) · [SciPy License](https://scipy.org) |
| **Python 3.14 Runtime & Tcl/Tk** | `_internal/libpython3.14.so*`, `_internal/tcl*`, `_internal/tk*` | Copyright © 2001–2026 Python Software Foundation. Licensed under the **PSF License Agreement**. | [Python.org](https://python.org) · [PSF License Agreement](https://python.org) |




---

## Copyright, License & Limitation of Liability (CybEng FaceSwap V.3)

**Copyright © 2026 CybEng. All Rights Reserved.**

### Grant of License
The CybEng FaceSwap V.3 application executable, wrapper scripts, and accompanying documentation (collectively, the **"Software"**) are proprietary copyrighted works. Permission is hereby granted, free of charge, strictly for **personal, non-commercial, and lawful purposes only** (subject also to the non-commercial restrictions of the bundled InsightFace and CodeFormer model weights listed above). Any commercial exploitation, redistribution for profit, or use in connection with any unlawful, fraudulent, defamatory, non-consensual, or otherwise illegal activity is strictly prohibited and automatically terminates this license.

### Disclaimer of Warranties
THE SOFTWARE IS PROVIDED **"AS IS"**, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, ACCURACY, OR NON-INFRINGEMENT. THE AUTHOR MAKES NO REPRESENTATIONS REGARDING THE RELIABILITY, QUALITY, OR SUITABILITY OF ANY OUTPUT GENERATED BY THIS SOFTWARE.

### Limitation of Liability & Indemnification
IN NO EVENT SHALL THE AUTHOR OR COPYRIGHT HOLDER BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES, OR ANY CIVIL, CRIMINAL, OR REGULATORY LIABILITY ARISING OUT OF THE USE, MISUSE, OR INABILITY TO USE THIS SOFTWARE. **THE END USER ASSUMES SOLE AND EXCLUSIVE RESPONSIBILITY FOR ALL CONTENT GENERATED USING THIS SOFTWARE** AND AGREES TO INDEMNIFY AND HOLD HARMLESS THE AUTHOR FROM ANY CLAIMS, LOSSES, OR LEGAL PROCEEDINGS RESULTING FROM IMPROPER, UNETHICAL, OR ILLEGAL USE.
