# 🎨 Neural Style Transfer — CodTech AI Internship Task 3

<p align="center">
  <img src="styled_output.png" alt="Neural Style Transfer Output" width="700"/>
</p>

---

## 📌 Task Overview

**NAME:** MOHIT KUMAR RAJAK

**INTERNSHIP DOMAIN:** ARTIFICAL INTELLIGENCE

**INTERNSHIP DURATION :** 25 MAY 2026 - 22 JUNE 2026

**INTERNSHIP ID:** CITS346

**ORGANIZATION:** CODTECH IT SOLUTION PVT.LTD.

**MENTOR NAME:** NEELA SANTHOSH KUMAR

**EMAIL:** mohitrajak894@gmail.com



---

## 📖 Description

This project implements **Neural Style Transfer (NST)** — a deep learning technique that blends the **content** of one image with the **artistic style** of another using a pre-trained **VGG19** convolutional neural network.

The algorithm was introduced by Gatys et al. in the paper:
> *"A Neural Algorithm of Artistic Style"* — Leon A. Gatys, Alexander S. Ecker, Matthias Bethge (2015)

---

## 🧠 How It Works

```
Content Image  ──┐
                 ├──► VGG19 Feature Extraction ──► Optimisation Loop ──► Stylised Image
Style Image    ──┘         (Content Loss + Style Loss minimised via L-BFGS)
```

1. **Content Loss** — Measures how different the generated image is from the content image at a deep layer (`conv_4`).
2. **Style Loss** — Measures how different the **Gram matrices** of the generated image are from those of the style image across 5 layers.
3. **Optimisation** — The generated image (initialised from the content image) is iteratively updated to minimise the weighted sum of both losses.

---

## 📁 Project Structure

```
Task-3-Neural-Style-Transfer/
│
├── neural_style_transfer.py   # Main Python script
├── README.md                  # This file
├── demo_content.jpg           # Auto-generated content image (demo)
├── demo_style.jpg             # Auto-generated style image (demo)
└── styled_output.png          # Final stylised output image
```

---

## 🛠️ Technologies Used

| Library | Purpose |
|---------|---------|
| `PyTorch` | Deep learning framework |
| `torchvision` | Pre-trained VGG19 model |
| `Pillow (PIL)` | Image loading and saving |
| `matplotlib` | Visualisation |
| `NumPy` | Array operations for demo images |

---

## 🚀 Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/CodTech-AI-Internship.git
cd CodTech-AI-Internship/Task-3-Neural-Style-Transfer
```

### 2. Install dependencies
```bash
pip install torch torchvision pillow matplotlib numpy
```

> **GPU (recommended):** If you have an NVIDIA GPU, install the CUDA version of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

### 3. Run the script
```bash
python neural_style_transfer.py
```

---

## 🖼️ Using Your Own Images

To apply style transfer to your own images, open `neural_style_transfer.py` and update the paths in the `main()` function:

```python
# Replace these lines in main():
content_path = "your_photo.jpg"     # Path to your content/photo image
style_path   = "your_style.jpg"     # Path to your artistic style image
```

Then run:
```bash
python neural_style_transfer.py
```

The stylised result will be saved as `styled_output.png`.

---

## ⚙️ Key Parameters

You can tune these constants at the top of the script:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `IMAGE_SIZE` | 512 (GPU) / 256 (CPU) | Resolution of images during processing |
| `CONTENT_WEIGHT` | `1` | How much to preserve content structure |
| `STYLE_WEIGHT` | `1e6` | How strongly to apply artistic style |
| `NUM_STEPS` | `300` | Number of optimisation iterations |

---

## 📊 Output

The script produces a side-by-side comparison plot and saves:
- `styled_output.png` — the final stylised image
- `demo_content.jpg` — the content image used
- `demo_style.jpg` — the style image used

---

## 📚 References

- Gatys, L. A., Ecker, A. S., & Bethge, M. (2015). [A Neural Algorithm of Artistic Style](https://arxiv.org/abs/1508.06576).
- [PyTorch Neural Style Transfer Tutorial](https://pytorch.org/tutorials/advanced/neural_style_tutorial.html)
- [VGG19 Architecture — Simonyan & Zisserman (2014)](https://arxiv.org/abs/1409.1556)

---

## 🏢 Internship Details

This task was completed as part of the **Artificial Intelligence Virtual Internship** at  
**CodTech IT Solutions Pvt. Ltd.**

> *Completion Certificate will be issued on the Internship End Date.*
