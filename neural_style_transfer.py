"""
Neural Style Transfer
=====================
NAME: MOHIT KUMAR RAJAK

INTERNSHIP DOMAIN: ARTIFICAL INTELLIGENCE

INTERNSHIP DURATION : 25 MAY 2026 - 22 JUNE 2026

INTERNSHIP ID: CITS346

ORGANIZATION: CODTECH IT SOLUTION PVT.LTD.

MENTOR NAME: NEELA SANTHOSH KUMAR

EMAIL: mohitrajak894@gmail.com

Description:
    Implements Neural Style Transfer using VGG19 to apply artistic styles
    to photographs. Takes a content image and a style image as input and
    produces a stylized output image.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import matplotlib.pyplot as plt
import copy
import os

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

IMAGE_SIZE = 512 if torch.cuda.is_available() else 256  # Use smaller size on CPU

# Style and content weights
CONTENT_WEIGHT = 1      # alpha
STYLE_WEIGHT   = 1e6    # beta

# Layers used for content and style
CONTENT_LAYERS = ["conv_4"]
STYLE_LAYERS   = ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]

# Number of optimization steps
NUM_STEPS = 300


# ─────────────────────────────────────────────
# IMAGE UTILITIES
# ─────────────────────────────────────────────

def load_image(image_path, size=IMAGE_SIZE):
    """Load an image and convert to a normalised tensor."""
    loader = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    image = loader(image).unsqueeze(0)   # add batch dimension
    return image.to(DEVICE, torch.float)


def tensor_to_image(tensor):
    """Convert a normalised tensor back to a PIL Image."""
    image = tensor.clone().detach().cpu().squeeze(0)
    # Reverse normalisation
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image * std + mean
    image = image.clamp(0, 1)
    return transforms.ToPILImage()(image)


def show_images(content, style, output, save_path="output.png"):
    """Display content, style and generated images side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["Content Image", "Style Image", "Generated Image"]
    images = [tensor_to_image(content),
              tensor_to_image(style),
              tensor_to_image(output)]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Result saved to: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# LOSS MODULES
# ─────────────────────────────────────────────

class ContentLoss(nn.Module):
    """Calculates MSE loss between the current feature map and target."""

    def __init__(self, target):
        super().__init__()
        self.target = target.detach()
        self.loss   = torch.tensor(0.0)

    def forward(self, x):
        self.loss = nn.functional.mse_loss(x, self.target)
        return x


def gram_matrix(tensor):
    """Compute the Gram matrix (style representation)."""
    b, c, h, w = tensor.size()
    features = tensor.view(b * c, h * w)
    G = torch.mm(features, features.t())
    return G.div(b * c * h * w)


class StyleLoss(nn.Module):
    """Calculates MSE loss between Gram matrices."""

    def __init__(self, target_feature):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()
        self.loss   = torch.tensor(0.0)

    def forward(self, x):
        G = gram_matrix(x)
        self.loss = nn.functional.mse_loss(G, self.target)
        return x


class Normalization(nn.Module):
    """Normalise an image tensor to VGG's expected input range."""

    def __init__(self):
        super().__init__()
        mean = torch.tensor([0.485, 0.456, 0.406]).to(DEVICE).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).to(DEVICE).view(3, 1, 1)
        self.mean = mean
        self.std  = std

    def forward(self, img):
        return (img - self.mean) / self.std


# ─────────────────────────────────────────────
# MODEL BUILDER
# ─────────────────────────────────────────────

def build_model(cnn, content_img, style_img,
                content_layers=CONTENT_LAYERS,
                style_layers=STYLE_LAYERS):
    """
    Construct a sequential model with ContentLoss and StyleLoss modules
    inserted after the relevant VGG19 conv layers.
    """
    cnn = copy.deepcopy(cnn)
    model = nn.Sequential(Normalization())

    content_losses = []
    style_losses   = []

    conv_index = 0
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            conv_index += 1
            name = f"conv_{conv_index}"
        elif isinstance(layer, nn.ReLU):
            name  = f"relu_{conv_index}"
            layer = nn.ReLU(inplace=False)   # avoid in-place issues
        elif isinstance(layer, nn.MaxPool2d):
            name = f"pool_{conv_index}"
        elif isinstance(layer, nn.BatchNorm2d):
            name = f"bn_{conv_index}"
        else:
            continue

        model.add_module(name, layer)

        if name in content_layers:
            target  = model(content_img).detach()
            cl      = ContentLoss(target)
            model.add_module(f"content_loss_{conv_index}", cl)
            content_losses.append(cl)

        if name in style_layers:
            target  = model(style_img).detach()
            sl      = StyleLoss(target)
            model.add_module(f"style_loss_{conv_index}", sl)
            style_losses.append(sl)

    # Trim layers after the last loss module
    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], (ContentLoss, StyleLoss)):
            break
    model = model[:i + 1]

    return model, content_losses, style_losses


# ─────────────────────────────────────────────
# OPTIMISATION LOOP
# ─────────────────────────────────────────────

def run_style_transfer(content_img, style_img,
                       num_steps=NUM_STEPS,
                       content_weight=CONTENT_WEIGHT,
                       style_weight=STYLE_WEIGHT):
    """
    Run the Neural Style Transfer optimisation.
    Returns the stylised image tensor.
    """
    print("Loading VGG19 …")
    vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(DEVICE).eval()

    model, content_losses, style_losses = build_model(vgg, content_img, style_img)

    # Start from the content image
    input_img = content_img.clone()
    input_img.requires_grad_(True)

    optimizer = optim.LBFGS([input_img])

    print(f"Starting optimisation for {num_steps} steps …\n")
    step = [0]

    while step[0] < num_steps:

        def closure():
            with torch.no_grad():
                input_img.clamp_(0, 1)

            optimizer.zero_grad()
            model(input_img)

            c_loss = sum(cl.loss for cl in content_losses)
            s_loss = sum(sl.loss for sl in style_losses)

            total_loss = content_weight * c_loss + style_weight * s_loss
            total_loss.backward()

            step[0] += 1
            if step[0] % 50 == 0:
                print(f"  Step {step[0]:>3}/{num_steps}  "
                      f"Content Loss: {c_loss.item():.4f}  "
                      f"Style Loss:   {s_loss.item():.4f}")

            return total_loss

        optimizer.step(closure)

    with torch.no_grad():
        input_img.clamp_(0, 1)

    print("\nOptimisation complete!")
    return input_img


# ─────────────────────────────────────────────
# DEMO WITH SYNTHETIC IMAGES
# ─────────────────────────────────────────────

def create_demo_images():
    """
    Create simple synthetic images for demonstration when no real
    images are available.
    """
    import numpy as np

    # Content image: blue sky gradient with a green landscape
    content_arr = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(256):
        content_arr[:128, i] = [135 - i // 4, 180 - i // 4, 230]   # sky
        content_arr[128:, i] = [34 + i // 8, 139 - i // 8, 34]     # grass

    # Style image: orange-red swirls (impressionist feel)
    style_arr = np.zeros((256, 256, 3), dtype=np.uint8)
    for y in range(256):
        for x in range(256):
            r = int(200 + 55 * np.sin(x / 20.0))
            g = int(100 + 50 * np.cos(y / 15.0))
            b = int(30  + 30 * np.sin((x + y) / 25.0))
            style_arr[y, x] = [min(r, 255), min(g, 255), min(b, 255)]

    content_img = Image.fromarray(content_arr)
    style_img   = Image.fromarray(style_arr)

    content_img.save("demo_content.jpg")
    style_img.save("demo_style.jpg")
    print("Demo images saved: demo_content.jpg, demo_style.jpg")
    return "demo_content.jpg", "demo_style.jpg"


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    # ── Use your own images here ──────────────────────────────────────────
    # content_path = "your_photo.jpg"
    # style_path   = "your_style.jpg"
    # ─────────────────────────────────────────────────────────────────────

    # Demo mode: generate synthetic images
    print("=" * 55)
    print("  CodTech Internship – Task 3: Neural Style Transfer")
    print("=" * 55)

    content_path, style_path = create_demo_images()

    content_img = load_image(content_path)
    style_img   = load_image(style_path)

    output = run_style_transfer(
        content_img, style_img,
        num_steps=NUM_STEPS,
        content_weight=CONTENT_WEIGHT,
        style_weight=STYLE_WEIGHT,
    )

    show_images(content_img, style_img, output, save_path="styled_output.png")
    print("\nDone! Files created:")
    print("  • demo_content.jpg   – content (input) image")
    print("  • demo_style.jpg     – style (reference) image")
    print("  • styled_output.png  – final stylised image")


if __name__ == "__main__":
    main()
