"""Generate words in my handwriting with pretrained DiffusionPen (no training).

Run from inside the DiffusionPen folder:
    python ~/iwrite/sample_mine.py ~/iwrite/data/my_words [word ...]
"""
import os
import sys
from argparse import Namespace
from pathlib import Path

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
sys.path.insert(0, os.getcwd())  # DiffusionPen's modules

import torch
import torchvision
from diffusers import AutoencoderKL, DDIMScheduler
from PIL import Image, ImageOps
from torch.nn import DataParallel
from torchvision import transforms
from transformers import CanineModel, CanineTokenizer

from feature_extractor import ImageEncoder
from unet import UNetModel

DEVICE = "cuda:0"
UNET_WEIGHTS = "./diffusionpen_iam_model_path/models/ema_ckpt.pt"
STYLE_WEIGHTS = "./style_models/iam_style_diffusionpen.pth"
SD_PATH = "./stable-diffusion-v1-5"
DEFAULT_WORDS = ["hello", "student", "word", "world", "text"]

to_tensor = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
)


def prepare(path):
    """Word crop -> IAM-like 64x256 grayscale image, padded with white."""
    img = Image.open(path).convert("L").convert("RGB")
    scale = min(64 / img.height, 256 / img.width)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return ImageOps.pad(img, (256, 64), color="white")


def load_models():
    ids = [0]
    args = Namespace(interpolation=False, mix_rate=None, device=DEVICE)
    tokenizer = CanineTokenizer.from_pretrained("google/canine-c")
    text_encoder = DataParallel(CanineModel.from_pretrained("google/canine-c"), device_ids=ids).to(DEVICE)

    unet = UNetModel(
        image_size=(64, 256), in_channels=4, model_channels=320, out_channels=4,
        num_res_blocks=1, attention_resolutions=(1, 1), channel_mult=(1, 1),
        num_heads=4, num_classes=339, context_dim=320, vocab_size=79,
        text_encoder=text_encoder, args=args,
    )
    unet = DataParallel(unet, device_ids=ids).to(DEVICE)
    unet.load_state_dict(torch.load(UNET_WEIGHTS, map_location=DEVICE))
    if tuned := os.environ.get("TUNED"):  # fine-tuned weights on top of the originals
        result = unet.load_state_dict(torch.load(tuned, map_location=DEVICE), strict=False)
        assert not result.unexpected_keys, result.unexpected_keys
        print("using fine-tuned weights:", tuned)
    unet.eval()

    style = ImageEncoder(model_name="mobilenetv2_100", num_classes=0, pretrained=True)
    saved = torch.load(STYLE_WEIGHTS, map_location=DEVICE)
    own = style.state_dict()
    matched = {k: v for k, v in saved.items() if k in own and own[k].shape == v.shape}
    print(f"style encoder: loaded {len(matched)}/{len(own)} weights")
    own.update(matched)
    style.load_state_dict(own)
    style.to(DEVICE).eval()

    vae = AutoencoderKL.from_pretrained(SD_PATH, subfolder="vae").to(DEVICE).eval()
    scheduler = DDIMScheduler.from_pretrained(SD_PATH, subfolder="scheduler")
    return tokenizer, unet, style, vae, scheduler


@torch.no_grad()
def generate(word, style_vectors, tokenizer, unet, vae, scheduler):
    text = tokenizer(word, padding="max_length", truncation=True, max_length=40,
                     return_tensors="pt").to(DEVICE)
    label = torch.zeros(1, dtype=torch.long, device=DEVICE)  # unused with style images
    x = torch.randn((1, 4, 8, 32), device=DEVICE)  # start from noise
    scheduler.set_timesteps(50)
    for step in scheduler.timesteps:
        t = step.reshape(1).long().to(DEVICE)
        noise = unet(x, t, text, label, style_extractor=style_vectors)
        x = scheduler.step(noise, step, x).prev_sample
    image = vae.decode(x / 0.18215).sample
    return (image / 2 + 0.5).clamp(0, 1)[0].cpu()


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1]).expanduser()
    words = sys.argv[2:] or DEFAULT_WORDS
    files = sorted(folder.glob("*.png"))
    if len(files) != 5:
        sys.exit(f"need exactly 5 PNG word images in {folder}, found {len(files)}")

    tokenizer, unet, style, vae, scheduler = load_models()
    with torch.no_grad():
        style_vectors = style(torch.stack([to_tensor(prepare(f)) for f in files]).to(DEVICE))

    results = [generate(w, style_vectors, tokenizer, unet, vae, scheduler) for w in words]
    Path("image_samples").mkdir(exist_ok=True)
    out = Path("image_samples/mine.png")
    torchvision.utils.save_image(torch.stack(results), out, nrow=1)
    print("saved", out.resolve())


if __name__ == "__main__":
    main()
