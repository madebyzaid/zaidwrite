"""Check whether fine-tuning fits on the GPU. Saves nothing.

Run from inside the DiffusionPen folder:
    python ~/zaidwrite/memtest.py ~/zaidwrite/data/my_words
"""
import copy
import sys
import time
from pathlib import Path

from sample_mine import DEVICE, load_models, prepare, to_tensor  # sets up imports

import torch

WORDS = ["quickly", "jumping", "bottle", "forgot", "shadow"]  # files 1_..5_
STEPS = 10
BATCH_SIZES = [1, 4, 8, 16]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    files = sorted(Path(sys.argv[1]).expanduser().glob("*.png"))
    if len(files) != 5:
        sys.exit(f"need exactly 5 PNG word images, found {len(files)}")

    total = torch.cuda.get_device_properties(0).total_memory
    # fail loudly instead of silently spilling into normal RAM
    torch.cuda.set_per_process_memory_fraction(0.95)

    tokenizer, unet, style, vae, scheduler = load_models()
    images = torch.stack([to_tensor(prepare(f)) for f in files]).to(DEVICE)
    with torch.no_grad():
        latents = vae.encode(images).latent_dist.sample() * 0.18215
        vectors = style(images)  # 5 x 1280

    unet.train()
    unet.module.text_encoder.requires_grad_(False)  # only the image generator learns
    unet.module.text_encoder.eval()
    ema = copy.deepcopy(unet).eval().requires_grad_(False)  # training keeps a copy
    params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5)
    print(f"GPU memory: {total / 2**30:.2f} GB")

    for batch in BATCH_SIZES:
        pick = [i % 5 for i in range(batch)]
        try:
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            for _ in range(STEPS):
                clean = latents[pick]
                noise = torch.randn_like(clean)
                t = torch.randint(0, 1000, (batch,), device=DEVICE)
                noisy = scheduler.add_noise(clean, noise, t)
                text = tokenizer([WORDS[i] for i in pick], padding="max_length",
                                 truncation=True, max_length=40,
                                 return_tensors="pt").to(DEVICE)
                label = torch.zeros(batch, dtype=torch.long, device=DEVICE)
                style_vectors = vectors.repeat(batch, 1)  # 5 per image
                guess = unet(noisy, t, text, label, style_extractor=style_vectors)
                loss = torch.nn.functional.mse_loss(guess, noise)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    for old, new in zip(ema.parameters(), unet.parameters()):
                        old.lerp_(new, 0.005)
            peak = torch.cuda.max_memory_reserved() / 2**30
            print(f"batch {batch:2d}: fits, peak {peak:.2f} GB, "
                  f"{(time.time() - start) / STEPS:.2f} s/step, loss {loss.item():.3f}")
        except torch.cuda.OutOfMemoryError:
            print(f"batch {batch:2d}: out of memory")
            break


if __name__ == "__main__":
    main()
