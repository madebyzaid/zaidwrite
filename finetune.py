"""Fine-tune DiffusionPen's image generator on my handwriting.

Run from inside the DiffusionPen folder:
    python ~/zaidwrite/finetune.py ~/zaidwrite/data/my_data

The data folder holds word PNGs and labels.tsv (file, word, train/test).
Writes checkpoints and preview images to ./finetune_out/. The original
weights are never modified.
"""
import csv
import random
import sys
from pathlib import Path

from sample_mine import DEVICE, generate, load_models, prepare, to_tensor

import torch
import torchvision

STEPS = 6000
BATCH = 16
LR = 1e-5
EMA_DECAY = 0.995
EVERY = 500  # preview and checkpoint interval
FIXED_WORDS = ["hello", "student", "word", "world", "text"]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    random.seed(0)
    torch.manual_seed(0)
    data = Path(sys.argv[1]).expanduser()
    with open(data / "labels.tsv", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    words = [w for _, w, _ in rows]
    train = [i for i, r in enumerate(rows) if r[2] == "train"]
    test = [i for i, r in enumerate(rows) if r[2] == "test"]
    print(f"{len(train)} training words, {len(test)} held out")

    out = Path("finetune_out")
    out.mkdir(exist_ok=True)
    tokenizer, unet, style, vae, scheduler = load_models()
    images = torch.stack([to_tensor(prepare(data / r[0])) for r in rows])

    with torch.no_grad():  # these never change, so compute them once
        chunks = images.split(32)
        posts = [vae.encode(c.to(DEVICE)).latent_dist for c in chunks]
        mean = torch.cat([p.mean for p in posts])
        std = torch.cat([p.std for p in posts])
        vectors = torch.cat([style(c.to(DEVICE)) for c in chunks])

    def encode_text(ids):
        return tokenizer([words[i] for i in ids], padding="max_length", truncation=True,
                         max_length=40, return_tensors="pt").to(DEVICE)

    def style_of(ids):  # 5 other training words for each target word
        picks = [random.sample([j for j in train if j != i], 5) for i in ids]
        return vectors[torch.tensor(picks).flatten().to(DEVICE)]

    def loss_for(ids, noise, t, style_vectors):
        clean = (mean[ids] + std[ids] * torch.randn_like(std[ids])) * 0.18215
        noisy = scheduler.add_noise(clean, noise, t)
        label = torch.zeros(len(ids), dtype=torch.long, device=DEVICE)
        guess = unet(noisy, t, encode_text(ids), label, style_extractor=style_vectors)
        return torch.nn.functional.mse_loss(guess, noise)

    unet.module.text_encoder.requires_grad_(False)
    params = {n: p for n, p in unet.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=LR)
    ema = {n: p.detach().clone() for n, p in params.items()}

    # fixed inputs, so numbers and previews are comparable between checkpoints
    preview_style = vectors[random.sample([i for i in train if len(words[i]) > 3], 5)]
    preview_ids = random.sample(test, 5)
    check = torch.Generator().manual_seed(1)
    val = []
    for k in range(0, len(test), BATCH):
        ids = test[k:k + BATCH]
        val.append((ids,
                    torch.randn((len(ids), 4, 8, 32), generator=check).to(DEVICE),
                    torch.randint(0, 1000, (len(ids),), generator=check).to(DEVICE),
                    style_of(ids)))

    @torch.no_grad()
    def evaluate(step):
        """Held-out loss, preview image and checkpoint, all using the EMA weights."""
        backup = {n: p.detach().clone() for n, p in params.items()}
        for n, p in params.items():
            p.copy_(ema[n])
        unet.eval()
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(2)
            loss = sum(loss_for(*v).item() * len(v[0]) for v in val) / len(test)
            cells = []
            blank = torch.ones(3, 64, 256)
            for i, word in [(i, words[i]) for i in preview_ids] + [(None, w) for w in FIXED_WORDS]:
                real = blank if i is None else images[i] / 2 + 0.5
                cells += [real, generate(word, preview_style, tokenizer, unet, vae, scheduler)]
        torchvision.utils.save_image(cells, out / f"preview_{step:04d}.png", nrow=2,
                                     padding=2, pad_value=0)
        if step:
            torch.save({n: v.cpu() for n, v in ema.items()}, out / f"tuned_{step:04d}.pt")
        for n, p in params.items():
            p.copy_(backup[n])
        print(f"step {step:4d}: held-out loss {loss:.4f}", flush=True)

    evaluate(0)
    queue = []
    for step in range(1, STEPS + 1):
        if len(queue) < BATCH:
            queue += random.sample(train, len(train))
        ids, queue = queue[:BATCH], queue[BATCH:]
        unet.train()
        unet.module.text_encoder.eval()
        noise = torch.randn((BATCH, 4, 8, 32), device=DEVICE)
        t = torch.randint(0, 1000, (BATCH,), device=DEVICE)
        loss = loss_for(ids, noise, t, style_of(ids))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for n, p in params.items():
                ema[n].lerp_(p, 1 - EMA_DECAY)
        if step % 100 == 0:
            print(f"step {step:4d}: training loss {loss.item():.4f}", flush=True)
        if step % EVERY == 0:
            evaluate(step)


if __name__ == "__main__":
    main()
