# ZaidWrite

An AI model that generates handwritten text (images and PDFs) that looks like my own handwriting.

**Status:** early stage. Testing pretrained DiffusionPen; `sample_mine.py` generates words from 5 samples of my handwriting.

## Idea

- **A model of my own handwriting**, for my own use.
- **Word by word.** The model generates word images, then code arranges them into lines and pages.
- **DiffusionPen first.** Use the pretrained model with a few samples of my handwriting. WordStylist is the fallback if quality is poor.
- **Two styles.** Handwriting on paper and digital (pen tablet) handwriting are kept as separate datasets.

## Data (not included)

This repo contains no datasets, scans or model weights.

Training uses the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database), which is free for **non-commercial research use** after registration. If you use it, cite:

> U. Marti and H. Bunke. The IAM-database: an English sentence database for offline handwriting recognition. *International Journal on Document Analysis and Recognition*, 5:39-46, 2002.

Put the data in `data/`. That folder is git-ignored.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## License

No license has been chosen yet, so all rights are reserved by default.
