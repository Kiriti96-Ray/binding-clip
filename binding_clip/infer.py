"""Score two or more CLEVR-style captions for an image."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from .data import encode_caption, image_array
from .model import load_model


@torch.inference_mode()
def rank_captions(model, image, captions):
    device = next(model.parameters()).device
    pixels = torch.from_numpy(image_array(image, model.config.resolution)).unsqueeze(0).to(device)
    text = torch.tensor([encode_caption(caption) for caption in captions], device=device).unsqueeze(0)
    scores, affinities = model(pixels, text)
    rows = []
    for index, (caption, score) in enumerate(zip(captions, scores[0].tolist())):
        row = {"caption": caption, "score": score}
        if affinities is not None:
            points = model.coordinates[affinities[0, index].argmax(dim=-1)]
            row["phrase_centers_xy"] = points.tolist()
        rows.append(row)
    return sorted(rows, key=lambda row: row["score"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--hub")
    parser.add_argument("--subfolder")
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("image", type=Path)
    parser.add_argument("captions", nargs="+")
    args = parser.parse_args()
    if len(args.captions) < 2:
        parser.error("provide at least two captions")
    if args.hub:
        from huggingface_hub import snapshot_download

        subfolder = args.subfolder or "factorized"
        root = snapshot_download(
            args.hub,
            revision=args.revision,
            allow_patterns=[f"{subfolder}/config.json", f"{subfolder}/model.safetensors"],
        )
        checkpoint = Path(root) / subfolder
    else:
        checkpoint = args.checkpoint
    model = load_model(checkpoint, args.device)
    with Image.open(args.image) as image:
        print(json.dumps(rank_captions(model, image, args.captions), indent=2))


if __name__ == "__main__":
    main()
