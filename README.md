# BindingCLIP

BindingCLIP is a compact model that ranks descriptions of objects and their spatial relationships in CLEVR images. It tests whether explicitly scoring ordered pairs of image regions improves caption ranking, especially when familiar colors and shapes appear in new combinations. The approach adapts the region-to-phrase motivation of PowerCLIP to a supervised, two-object setting. [PowerCLIP, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Kawamura_PowerCLIP_Powerset_Alignment_for_Contrastive_Pre-Training_CVPR_2026_paper.pdf)

![A CLEVR validation scene with several colored geometric objects](examples/cogent-valB.png)

The sample caption is **a brown cylinder left of a purple cube**. The two alternatives swap the colors or replace “left” with “right.” The CLI returns a relative score and, for grounded variants, the predicted image-plane center of each phrase. [Sample captions](examples/captions.json) · [Factorized ranking](examples/factorized-ranking.json) · [Learned-pair ranking](examples/learned-pair-ranking.json)

## Architecture

The first three variants share a convolutional stem, four-layer visual transformer, and caption encoder. The factorized variant also uses a four-layer visual transformer and adds a separate RGB branch.

| Variant | Caption scoring |
| --- | --- |
| Global | Cosine similarity between pooled image features and the whole caption |
| Unary | Global score plus independent patch-to-phrase matching for each object |
| Learned pair | Global score plus joint scoring over ordered pairs of distinct patches, using phrase matches and learned relative geometry |
| Factorized pair | RGB color and grayscale shape evidence are scored separately. Candidate pairs must satisfy the left/right relation in image coordinates. |

The grounded models pool local stem features and contextual transformer features onto a common grid. At training time, CLEVR object centers supervise the phrase heatmaps with soft targets. At inference time, the model only needs the image and candidate captions. The pair branch learns from signed region offsets and the relation token, with a smooth aggregation across possible patch pairs.

All variants train from random initialization using the same per-image ranking objective. The factorized model also learns color and shape labels locally at the annotated object centers. Each training comparison contains one verified true caption, one color swap, and one left/right flip. The unary-to-pair comparison keeps the grounding objective fixed and changes how the region evidence is combined.

## Run inference

Use Python 3.11 or newer. The published checkpoint is a Safetensors file with a small JSON configuration.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m binding_clip.infer --hub Kiriti-Ray/binding-clip --revision v0.1.0 \
  examples/cogent-valB.png \
  'a brown cylinder left of a purple cube' \
  'a purple cylinder left of a brown cube' \
  'a brown cylinder right of a purple cube'
```

The default Hub checkpoint is the factorized model. Use `--subfolder global`, `--subfolder unary`, or `--subfolder pair` to compare variants. Use `--checkpoint PATH` for a local checkpoint directory. The caption form is `[a] COLOR SHAPE left/right of [a] COLOR SHAPE`. Coordinates are normalized from the top-left corner. Scores are meaningful for comparing captions against the same image.

## Reproduce training

```sh
python -m binding_clip.download data/cogent --train-images 6000 --validation-images 1000
python -m binding_clip.train data/cogent runs/v0.1 --device auto --epochs 12 \
  --batch-size 48 --evaluate-val-b
python -m binding_clip.evaluate data/cogent runs/v0.1 --split valB --device auto
python -m binding_clip.download data/cogent-confirmation --train-images 0 \
  --validation-images 1000 --validation-offset 1000
python -m binding_clip.evaluate data/cogent-confirmation runs/v0.1 --split valB --device auto
python -m unittest discover -s tests -v
```

The downloader retrieves prefixes in the order stored in the official ZIP. The first slice downloads about 1.6 GB, and the confirmation slice downloads about 0.4 GB. The downloader keeps both the byte-range cache and the extracted files. An already extracted official archive works too. In that case, use the filenames in [the release manifests](reports/manifests) to reproduce this subset. The training command uses Metal when available on a Mac. The release run used PyTorch 2.13.0, Python 3.14.6, and seed 42 on an M5 Max.

## Evaluation

| Variant | Parameters | Condition A | Condition B | Disjoint condition B |
| --- | ---: | ---: | ---: | ---: |
| Global | 1,026,689 | 39.5% | 13.5% | 14.5% |
| Unary | 1,067,905 | 41.2% | 15.8% | 17.3% |
| Learned pair | 1,082,529 | 93.9% | 39.9% | 40.5% |
| Factorized pair | 977,451 | 88.8% | 86.2% | 86.1% |

On the disjoint condition B set, the factorized model improved joint accuracy by **45.5 percentage points** over the learned-pair model (95% paired scene-bootstrap interval +43.5 to +47.8). Joint accuracy on condition A decreased by 5.1 points. The factorized model reached 87.7% on color swaps and 94.4% on spatial flips on the disjoint set.

Models are selected by joint accuracy on condition A. The selected checkpoints then score condition B, where the cube and cylinder color palettes are swapped. Results from the first condition B slice motivated the factorized design. The disjoint slice contains the next 1,000 archive entries and was scored after all checkpoints were fixed. Joint accuracy requires the true caption to beat both alternatives. The reports include image-clustered bootstrap intervals and paired model differences, since several caption comparisons can come from one image. The cross-shape subset avoids cases where a color swap and a spatial flip describe the same alternative scene relationship.

The full per-variant training histories and split metrics are in [reports](reports). Each checkpoint is a research model for synthetic CLEVR scenes and a fixed caption vocabulary. Results reflect a single training seed and a subset of the official splits.

## Downloads

All four weights and configs are available on the Model Hub and as a single GitHub release archive. [Hugging Face](https://huggingface.co/Kiriti-Ray/binding-clip) · [GitHub release](https://github.com/Kiriti96-Ray/binding-clip/releases/tag/v0.1.0)

## Data and attribution

CLEVR and CLEVR-CoGenT are by Justin Johnson, Bharath Hariharan, Laurens van der Maaten, Li Fei-Fei, C. Lawrence Zitnick, and Ross Girshick. The example image is the unmodified `CLEVR_valB_013012.png`. The generated captions describe left/right order in the image plane. [CLEVR project and download](https://cs.stanford.edu/people/jcjohns/clevr/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
