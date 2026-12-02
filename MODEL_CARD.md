---
license: mit
tags:
- image-text
- compositional-generalization
- caption-ranking
- clevr
library_name: pytorch
---

# BindingCLIP

BindingCLIP ranks short descriptions of two objects in synthetic CLEVR scenes. The released models were trained from scratch on a subset of CLEVR-CoGenT condition A on a MacBook Pro with an M5 Max GPU. The pair variant is a small-scale adaptation of PowerCLIP's region-to-phrase alignment idea, using an explicitly ordered region-pair branch for spatial relationships. [PowerCLIP paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Kawamura_PowerCLIP_Powerset_Alignment_for_Contrastive_Pre-Training_CVPR_2026_paper.pdf)

## Checkpoints

| Folder | Architecture |
| --- | --- |
| `factorized/` | Separate RGB color and grayscale shape scores with explicit left/right geometry |
| `pair/` | Grounded visual phrases plus a learned ordered-region relation score |
| `unary/` | Independently grounded visual phrases |
| `global/` | Pooled image and whole-caption scoring |

Each folder includes its Safetensors weights, model configuration, training history, and evaluation report. The default `factorized/` checkpoint takes images and captions and returns normalized object-center estimates for each phrase along with ranking scores. Its supported shapes, colors, and caption syntax are defined in the source repository.

## Usage

```sh
git clone --branch v0.1.0 https://github.com/Kiriti96-Ray/binding-clip.git
cd binding-clip
python -m pip install -e .
python -m binding_clip.infer --hub Kiriti-Ray/binding-clip --revision v0.1.0 \
  examples/cogent-valB.png \
  'a brown cylinder left of a purple cube' \
  'a purple cylinder left of a brown cube' \
  'a brown cylinder right of a purple cube'
```

Use the scores to rank candidates for the same image. These models are suited to controlled synthetic scenes and templated left/right captions. The release uses a single seed, a subset of the official dataset, and supervision from ground-truth object centers during training.

## Evaluation

| Variant | Parameters | Condition A | Condition B | Disjoint condition B |
| --- | ---: | ---: | ---: | ---: |
| Global | 1,026,689 | 39.5% | 13.5% | 14.5% |
| Unary | 1,067,905 | 41.2% | 15.8% | 17.3% |
| Learned pair | 1,082,529 | 93.9% | 39.9% | 40.5% |
| Factorized pair | 977,451 | 88.8% | 86.2% | 86.1% |

On the disjoint condition B set, the factorized model improved joint accuracy by **45.5 percentage points** over the learned-pair model (95% paired scene-bootstrap interval +43.5 to +47.8). Joint accuracy on condition A decreased by 5.1 points. The factorized model reached 87.7% on color swaps and 94.4% on spatial flips on the disjoint set.

Joint accuracy requires the true caption to beat both a color swap and a left/right flip. Training and checkpoint selection use condition A. The first condition B slice informed the factorized design. A second disjoint 1,000-image slice checked that result after training. [Experiment reports](https://github.com/Kiriti96-Ray/binding-clip/tree/v0.1.0/reports)

## Data

CLEVR and CLEVR-CoGenT are by Justin Johnson, Bharath Hariharan, Laurens van der Maaten, Li Fei-Fei, C. Lawrence Zitnick, and Ross Girshick. The example image `CLEVR_valB_013012.png` is distributed unmodified under CC BY 4.0. The manifests, training code, and model comparisons are available on GitHub. [CLEVR project](https://cs.stanford.edu/people/jcjohns/clevr/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Source repository](https://github.com/Kiriti96-Ray/binding-clip)
