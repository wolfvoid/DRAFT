# DRAFT: Detail Representations as Flow-generated continuous Text-latents for Image Generation

Bingyin Mei¹, Alexander Ye¹, Aziel Huang¹, Kaiqi Liu², Haoqin Hong<sup>3,4</sup>, Yuzhuo Chen³, Weibang Wang¹, Yifan Dai⁵, Jun Huang⁶, Jie Huang², Chen Gong⁷, Peiling Liu⁸, Jiahao Yuan⁹, Jialin Li

¹ Tsinghua University · ² Peking University · ³ University of Science and Technology of China<br>
⁴ City University of Hong Kong · ⁵ Shanghai Jiao Tong University · ⁶ University of Electronic Science and Technology of China<br>
⁷ Fudan University · ⁸ Xi'an Jiaotong University · ⁹ East China Normal University

[![arXiv](https://img.shields.io/badge/arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.40975) [![Dataset](https://img.shields.io/badge/Dataset-FFD21E?logo=huggingface&logoColor=FFD21E&labelColor=555555)](https://huggingface.co/datasets/wolfvoid/DRAFT-PDI) [![Checkpoint](https://img.shields.io/badge/Checkpoint-FFD21E?logo=huggingface&logoColor=FFD21E&labelColor=555555)](https://huggingface.co/wolfvoid/DRAFT)

[Quick start](#quick-start) · [Architecture](#architecture) · [Results](#results) · [Training](TRAINING.md) · [Evaluation](EVALUATION.md) · [Citation](#citation)

**DRAFT generates a continuous description before drawing an image.** You can inspect the description as text, edit an object or attribute, or interpolate between two descriptions while holding the image noise fixed.

> This repository includes the model, training and inference code, the data pipeline and evaluation tools. [DRAFT-PDI](https://huggingface.co/datasets/wolfvoid/DRAFT-PDI) provides 23,614,114 annotation records across eight sources. [Download and verify the files](TRAINING.md#download-draft-pdi). Model checkpoints remain unpublished.

![21 images generated from prompts with DRAFT and DRAFT-R](assets/teaser.png)

## Architecture

![Text flow, optional read-out and pixel-space image flow](assets/architecture.png)

Frozen [FLAN-T5-Large](https://huggingface.co/google/flan-t5-large) encodes the prompt into a 128 × 1,024 array P. Text flow samples D, a 512 × 1,024 array in the same normalized space. The shared network has 956,436,736 trainable parameters, two text-only blocks, 22 MM-JiT blocks, and 12 control tokens for time, self-conditioning scale and mode. Only TEXT_FLOW projects the concatenated noisy input and self-condition from 2,048 to 1,024 channels.

* **Continuous generation** uses P + D to condition IMAGE_FLOW on 512 × 512 RGB pixels.
* **Read-out** applies TEXT_DECODE once, then stops at the first EOS. Lexical checks can flag missing colors, counts and spatial words before rendering.
* **Editing** keeps P and image noise fixed and replaces D with the re-encoded edited text E(d′). Decoding and re-encoding can change the image even without a word edit. Compare to the unedited E(d) control.

Both variants use Euler sampling, 100 image steps, text CFG 2, image CFG 6 and self-conditioning scale 1. DRAFT-R branches at step 350,000 and trains for another 50,000 updates with eight-step rollouts on 35% of updates.

## Results

Paper Table 2. Higher is better. GenEval is the macro-average of six categories × 100. GenAI-Bench uses VQAScore × 100. TIIF reports the mean of nine sub-attributes × 100 for short and long prompts. † indicates scores reported by the original authors.

| Model | Parameters | Text steps | DPG-Bench | GenEval | GenAI-Bench | TIIF S / L |
|---|---:|---:|---:|---:|---:|---:|
| PixelFlow-XL/4 | 882M | — | 77.93† | 60.00† | 58.52 | 49.09 / 49.48 |
| PixNerd-XXL/16 | 1.2B | — | 80.90† | 73.00† | 71.17 | 59.90 / 59.56 |
| PixelGen-XXL/16 | 1.1B | — | 79.69 | 80.63 | 68.38 | 55.69 / 60.00 |
| DeCo-XXL/16 | 1.1B | — | 81.40† | 83.09 | 69.42 | 60.89 / 58.67 |
| MiniT2I-L/16 | 912M | — | 85.30 | 86.10 | 78.27 | 67.40 / 67.06 |
| DRAFT | 956M | 100 | 81.87 | 64.46 | 72.73 | 59.54 / 61.20 |
| DRAFT-R | 956M | 8 | 84.57 | 69.02 | 75.32 | 63.05 / 61.21 |

Paper Table 3. Text scores use 512 validation prompts. Full retention requires every checked color, count and position term to survive on the 329 eligible prompts. The archived validation bank shares records with the training manifests. Treat these scores as descriptive diagnostics. Independent held-out status is unverified.

| Model | EOS | Mean tokens | sacreBLEU | ROUGE-L × 100 | Full retention |
|---|---:|---:|---:|---:|---:|
| DRAFT | 512/512 | 312.5 | 10.41 | 26.35 | 80.5% |
| DRAFT-R | 511/512 | 324.0 | 8.42 | 24.69 | 66.9% |

Mean single-image latency in the paper on one A800 80 GB with BF16 autocast, batch 1, no compilation, 15 prompts after 3 warmups. The continuous path excludes optional decoding and re-encoding.

| Model | Text flow | Image flow | Parallel read-out | End to end |
|---|---:|---:|---:|---:|
| DRAFT | 6.578 s | 12.266 s | 0.034 s | 18.866 s |
| DRAFT-R | 0.528 s | 12.270 s | 0.033 s | 12.819 s |

![Text step sensitivity from the paper](assets/text_steps.png)

## Quick start

Install the reference implementation and inspect the interfaces with these commands. The help commands require no model files.

```bash
git clone https://github.com/wolfvoid/DRAFT.git
cd DRAFT
python3 -m pip install -r requirements.txt
python3 -m draft.pipeline --help
python3 -m draft.prepare --help
```

### Inference with a checkpoint

The examples below require a local DRAFT checkpoint, its model configuration and its channel statistics. Place them in ../DRAFT-hf-models or adjust MODEL_DIR. Use Python 3.10+ with a compatible PyTorch build. The frozen FLAN-T5 encoder downloads separately on first use. Pass a local encoder directory with `--encoder` for offline inference.

```bash
export MODEL_DIR=../DRAFT-hf-models
python3 -m draft.check --model "$MODEL_DIR"
python3 -m draft.pipeline --model "$MODEL_DIR" --variant draft_r --prompt "a small bird standing on a tree branch" --output bird.png
python3 -m draft.pipeline --model "$MODEL_DIR" --prompt "a small bird standing on a tree branch" --read-only
python3 -m draft.pipeline --model "$MODEL_DIR" --prompt "a small bird standing on a tree branch" --edit bird owl --output owl.png
```

The Python interface separates reading and rendering. The edit uses the same text sample and image seed as its controls.

```python
import os
from draft.pipeline import Pipeline
from draft.terms import apply_edit

pipe = Pipeline(os.environ["MODEL_DIR"], variant="draft")
prompt = "a small bird standing on a tree branch"
D = pipe.sample(prompt, seed=42000)
readout = pipe.readout(prompt, D)
print(readout["prediction"], readout["missing"])
pipe.render(prompt, D, seed=42500).save("continuous.png")
pipe.render(prompt, readout["prediction"], seed=42500).save("reencoded.png")
edited, count = apply_edit(readout["prediction"], {"replace": [["bird", "owl"]]})
if count:
    pipe.render(prompt, edited, seed=42500).save("edited.png")
```

Use `--require-terms` to stop on missing checked words, `--detail "..."` to supply a replacement description, or `--interpolate 123` to interpolate between D samples at five equally spaced points. The second seed changes only the description. Use `--steps` for a text-step sweep.

## Data and training

![Construction of missing prompts and descriptions](assets/dataset_pipeline.png)

The full training collection used 23,614,114 triples. The annotation format excludes original images and inherited captions. Access to each upstream source is subject to its own terms. JourneyDB requires separate clearance. [Reconstruction and training](TRAINING.md) covers label generation, licensed image joins, independent T5 caches, optimizer state and both continuations.

## Limitations and use

The read-out can omit requirements, conflate subjects or miscount. A word match does not guarantee the image fulfills the instruction. A replacement can affect several objects. Each training recipe has one trajectory, and the continuation changed both the route mix and training cost. The public reference trainer and sampling CLI have not undergone an end-to-end reproduction run. Check source permissions, bias, privacy and image suitability for your application.

A license for this code and the checkpoints has not yet been specified. The upstream datasets and encoder retain their own terms.

## Citation

```bibtex
@misc{mei2026draft,
  title = {{DRAFT}: Detail Representations as Flow-generated continuous Text-latents for Image Generation},
  author = {Mei, Bingyin and Ye, Alexander and Huang, Aziel and Liu, Kaiqi and Hong, Haoqin and Chen, Yuzhuo and Wang, Weibang and Dai, Yifan and Huang, Jun and Huang, Jie and Gong, Chen and Liu, Peiling and Yuan, Jiahao and Li, Jialin},
  year = {2026},
  eprint = {2612.40975},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.40975}
}
```

## Acknowledgments

We thank the authors of ELF for text-flow and self-conditioning research, MiniT2I for the pixel-space MM-JiT design, the FLAN-T5 team, the source dataset creators and the benchmark maintainers.
