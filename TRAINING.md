# Building the training set

The commands below assume access to authorized annotations, source images, and normalization statistics. This repository includes the pipeline code only.

Obtain images and any inherited text under each source's terms. A label row identifies one example within one source. Store each source separately. Use only approved endpoints for your licensed inputs.

## Download DRAFT-PDI

From the code repository root, install the requirements and download [DRAFT-PDI](https://huggingface.co/datasets/wolfvoid/DRAFT-PDI) to a separate directory. The 949 Parquet shards contain identifiers, provenance and newly generated text. The evaluation files live under `eval_prompts/`.

```bash
python3 - <<'PYTHON'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="wolfvoid/DRAFT-PDI",
    repo_type="dataset",
    local_dir="../DRAFT-hf-dataset",
)
PYTHON
(cd ../DRAFT-hf-dataset && sha256sum -c SHA256SUMS)
```

For a smaller download, pass `allow_patterns=["data/synthetic/*.parquet", "eval_prompts/*.jsonl"]` to `snapshot_download` and skip the full checksum check. See the [source table](https://huggingface.co/datasets/wolfvoid/DRAFT-PDI#coverage) for the join keys. With the downloaded annotations, go directly to [Restore examples](#restore-examples).

## Generate missing fields

The annotation CLI reads JSONL with sample_id and a local image path relative to the image root. Include caption for expansion and detail for condensation. For FLUX, a nonempty prompt signals a retained upstream summary. The CLI emits the new fields only. Set DRAFT_API_KEY and DRAFT_JUDGE_KEY if the two services need authentication.

```bash
python3 -m draft.annotate --source synthetic --input originals.jsonl \
  --images images --output new-labels.jsonl --tokenizer "$QWEN_TOKENIZER" \
  --url "$GENERATOR_V1" --judge-url "$REVIEWER_V1" --retries 3
```

Both URLs should end in /v1 and support chat completions with image inputs. Use --model and --judge for local aliases. The generation tokenizer measures the 360–400 token target (aim 390). It differs from the FLAN-T5 tokenizer used for the paper length table. Qwen3.8-27B handles synthetic, JourneyDB and FLUX-Reason-6M. Qwen3.6-27B handles BLIP3o and ShareGPT. FLUX condensation requests 30–45 words in one to three sentences. The earlier templates request up to 30 words for BLIP3o and ShareGPT prompts and 180–220 words for BLIP3o expansion. BLIP3o uses the original caption for both tasks. Reject repeated 4-grams above 4%, meta text, format violations and failed InternVL3.5-38B image checks. Set --retries from 2 to 5. Exhausted examples are omitted. The service adapter applies visual checks during reconstruction. Archived launch settings show an optional review switch for synthetic, disabled model review for JourneyDB and word-count retries plus spot checks for FLUX. It cannot establish the historical checks on every archived row.

## Restore examples

Prepare a JSONL index from your licensed local source. Each row must contain sample_id (string), image (local filename relative to the image root), and each inherited field. Map the short upstream text to prompt and the long one to detail. For example, an entry in an ID-only source has this form:

```json
{"sample_id":"000000001","image":"000000001.jpg","prompt":"Short text from your source","detail":"Long text from your source"}
```

Join one source at a time. This creates a local SQLite index, streams the Parquet labels and refuses missing or ambiguous identifiers. Use a fresh index file per source. Only the local joined JSONL and cache include inherited text. Keep both private.

```bash
S=synthetic
python3 -m draft.prepare join --labels "../DRAFT-hf-dataset/data/$S" \
  --originals "$S.jsonl" --index "$S.sqlite" --output "$S-joined.jsonl"
python3 -m draft.prepare cache --input "$S-joined.jsonl" --images images \
  --output "cache/$S" --batch 32 --device cuda
```

Images are center-cropped to 512 × 512. Prompt and Detail are encoded separately with no extra special tokens. EOS fills the tail while T5 masks padding. Each cache stores raw BF16 latents, token IDs, masks, keys and RGB bytes. The trainer normalizes once per channel. To reproduce all stages, obtain JourneyDB permission and construct a local cache under cache/journeydb. The JourneyDB shards supply generated details. Set S=journeydb in the join and cache commands above and supply the upstream prompts and image paths in journeydb.jsonl. A subset missing JourneyDB cannot reproduce the full mixture.

## Train

This is a compact reference implementation of the five objectives using standard PyTorch DDP. The original runs used sharded training. Cache chunk order, distributed reductions, numerical precision and random streams can differ. The trainer saves full state and needs sufficient memory for the unsharded model, AdamW states and EMA on each device. Reduce --micro to a divisor of 1024 divided by world size if necessary. Use the repository root as the working directory.

```bash
train_stage() {
  torchrun --standalone --nproc_per_node=8 -m draft.train \
    --cache cache --stats ../DRAFT-hf-models/normalization.json \
    --output runs --micro 64 "$@"
}
train_stage --stage shared8
train_stage --stage shared5 --resume runs/shared8-250000.pt
train_stage --stage draft --resume runs/shared5-350000.pt
train_stage --stage draft_r --resume runs/shared5-350000.pt
```

Each stage uses absolute optimizer steps. Continue from training checkpoints with optimizer and EMA state. The two inference files cannot resume training. AdamW uses β=(0.9,0.999), ε=1e−8, weight decay 0.05, clip 1 and EMA 0.9999. The learning rate warms up linearly over 5,000 steps to 1e−4. At eight workers the default 64 × 2 microbatches per worker give 1,024 examples per step.

| Route | Loss and condition | Shared and DRAFT | DRAFT-R final 50k |
|---|---|---:|---:|
| 1 | Text velocity MSE on noisy D₀, conditioned on P | 28% | 28% |
| 2 | Parallel token CE on perturbed D₀ | 7% | 7% |
| 3 | Pixel velocity MSE with P masked and D₀ present | 43⅓% | 20% |
| 4 | Pixel velocity MSE with P and D₀ | 21⅔% | 10% |
| 5 | Pixel velocity MSE with P and detached eight-step D | 0% | 35% |

Route 1 uses a detached initialization and a pair of no-gradient predictions for the guided velocity target. Route 2 samples tokenwise noise fractions and supervises EOS through the full tail. Route 5 does not backpropagate through the text rollout. See configs/loss.json and configs/stages.json for the distributions. At 250k the mixture changes to FLUX 45%, fine-t2i 35%, JourneyDB 17%, BLIP3o 2% and ShareGPT 1%.

## Export the EMA

Use the same normalization file and model configuration used for training. This exporter accepts a full checkpoint from the reference trainer. It reads the variant name from the command line, so match it to the training branch. Use a new output directory per export.

```bash
python3 -m draft.export_ema --checkpoint runs/draft_r-400000.pt \
  --template ../DRAFT-hf-models --variant draft_r --out local-model-r
python3 -m draft.check --model local-model-r
```

To rerun the independent visual check, supply the original caption in the caption field and the candidate text in detail or prompt. Include sample_id and image. For prompt verification a source detail may replace the caption.

```bash
python3 -m draft.verify --input candidates.jsonl --images images \
  --judge-url "$REVIEWER_V1" --field detail --output checks.jsonl
```
