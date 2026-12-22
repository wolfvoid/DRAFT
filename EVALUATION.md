# Evaluation recipes

Image generation requires local weights. Download the [DRAFT-PDI evaluation files](TRAINING.md#download-draft-pdi) before running the diagnostics. The validation annotations omit inherited text and restricted IDs. See the restoration instructions below.

Use separate environments for third-party scorers. Fetch each benchmark, its official prompts and scorer weights under its own terms. The code repository includes no benchmark models. Generation examples assume the working directory is the code repository root.

```bash
export MODEL_DIR=../DRAFT-hf-models
export SUITE=../DRAFT-hf-dataset/eval_prompts
python3 -m draft.check --model "$MODEL_DIR" --eval "$SUITE"
python3 -m draft.benchmarks geneval "$GENEVAL/prompts/evaluation_metadata.jsonl" geneval.jsonl
python3 -m draft.benchmarks dpg "$ELLA/dpg_bench/prompts" dpg.jsonl
python3 -m draft.benchmarks genai "$GENAI/genai_image.json" genai.jsonl
python3 -m draft.benchmarks tiif "$TIIF/data/testmini_prompts" tiif.jsonl
for suite in geneval dpg genai tiif; do
  python3 -m draft.evaluate "$suite" --model "$MODEL_DIR" --variant draft_r \
    --input "$suite.jsonl" --out "runs/$suite"
done
```

Each run writes a fresh directory with metadata, images and records.jsonl. Select draft for the 100-step baseline. Keep prompt IDs and image seeds fixed across conditions. Read the saved seeds when comparing protocols. The standalone DRAFT-R GenEval score is 69.02. The paired 8-step ablation scores 70.34 for the continuous reference under the paper's separate matched protocol.

## Official scoring

* **GenEval** uses 553 prompts × 4 samples, Mask2Former and the six-category macro-average. Run the repository evaluation scripts with the official config and detector directory. Use the numbered directories under runs/geneval.
* **DPG-Bench** uses 1,065 prompts × 4 samples. The grid converter produces 2 × 2 PNGs keyed by item ID. Run ELLA's mPLUG scorer with its question CSV.
* **GenAI-Bench** uses 1,600 prompts. Install t2v_metrics 3.0 and CLIP-FlanT5-XXL in its own environment. Use the supplied paired VQAScore driver.
* **TIIF-Bench** uses short and long variants of 277 items. Run the official VLM evaluation with Qwen2.5-VL-72B-Instruct-AWQ and average the nine sub-attributes separately for each length. Only use a judge authorized to receive generated examples.

```bash
python "$GENEVAL/evaluation/evaluate_images.py" runs/geneval --outfile geneval-results.jsonl \
  --model-config "$DETECTOR_CFG" --model-path "$DETECTOR_DIR"
python "$GENEVAL/evaluation/summary_scores.py" geneval-results.jsonl
python3 -m draft.benchmarks grids runs/dpg runs/dpg-grids
python "$ELLA/dpg_bench/compute_dpg_bench.py" --image-root-path runs/dpg-grids \
  --resolution 512 --pic-num 4 --csv "$ELLA/dpg_bench/dpg_bench.csv" \
  --res-path dpg-results.txt --vqa-model mplug
python -m draft.vqascore runs/genai
python "$TIIF/eval/eval_with_vlm.py" --jsonl_dir "$TIIF/data/testmini_eval_prompts" \
  --image_dir runs/tiif/images --eval_model draft_r --output_dir runs/tiif/scores \
  --api_key "$JUDGE_KEY" --base_url "$JUDGE_V1" --model Qwen2.5-VL-72B-Instruct-AWQ
python "$TIIF/eval/summary_results.py" --input_dir runs/tiif/scores
python "$TIIF/eval/summary_dimension_results.py" --input_excel runs/tiif/scores/result_summary.xlsx \
  --output_txt runs/tiif/scores/dimensions.txt
```

## Text, edits and ablations

The text input is licensed local JSONL with prompt and reference fields in bank order. Original reference captions require upstream access. Text evaluation uses seeds 42 + index, sacreBLEU, stemmed ROUGE-1/2/L, token distinct-1/2 and lexical retention. The archived bank overlaps training candidates. Do not treat these comparisons as generalization to unseen data.

```bash
python3 -m draft.evaluate text --model "$MODEL_DIR" --input "$VALIDATION_JSONL" --out runs/text
python3 -m draft.evaluate score-text --input runs/text/records.jsonl
for suite in edits attributes; do
  python3 -m draft.evaluate "$suite" --model "$MODEL_DIR" --input "$SUITE/$suite.jsonl" --out "runs/$suite"
  python3 -m draft.evaluate score-pairs --input "runs/$suite"
done
for mode in continuous reencode empty d-only; do
  python3 -m draft.evaluate geneval --condition "$mode" --input geneval.jsonl \
    --model "$MODEL_DIR" --out "runs/$mode"
done
python3 -m draft.evaluate geneval --variant draft_r --condition external --model "$MODEL_DIR" \
  --input geneval.jsonl --out runs/teacher --expander-url "$GENERATOR_V1" --expander Qwen3.8-27B --rounds 4
```

Edits compare the re-encoded edited read-out and direct prompt edits to the original continuous sample. A positive change in target-minus-source CLIP similarity is a success. Preservation is image similarity among trials where both edits succeed. The 100 attribute trials fix the prompt and image seed and swap two descriptions. A trial succeeds if the two matched CLIP scores sum to more than the two crossed scores. These are automatic tests, separate from human judgments.

For a precomputed external control, add an expansion field to each prompt. For one-pass expanders use --rounds 1 and the serving alias. Backend settings can change expansions. Image-only D ablation masks P while retaining the sampled D. Empty-slot ablation zeros and masks D. Use --steps 1, 2, 4, 8, 16, 32, 64 or 100 in separate runs.

### Restoring the local text bank

Use the authorized validation bank with index (0–511), source, sample_id, prompt and reference. The local file must retain the original bank order identifiers, including the withheld identifiers. Merely downloading the upstream images cannot reconstruct the hidden mapping or any text normalization performed during evaluation. Missing public fields are filled locally. Conflicting visible IDs or texts fail validation.

```bash
export VALIDATION_JSONL=validation-local.jsonl
python3 -m draft.restore_validation --labels "$SUITE/validation.jsonl" \
  --originals "$LICENSED_BANK" --output "$VALIDATION_JSONL"
```

All 512 records map to training candidates. In 502 cases both strings match exactly. There are 504 exact prompt matches and 509 exact reference matches. This check cannot establish whether the optimizer consumed a specific record.
