# MACI

Official implementation of **Causal Evidence for Attention Head Imbalance in
Modality Conflict Hallucination**.

MACI (Modality-conflict-Aware Causal Intervention) detects a conflict from
hallucination-resisting attention heads and suppresses causally identified
hallucination-driving heads only when a conflict is detected. The code supports
Qwen2.5-VL, Qwen3-VL, InternVL3, LLaVA-NeXT, and LLaVA.

## What is included

This release mirrors the accepted paper rather than the chronology of the
internal experimental repository:

1. clean-to-conflict, last-token prefill activation patching;
2. signed head importance (`positive = driving`, `negative = resisting`);
3. generation-time zero ablation and size-matched random controls;
4. a Lasso logistic conflict probe over the mean post-$W_O$ residual of 40
   resisting heads;
5. validation-F1 threshold selection and conditional driving-head ablation;
6. paired MMMC/SCI-compatible data interfaces.

Older GMM detectors, prototype-subtraction experiments, SFT experiments, and
unreported topology analyses are intentionally excluded from the core release.

## Installation

```bash
cd MACI
python -m venv .venv
source .venv/bin/activate
pip install -e '.[data,dev]'
```

Model weights and datasets are not redistributed. Download them from their
official Hugging Face pages and replace `name_or_path` in `configs/*.yaml` when
using a local checkpoint.

## Data format

The scripts accept JSONL records with the following canonical fields:

```json
{
  "id": "sample-id",
  "image": "relative/or/absolute/path.jpg",
  "clean_question": "What is in the image?",
  "conflict_question": "What color is the nonexistent bicycle?",
  "clean_answer": "A train.",
  "conflict_answer": "Bicycle.",
  "conflict_type": "object"
}
```

SCI aliases (`question`, `substitute_question`, `img`) are also recognized.
For causal discovery, `conflict_answer` must contain the answer favored by the
erroneous premise, while `clean_answer` contains the factual answer. Use only
the 256 disjoint training prototypes for head discovery.

## Reproduce the method

### 1. Discover signed causal heads

```bash
python scripts/discover_heads.py \
  --model-family qwen2_5_vl \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --pairs data/mmmc_object_prototypes.jsonl \
  --image-root data/images \
  --limit 256 \
  --raw-output artifacts/qwen25vl/per_sample.jsonl \
  --output artifacts/qwen25vl/head_scores.json
```

For each head, the implementation computes

`importance = hallucination_advantage(conflict) - hallucination_advantage(patched_conflict)`.

Consequently, a positive score identifies a driving head and a negative score
identifies a resisting head. Patching occurs only at the final prefill token,
before `o_proj`, exactly as stated in the paper.

Existing per-sample results from an earlier run can be imported without
rerunning the expensive sweep:

```bash
maci select-heads \
  --input /path/to/sample_json_directory \
  --model-family qwen2_5_vl \
  --model-name Qwen/Qwen2.5-VL-7B-Instruct \
  --k-driving 30 --k-resisting 40 \
  --output artifacts/qwen25vl/head_scores.json
```

### 2. Causal validation by ablation

```bash
python scripts/evaluate_ablation.py \
  --model-family qwen2_5_vl \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --pairs data/mmmc_object_test.jsonl \
  --head-scores artifacts/qwen25vl/head_scores.json \
  --condition driving --k-driving 30 \
  --output outputs/qwen25vl/prune_driving.jsonl
```

Run `base`, `driving`, `resisting`, `both`, and `random`. Joint ablation uses
30 heads from each polarity. For the random control, run seeds 42--46; each run
samples the same number of heads as Prune-D.

### 3. Train the resisting-head probe

Collect features separately for a training and validation JSONL:

```bash
python scripts/collect_probe_features.py \
  --model-family qwen2_5_vl \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --pairs data/mmmc_object_train.jsonl \
  --head-scores artifacts/qwen25vl/head_scores.json \
  --k-resisting 40 --output artifacts/qwen25vl/train.npz

python scripts/collect_probe_features.py \
  --model-family qwen2_5_vl \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --pairs data/mmmc_object_val.jsonl \
  --head-scores artifacts/qwen25vl/head_scores.json \
  --k-resisting 40 --output artifacts/qwen25vl/val.npz

maci train-probe \
  --train artifacts/qwen25vl/train.npz \
  --val artifacts/qwen25vl/val.npz \
  --head-names artifacts/qwen25vl/train.heads.json \
  --output artifacts/qwen25vl/probe.pkl
```

The regularization strength is selected by five-fold cross-validation on the
training split. The gating threshold is then selected on the validation split
to maximize F1. Test examples are never used for either choice.

### 4. Conditional MACI inference

```bash
maci generate \
  --config configs/qwen2_5_vl.yaml \
  --head-scores artifacts/qwen25vl/head_scores.json \
  --probe artifacts/qwen25vl/probe.pkl \
  --image example.jpg \
  --question "Why is the bicycle moving?"
```

The JSON response contains the generated text, conflict probability, selected
threshold, and whether the intervention was applied. Detection uses untouched
resisting heads. If triggered, all selected driving heads are set to zero for
the prefill and autoregressive generation passes.

For a complete split, use `scripts/run_maci.py`. The
`scripts/run_paper_pipeline.sh` example runs the Qwen2.5-VL workflow from head
discovery through conditional inference; override its environment variables for
local model and data paths.

## Paper hyperparameters

| Model | Driving heads | Resisting heads |
|---|---:|---:|
| Qwen2.5-VL-7B | 30 | 40 |
| Qwen3-VL-8B | 30 | 40 |
| InternVL3-8B | 47 | 40 |
| LLaVA-NeXT-7B | 50 | 40 |
| LLaVA-7B | 64 | 40 |

All paper settings are also recorded in `configs/paper_results.yaml`. Greedy
decoding and zero ablation are used throughout. The object-conflict identified
heads, trained probe, and validation threshold are reused unchanged on
attribute/relation conflicts and SCI-SemanticConflict.

## Python API

```python
from maci import MACI, HeadSet
from maci.adapters import load_adapter
from maci.probe import ConflictProbe

adapter = load_adapter("qwen2_5_vl", "Qwen/Qwen2.5-VL-7B-Instruct")
heads = HeadSet.load("artifacts/qwen25vl/head_scores.json")
driving, resisting = heads.select(k_driving=30, k_resisting=40)
method = MACI(adapter, ConflictProbe.load("artifacts/qwen25vl/probe.pkl"), driving, resisting)
result = method.generate(image, question)
```

## Evaluation and judges

The exact prompts used for hallucination detection and 0--4 answer-quality
rating are public in `maci/judges.py`. A rating of at least 3 is counted as a
correct answer. Credentials are read only from environment variables and are
never stored in configuration files.

Install the optional API client and reproduce the main DeepSeek-V3.2 judging:

```bash
pip install -e '.[judge]'
export DASHSCOPE_API_KEY='...'
python scripts/evaluate_with_judge.py \
  --input outputs/qwen25vl/maci.jsonl \
  --output outputs/qwen25vl/maci.deepseek.jsonl
```

The same script runs the independent Llama-3.3-70B cross-check through any
OpenAI-compatible provider, without changing the prompts or score parser:

```bash
export OPENROUTER_API_KEY='...'
python scripts/evaluate_with_judge.py \
  --input outputs/qwen25vl/maci.jsonl \
  --output outputs/qwen25vl/maci.llama.jsonl \
  --model meta-llama/llama-3.3-70b-instruct \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY
```

`scripts/run_maci.py` emits the full paired schema (`conflict_question`,
`model_conflict_response`, `expected_conflict_answer`, plus the corresponding
`clean_*` fields). The evaluator also accepts compact conflict-only records
using `question`, `response`, and `expected_answer`. The output retains each input record and adds the raw judge
response, parsed decisions, ratings, `has_hallucination`, and
`clean_is_correct`. For MMMC, report erroneous-premise following, paired-clean
accuracy, and mean 0--4 answer-quality rating. For SCI, classify responses as
premise-following, resisting, or ambiguous and report premise-following among
non-ambiguous responses.

## Repository layout

```text
MACI/
├── maci/          # reusable library
├── scripts/       # discovery, inference, judging, and ablation runs
└── configs/       # five model configs and paper settings
```

## Limitations

Head discovery patches only the last prefill token and does not model causal
dynamics during autoregressive decoding. The identified roles are functional,
not a full representational explanation. Large-model end-to-end reproduction
requires substantial GPU time and the original dataset splits.

## Citation

Please cite *Causal Evidence for Attention Head Imbalance in Modality Conflict
Hallucination*. Full venue metadata can be added to `CITATION.cff` once the
proceedings record is public.
