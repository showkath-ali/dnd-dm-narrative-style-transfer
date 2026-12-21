# Dungeon Master Narrative Style Transfer

An applied deep-learning project exploring whether fine-tuning can teach a language model the descriptive voice of tabletop role-playing game adventure modules. The workflow adapts **Llama 3.1 8B Instruct** with 4-bit QLoRA, first through supervised fine-tuning (SFT), then Direct Preference Optimization (DPO).

> **Research question:** Does preference optimization meaningfully improve on supervised fine-tuning for Dungeon Master-style narration?

This is a focused style-transfer experiment for room and scene descriptions—not a complete Dungeon Master agent, a rules engine, or a model of monster-combat narration.

## Project contents

| Path | Description |
| --- | --- |
| `data/train.jsonl` | 270 instruction/narration training examples |
| `data/eval.jsonl` | 30 held-out instruction/narration examples |
| `data/dpo_pairs.jsonl` | 135 packaged chosen/rejected preference records |
| `extract_module_data.py` | Heuristic extractor for adventure-module PDFs |
| `train_sft.ipynb` | SFT training workflow |
| `train_dpo.ipynb` | DPO training workflow |
| `eval.ipynb` | Quantitative and qualitative evaluation |
| `demo.ipynb` | Example loading and generation with published adapters |
| `results/` | Supplied metrics, plots, and qualitative comparisons |
| `Project_Report.pdf`, `DM_Finetune.pptx` | Project report and presentation |

## Method and dataset

The training corpus contains 300 narration examples (270 train / 30 evaluation) based on read-aloud text from five Basic Fantasy RPG adventure modules. The extraction workflow uses PyMuPDF to identify room descriptions, filter game mechanics and stat-block text, and turn descriptions into instruction/output examples. The original source PDFs are not included.

The SFT notebook adapts the base model with 4-bit QLoRA using Unsloth and LoRA adapters. The project configuration describes rank 16, alpha 32, and dropout 0.05. The DPO notebook then trains on preference examples; the bundled `data/dpo_pairs.jsonl` contains 135 records.

## Reported evaluation

The supplied `results/eval_results.csv` reports the following scores on the 30-example evaluation set:

| Model | Perplexity ↓ | ROUGE-L ↑ |
| --- | ---: | ---: |
| Base Llama 3.1 8B | 57.93 | 0.1207 |
| SFT | 4.19 | 0.1667 |
| SFT + DPO | 4.19 | 0.1712 |

In this run, SFT substantially lowered perplexity against the reference examples. DPO retained the same reported perplexity and made a small ROUGE-L gain over SFT (+0.0045). These automatic metrics and the small evaluation set are not, on their own, evidence of human-perceived quality or general narrative ability.

## Reproducing the workflows

### Regenerate the dataset

The curated JSONL files are already included. To run the PDF extractor yourself, install PyMuPDF, place the source PDFs in `raw_data_pdf/` (the PDFs are not included), and run the script from the repository root:

```bash
python -m pip install "pymupdf>=1.24.0"
python extract_module_data.py
```

The extractor writes `pipeline_output/train.jsonl` and `pipeline_output/eval.jsonl`. It does not overwrite the curated files in `data/`.

### Fine-tune and evaluate

Training was performed in Google Colab with a GPU. Open and run the notebooks in order:

1. `train_sft.ipynb`
2. `train_dpo.ipynb`
3. `eval.ipynb`

The base Llama model is gated on Hugging Face; obtain the required model access and authenticate before running the training or demo notebooks. Training dependencies and installation steps are documented in the notebooks; `requirements.txt` covers the project’s local extraction and evaluation packages, not the full GPU training stack. Store access tokens in Colab Secrets or another secret manager—never commit credentials to notebooks.

`demo.ipynb` loads adapters hosted on Hugging Face Hub. Update the adapter repository IDs in that notebook to match your account and ensure you have access to the repositories.

## Scope and limitations

- The corpus is small and primarily covers indoor room and scene descriptions; outdoor settings, social interactions, and combat narration are underrepresented.
- The qualitative showcase prompts in `eval.ipynb` include monster prompts that are outside the room-description training domain. Use room-entry prompts for a more relevant qualitative comparison.
- The current evaluation does not establish that the generated prose is accurate to game rules or suitable for use without human review.
- The source PDFs and trained adapter weights are not included in this repository.

## Credits and licensing

- **Contributor:** [@Akashdatageek](https://github.com/Akashdatageek)
- The project uses Basic Fantasy RPG adventure-module text as described in the report. Check the source material's license and attribution requirements before redistributing or reusing the dataset.
- No repository `LICENSE` file was included. Code, data, source text, and model weights may have different rights and access terms; verify these before reuse.
- The base model is Meta Llama 3.1 8B Instruct and remains subject to its own license and access requirements.
