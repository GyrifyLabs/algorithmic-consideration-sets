# WP-2026-01 | Analysis package

**Anjana Vasan · Gyrify Labs**  
Preregistration: <https://doi.org/10.17605/OSF.IO/YSD68>

This package recalculates the paper’s shortlist findings and sensitivity analyses from the ranked inputs, after response extraction and entity matching. The analysis runs offline without model calls or API keys. The paper reports the separate citation-support audit.

## Run

From the extracted directory, in a clean Python 3.9–3.12 environment:

```sh
python -m pip install -r requirements.txt
python recalculate.py
```

The program writes fresh results in `generated/`. Compare `main/` with the paper’s concentration, overlap, flip-rate and model-agreement results. The other two directories are sensitivity analyses. `exploratory_membership.json` gives membership changes, the repeated-neutral baseline, agreement by condition and the five-draw flip-rate check.

## Inputs

- `prompts.json` contains the exact neutral, budget and risk-averse prompts and the domain for each of the 40 scenarios.
- `ranked-inputs.csv` contains scenario, endpoint, condition, draw number, rank, canonical option label and analysis cohort. `strict` rows enter all three analyses. `primary` rows enter the main and recovered-table analyses. `recovered_table` rows enter only the recovered-table sensitivity analysis. There were ten scheduled draws per scenario, endpoint and condition; a missing draw is not a valid shortlist.
- The endpoints are labeled `gpt-6.2-sol`, `claude-opus-5-5` and `gemini-4-neon` as recorded. The runner requested temperature 1.0 and output limits of 1,200 tokens for GPT and Claude and 2,048 for Gemini. Core requests did not ask for live-search grounding. The package does not independently establish historical provider-side settings or snapshot IDs.

## Use and rights

Permission is granted to download the included files and run the included analysis code to verify and recalculate the reported findings. All other rights in the study-authored materials are reserved to the extent they apply. This notice does not claim ownership of third-party names, trademarks, or factual information, and does not limit rights otherwise available by law. The materials are provided as is, without warranty, to the extent permitted by law. Rankings are historical research observations, not endorsements or advice.
