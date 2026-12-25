# InsightAI Lab — reproducible partial fine-tuning

Start with start-lab.cmd in InsightAI-Platform. Open http://127.0.0.1:8769 and use Compare Lab and Pro or Test 40 new reviews. The earlier Pro launcher and service remain separate. The local API POST /lab with model "hybrid" returns Lab alone, and "audit" returns both models. Star ratings do not affect either. The service is local only.

## What changed

- 1,971 training records, 1,865 distinct cleaned texts. No aspect-list/key mismatches or conflicting label maps for repeated cleaned texts. This checks consistency, not human label correctness.
- 162 synthetic development rows and 56 generated neutral questions supplemented training. No synthetic test rows were used to fit this model.
- The first 11 MARBERT transformer blocks were frozen. Their cached representations enabled five CPU epochs updating block 12, projection, aspect detection and sentiment heads. Aspect-specific attention over tokens adds local evidence to sentiment logits. Detection and polarity heads train jointly with masked sentiment loss. At inference, only detected aspects receive sentiment labels. This is partial fine-tuning with conditional decoding, not two separately trained transformers.
- The chosen checkpoint was epoch 4 (index 3). Selection averaged exact match and joint micro-F1 on 310 original validation examples. The selected aspect detector blends transformer and original n-gram scores equally, threshold 0.50, margin 0.50. Predictions keep the top aspect even if none clears threshold.
- The original Pro n-gram models and MARBERT checkpoint are reused. The original validation corpus had already been used for model selection. No independent real-world test is claimed.

## HTTP comparison

| Data | Pro exact | Lab exact | Pro joint Micro-F1 | Lab joint Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Internal 155 | 85 | 95 | 76.17% | 78.78% |
| New synthetic 40 | 11 | 18 | 45.71% | 57.14% |
| Earlier synthetic 42 | 16 | 16 | 55.65% | 53.21% |

The new 40 examples were authored after checkpoint selection and checked for normalized duplicates. Their labels were not independently reviewed. The older challenge shows a regression. Keep results separate. The 155-row internal comparison includes 63 multi-aspect reviews, of which Lab matched 25 completely. The provisional target of 75% exact match was not reached.

## Reproduction

Restore trusted `MARBERT_best.pt` and `CAMeLBERT-Mix_best.pt` into `checkpoints/`. Lab additionally needs `checkpoints/InsightLab.pt`. Use the pinned serving requirements plus `scikit-learn==1.8.0` and `scipy` for training. Set `INSIGHTAI_DATA_DIR` to your directory containing the original XLSX files (`train_fixed.xlsx`, `validation_fixed.xlsx`) for dataset checks. The trained classifier artifacts can contain learned phrases; check privacy and licensing before sharing.

1. Run prepare_lab.py then train_lab.py. The lab/ directory holds private caches. Training scripts overwrite generated checkpoints, so reproduce in a separate copy.
2. Run `python evaluate.py <PATH_TO_DATA>` to regenerate the original score arrays used by `select_lab.py`, then run `python select_lab.py`.
3. Start start-lab.cmd. Run verify_lab.py internal then verify_lab.py fresh and lab_errors.py. The browser assessment uses the included fresh.csv. To rebuild the HTML after interface edits, run render_challenge.py.
4. Read lab_report.json, fresh_predictions.csv, lab_errors.csv and lab_internal.json. The per-aspect file measures correct aspect-sentiment pairs. A wrong polarity is both a missed expected pair and an extra predicted pair.

No publication, Docker execution or independent annotation was performed.
