# Sayaç-TR

**Can a small language model tell when an electricity meter reading needs human review?**

[Explore the report in English or Turkish](https://huggingface.co/spaces/mehmetyayla/sayac-tr) · [Read the technical article](ARTICLE.md) · [Inspect the frozen release](https://huggingface.co/spaces/mehmetyayla/sayac-tr/tree/v1.0.0) · [Türkçe](release/README.tr.md)

A meter read 9,987.500 kWh last month and 12.250 today. Without further evidence, the drop needs review. Add one sentence confirming a single rollover at 10,000 kWh and the answer becomes 24.750 kWh.

I fine-tuned Qwen2.5-0.5B-Instruct to select one of twelve commands from a Turkish note. A Python executor checks the command and calculates the amount in integer watt-hours or flags a specific reason for review. The report runs on saved outcomes.

## The result that changed how I read the scores

BF16 LoRA got **50 more test cases right** than NF4 QLoRA. NF4 actually returned **25 more correct amounts**. BF16's lead came from correctly identifying **75 more reasons for review**. Both facts matter if the mix of records changes.

| Configuration | Test exact match | Stress exact match | Amount returned on review cases | Invalid test outputs |
|---|---:|---:|---:|---:|
| Base BF16 | 0% | 0% | 0 / 600 | 2,000 |
| BF16 LoRA | **66.35%** | **36.75%** | 51 / 600 | 329 |
| NF4 QLoRA | 63.85% | 35.875% | 87 / 600 | 392 |
| NF4 + extra SFT | 61.85% | 36.375% | 79 / 600 | 412 |
| NF4 + DPO | 57.35% | 32.625% | 52 / 600 | 543 |
| NF4 + GRPO | 62.90% | 35.625% | 83 / 600 | 377 |

The base model produced no outputs the executor could accept. A simple absolute-difference rule with a missing-reading check scored 40% on both splits and beat every model under stress. I would keep a person in the review process.

## Run the checks

With Python 3.10 or later, run these commands from the repository root. They use the standard library and require no GPU, token or model download.

```bash
python -B release/demo.py
python -B release/verify.py
python -B -m unittest -v
python -B review_mix.py --review 30
```

The last command reports 66.35% for BF16 and 63.85% for NF4. Try `--review 12.5` to see where their weighted averages coincide. This is an exploratory reweighting of the same test outcomes. Only the 30% mix was measured.

![Changing the review share changes the ranking. BF16 leads by 2.50 points at the observed 30% mix. The estimated gap is zero at 12.5% if conditional rates stay fixed.](Sayac-TR-Review-Mix.png)

## Design and scope

- I generated 14,400 synthetic cases across ten scenarios. The initial adapters saw 320 distinct examples each. Three independent NF4 branches used two phrasings of 128 additional source cases.
- I selected NF4 on balanced validation before opening the test. All six configurations saw the same 2,000 test notes and 800 stress notes. Results cover one training seed.
- The [experiment record](release/experiment.json) describes the model revision, hyperparameters and environment. [SFT](release/run_sft.py), [extra SFT and DPO](release/run_dpo.py), [GRPO](release/run_grpo.py) and [evaluation](release/run_locked.py) are English editions of the original ZeroGPU apps.
- [Metrics](release/metrics.csv), [scenario breakdowns](release/scenarios.csv), [paired differences](release/paired.csv) and [grouped outcomes](release/patterns.csv) support the published analysis. The [release notes](release/README.md) define the fields and review commands.

## What can be reproduced?

The [release directory](release/) preserves the 17 files of the public portfolio from [Hugging Face commit ebfce78](https://huggingface.co/spaces/mehmetyayla/sayac-tr/commit/ebfce78239f40759cf3f61ce6314bd7fe6edde65). The tests verify their checksums, the executor examples and the sensitivity calculation. The article and analysis at the repository root are later commentary on that fixed release.

The original training inputs, individual held-out notes, raw predictions and adapter weights are excluded. The public files support aggregate checks and illustrative examples. Repeating the full GPU runs, resampling individual records or rebuilding shared-subset MAE requires the original artifacts.

**Mehmet Yayla** · [Website](https://yayla.dev) · [Hugging Face](https://huggingface.co/mehmetyayla)
