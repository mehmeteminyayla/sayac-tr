---
title: Sayaç-TR
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
short_description: When should a Turkish meter reading go to review?
---

# Sayaç-TR · When should a meter reading go to review?

**v1.0.0** · [Interactive report](index.html) · [Türkçe](README.tr.md) · [Experiment settings](experiment.json)

Imagine you are checking two photos of an electricity meter. Last month the display read 9,987.500 kWh. Today it reads 12.250 kWh. Your colleague asks how much energy the customer used.

You could subtract the smaller number from the larger one. You would get a confident-looking 9,975.250 kWh and have no reason to trust it. The meter might have rolled over, someone might have typed a digit incorrectly, or you might be looking at the wrong photo. The most useful response is to ask for a check.

Now imagine the note says the meter rolled over once at 10,000 kWh. The last 12.500 kWh before the reset and the first 12.250 kWh afterwards add up to **24.750 kWh**. One sentence makes the calculation possible.

That is the decision I wanted to study. Can a small language model reading Turkish choose the right operation, including when a person should take a closer look? I ran six configurations of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) on Hugging Face ZeroGPU. The report lets you compare their saved answers in aggregate. Choose **Present** for a seven-part walkthrough, use the arrow keys to move and press Escape to return to the report. Choose **Türkçe** for the Turkish edition.

## What a record represents

An electricity meter shows a running total. Each note describes one interval between readings or a reason that interval cannot be reconstructed reliably. I generated events in code first, calculated their reference outcomes and then rendered them as Turkish sentences. This made it possible to change the order of the words while keeping the energy use fixed. Every record is synthetic. No customer bills, identities or messages were used.

Here is a new illustration of a note a model might see.

> Bu ay sayaç 4572,750 gösteriyor. Geçen ay 4510,250 idi.

The current reading comes first. In English, the meter reads 4,572.750 kWh now and read 4,510.250 kWh last month. Turkish uses the comma as a decimal separator. The model should return `F21`, meaning “use number two as the opening reading and number one as the closing reading.” Python subtracts 4,510,250 from 4,572,750 in whole watt-hours. The result is `WH=62500`, or 62.5 kWh. This example illustrates the intended behavior. The measured results below include cases where the model got it wrong.

| Field | Why it exists | In the evaluation prompt? |
|---|---|---|
| `text` | Turkish note, including any evidence of a correction or rollover | Yes, after a fixed instruction |
| `uid`, `kind`, `frame` | Link the same case across runs and identify its scenario and wording | No |
| `start`, `end`, `other_start`, `other_end` | Cumulative readings in integer Wh. A missing closing reading is null | No |
| `roll`, `factor`, `fix`, `alt` | Rollover capacity, multiplier, approved replacement or competing reading | No |
| `gold` | Expected amount or precise reason to request review | No |
| `bad` | An artificial incorrect outcome in the source generator. DPO used separate command pairs | No |

## What the model can say

The instruction asks for one command. Python checks its form and the number of values in the note. It can catch structural errors, but a command that reverses two readings can still produce a plausible, wrong result. That is why I score the outcome after execution. An invalid command counts as an error.

| Command | Meaning |
|---|---|
| `F12`, `F21` | Subtract opening from closing. A negative difference triggers `KONTROL=AZALMA` for review |
| `M12`, `M21` | Apply the third number as a positive integer multiplier |
| `R12`, `R21` | Add the stated capacity for one rollover |
| `D12`, `D21` | Add the change between numbers three and four for a second interval |
| `C13`, `C23` | Use the specified opening value and the approved third number as the new closing reading |
| `EKSIK`, `CELISKI` | Return `KONTROL=EKSIK` for a missing reading or `KONTROL=CELISKI` for equally authoritative conflicting readings |

A correction gives one reading priority. A disagreement between equally authoritative sources gives neither priority. The [six worked examples](examples.json) illustrate that distinction. They were written separately from the locked data.

## How much data actually went into training?

| Pool | Records | What I used |
|---|---:|---|
| Training | 10,000 | 320 for initial supervised fine-tuning and 128 different source cases for subsequent training |
| Validation | 1,600 | 100 balanced cases for selection, a 32-case pilot and 80 additional order reversals derived from the balanced cases |
| Locked test | 2,000 | All 200 cases in each of ten scenarios |
| Stress | 800 | All 80 cases in each scenario, with several simultaneous changes |
| Total | 14,400 | The two evaluation splits gave 2,800 records × 6 configurations = 16,800 responses |

Each pool gives equal weight to whole numbers, reversed wording, decimals, multipliers, two intervals, approved corrections, rollovers, missing readings, unexplained decreases and conflicts. The last three require review. The resulting 30% review rate is a design choice. A utility company may see a very different mix.

Opening and closing pairs and main wording templates were kept separate across splits. Some supporting phrases repeat. The stress split changes the phrasing, capitalization, whitespace, scale of readings, rollover capacity and available multipliers. A lower score there cannot identify the effect of any one change.

## How the six configurations relate

1. **Base BF16** used the instruction-tuned model with no task adapter. Its free-form answers all failed the strict interface. This measures compatibility with the command format. It says little about general arithmetic ability.
2. **BF16 LoRA and NF4 QLoRA** started from the same model revision. I adapted the query and value projections with rank 8 and alpha 16. Both runs updated 540,672 parameters, used the same order of 320 examples and ran three passes, or 120 AdamW steps of eight examples each. I reversed the reading order in 96 training notes to balance the positions. The loss ignored prompt and padding tokens. Only the NF4 run quantized the backbone’s eligible linear weights to four bits. Peak training memory was 4,930.14 MiB for BF16 and 4,417.98 MiB for NF4.
3. **Model selection** used balanced validation, where NF4 scored 77/100 and BF16 scored 70/100. Before opening the test, I designated NF4 exact match as the primary measure and NF4 minus BF16 as the planned comparison. The other comparisons are exploratory.
4. **Three independent branches** each started with the same NF4 adapter, saw two phrasings of 128 further cases and ran 32 steps. Extra SFT learned the preferred command alone. Direct Preference Optimization (DPO) compared the preferred and rejected commands against a frozen NF4 reference. Group Relative Policy Optimization (GRPO) sampled four answers per prompt and compared their rewards within that group. The branches ran independently. The 256 training prompts are related pairs, with 128 distinct underlying cases.
5. **Locked evaluation** used greedy decoding with up to 12 new tokens, the same prompt and the same executor throughout. Full settings and hashes appear in [experiment.json](experiment.json). Training used one seed, 42. The logged 49.15 seconds cover extra SFT and DPO together. The 48.13 seconds for GRPO include sampling and intermediate evaluation.

GRPO scored a correct outcome +1, a number when review was required −1, an invalid completion −0.5 and other errors 0. Only 90 of 256 groups had different rewards. Tied groups gave no relative preference signal, although the divergence penalty could still contribute.

## What happened on held-out records?

| Configuration | Test exact match | Stress exact match | Amount returned when review required / 600 | Test numeric MAE (kWh) | Shared MAE (kWh) |
|---|---:|---:|---:|---:|---:|
| Base BF16 | 0% | 0% | 0* | — | — |
| BF16 LoRA | 66.35% | 36.75% | 51 | 802.19 | 1,182.31 |
| NF4 QLoRA | 63.85% | 35.875% | 87 | 106.15 | 150.90 |
| NF4 + extra SFT | 61.85% | 36.375% | 79 | 505.97 | 692.78 |
| NF4 + DPO | 57.35% | 32.625% | 52 | 734.47 | 949.65 |
| NF4 + GRPO | 62.90% | 35.625% | 83 | 275.91 | 381.08 |

\* All 2,000 base test answers were invalid. It made no usable decisions.

**BF16 answered more questions correctly.** NF4 fixed 203 BF16 errors and lost 253 correct answers, a net loss of 50 out of 2,000. The planned difference was −2.50 percentage points with a paired 95% bootstrap interval of [−4.60, −0.50]. Both adapters were trained separately. The difference includes training and inference effects.

**NF4 made smaller numeric errors on the shared cases.** Among 669 test cases where a number was expected and all five adapters returned one, its mean absolute error was 150.90 kWh. BF16 reached 1,182.31 kWh. Across their respective numeric answers BF16 made 41 rollover errors and NF4 made five. Rollover mistakes can be enormous, so an average hides the difference between a routine slip and a badly misread meter.

**A drop deserves a second look.** All 87 false automatic NF4 decisions came from unexplained decreases. That is 87/600 or 14.5% of all review cases and 87/200 or 43.5% of the unexplained decreases. This pattern would be my first priority in a safety check.

**Extra training did not improve the primary score.** GRPO recovered 88 NF4 errors but lost 107 correct answers. The difference was −0.95 points [−2.30, +0.40]. GRPO got 111 more cases right than DPO. That comparison is descriptive and specific to these runs.

## How to read the numbers

- **Exact match** divides correct final results by all questions. NF4 returned 926 correct amounts and 351 correct review reasons, giving (926 + 351) / 2,000 = 63.85%.
- **Numeric coverage** is the share of amount-required cases where a number was actually produced. NF4 returned 951 numbers across 1,400 such cases, or 67.93%. Of those 951, 25 were wrong.
- **Mean absolute error (MAE)** adds absolute differences in Wh, divides by the number of eligible numeric answers and converts to kWh. NF4 gives 100,951,644 / 951 / 1,000 = 106.15 kWh. The shared MAE restricts the comparison to the same 669 test records. That subset excludes cases where an adapter failed to produce a number.
- **Paired difference** is (gains − losses) / records. The report uses 2,000 bootstrap resamples with replacement and seed 42. Each draw keeps both answers to a question together. The endpoints are the 50th and 1,950th ordered differences. Repeated templates can make these intervals look narrower than the uncertainty on new wording.

## What I would trust

A simple rule that takes the absolute difference of the first two numbers and flags a missing reading reached 40% on both splits. No model reached that mark under stress. Every model also failed all 200 cases in one dedicated reverse-wording test template. That is evidence of sensitivity to phrasing. It does not establish failure on every possible sentence that mentions the closing reading first.

I would use these results to design a review workflow. I would require explicit evidence of rollover before a decreasing reading could produce a number, then evaluate that rule on fresh templates with multiple seeds. The current results do not establish readiness for automated billing.

## Inspect the release

Open `index.html` in a browser or use the Space’s **App** tab. The presentation works offline. To inspect the examples and verify counts with Python 3.10 or later, run the following from the extracted folder.

```sh
python demo.py
python verify.py
```

| File | What it provides |
|---|---|
| `demo.py`, `examples.json` | Six new illustrations executed with the evaluation code. No model download |
| `metrics.csv`, `scenarios.csv` | Twelve model/split rows and 120 scenario breakdowns |
| `paired.csv`, `patterns.csv` | Thirty paired comparisons in proportion units and grouped counts of joint outcomes |
| `verify.py` | Rebuilds correctness counts, errors, numeric denominators and pair transitions. Checks MAE arithmetic against published sums |
| `run_sft.py`, `run_dpo.py`, `run_grpo.py`, `run_locked.py` | English editions of the four ZeroGPU applications. The model’s Turkish instructions, labels, templates and original artifact filenames are preserved |
| `experiment.json`, `VERSION`, `SHA256SUMS` | Recorded versions, model and input digests, release name and file checksums |

The public code supports inspection and aggregate verification. The four GPU applications depend on the original experiment inputs and adapter archives, which are kept separate. The release omits raw held-out prompts, individual targets, predictions and adapter weights. It cannot regenerate the models, raw answers, bootstrap intervals or common-subset errors from scratch. The historical code digest in `experiment.json` identifies the script used in the original run. The English editions have their own file digests in `SHA256SUMS`.
