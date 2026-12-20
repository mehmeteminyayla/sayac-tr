# 50 more correct decisions. 25 fewer correct amounts.

*What I learned by fine-tuning a small language model on Turkish electricity meter notes, and why the share of cases that need review can change the ranking.*

**Mehmet Yayla** · [Interactive report](https://huggingface.co/spaces/mehmetyayla/sayac-tr) · [Frozen results](https://huggingface.co/spaces/mehmetyayla/sayac-tr/tree/v1.0.0)

I expected the difficult part of a meter-reading task to be getting the arithmetic right. A more interesting problem emerged when I put two nearly identical notes side by side.

> Geçen ay 9987,500 okudum. Bugün sayaç 12,250 gösteriyor.

Last month the meter read 9,987.500 kWh. Today it reads 12.250. Turkish uses a comma as the decimal separator. What should go into the consumption field?

I would leave it empty and ask someone to check the readings. Taking the absolute difference would produce 9,975.250 kWh. The arithmetic would be flawless. The note gives us no reason to believe that much electricity was used.

Now add one sentence.

> Sayaç 10000 sınırında bir kez sıfırlandı.

The meter rolled over once at 10,000. It advanced 12.500 kWh before the reset and another 12.250 afterwards. I can now account for **24.750 kWh**. This pair of examples captures the question behind Sayaç-TR. Can a model tell when the evidence is sufficient to calculate an amount?

## I gave the model twelve possible commands

I used [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) with a fixed Turkish instruction. Its job was to identify the operation and the roles of the numbers. Python handled the arithmetic in integer watt-hours.

Consider a different note where the current reading appears first.

> Bu ay sayaç 4572,750 gösteriyor. Geçen ay 4510,250 idi.

The correct command is `F21`. The second value is the opening reading. The first is the closing reading. The executor subtracts 4,510,250 Wh from 4,572,750 Wh and returns `WH=62500`.

For the falling meter at the start of this article, the first note calls for `F12`. Its negative difference triggers `KONTROL=AZALMA`, a review for an unexplained decrease. The sentence about the rollover makes `R12` appropriate. That command adds the stated capacity once.

This interface let me test the arithmetic independently. It also exposed a weakness. A syntactically valid command can attach the wrong meaning to both numbers. In the first note, reversing the order could turn an unexplained decrease into a perfectly ordinary positive amount. A parser that only checks syntax would accept it.

I scored the **final result after execution**. An answer had to match the exact amount or the right review reason. Invalid output counted as a miss. The examples above were written for the public report and illustrate expected behavior.

## Building a benchmark from events

I generated each event before writing its description. That gave me an opening index, a closing index and any extra evidence, such as a multiplier, an approved replacement or a second interval. I calculated the reference outcome from those fields and rendered the event in Turkish. At evaluation time the model saw only the instruction and the note.

The distinction between a correction and a conflict mattered. In both cases a note can contain three numbers. An approved correction supersedes a value. Two equally authoritative closing readings leave the amount unresolved. Counting numbers cannot settle that question.

I generated 14,400 synthetic records. I separated the opening and closing pairs and the main sentence templates across four pools. Short supporting phrases could still recur.

| Pool | Size | Use in this experiment |
|---|---:|---|
| Training | 10,000 | 320 distinct SFT examples and 128 separate source cases for post-training |
| Validation | 1,600 | 100 balanced cases for selection, plus a 32-case pilot and derived order checks |
| Locked test | 2,000 | 200 examples in each of ten scenarios |
| Stress | 800 | 80 per scenario with multiple changes to language and values |

Seven scenarios require an amount. Three require review because a reading is missing, the index falls without an explanation or the records conflict. Equal scenario counts made the review share exactly 30%. I chose that balance for evaluation. I had no evidence that it matched a real utility's workload.

## Choosing an adapter before opening the test

I trained two adapters separately on Hugging Face ZeroGPU. Both saw the same 320 examples in the same order over three passes. I changed the order of readings in 96 of the training notes to balance which reading appeared first.

Both runs used rank 8, alpha 16 and adapters on the query and value projections. Each updated 540,672 parameters across 120 AdamW steps with an effective batch size of eight. The model learned to emit the command. Prompt and padding tokens were masked out of the supervised loss.

The [LoRA](https://arxiv.org/abs/2106.09685) run kept the base at BF16. The [QLoRA](https://arxiv.org/abs/2305.14314) run used four-bit NF4 for eligible backbone weights, double quantization and BF16 computation. Peak allocated training memory fell from 4,930 to 4,418 MiB, about 10.4% in this setup. These were separate training runs, so the comparison includes how the adapters learned under each configuration.

NF4 got 77 of 100 balanced validation cases right. BF16 got 70. I selected NF4 and fixed the primary comparison as NF4 minus BF16 before opening the test.

## Where the 50 extra correct answers came from

BF16 finished ahead on the locked test. It answered 1,327 questions correctly, compared with 1,277 for NF4. The planned difference was −2.50 percentage points for NF4. A paired bootstrap over the test records gave a 95% interval of −4.60 to −0.50 points.

I initially read that result as a clear preference for BF16. Splitting the records by what the correct answer should have been changed my interpretation.

| Expected outcome | BF16 LoRA | NF4 QLoRA | BF16 minus NF4 |
|---|---:|---:|---:|
| Correct amount | 901 / 1,400 | 926 / 1,400 | −25 |
| Correct review reason | 426 / 600 | 351 / 600 | +75 |
| All correct outcomes | 1,327 / 2,000 | 1,277 / 2,000 | +50 |

The entire lead came from the review cases. BF16 recognized 28 more missing readings and 47 more unexplained decreases. Both systems got every conflicting-record case right.

A second number stood out. NF4 returned an amount on 87 of the 600 cases that required review. **All 87 came from the 200 unexplained decreases.** The overall rate of 14.5% became 43.5% when I looked at that scenario alone. BF16 made the same type of mistake on 51 of those 200 cases.

## Would the ranking change in a different queue?

After the test, I asked a narrower question. What if the review share changed while each model kept exactly the same success rates within the two groups?

Let *p* be the fraction of records that genuinely require review. For each model, multiply the success rate on amount cases by (1 − *p*) and the success rate on review cases by *p*, then add them.

- BF16 scored 901/1,400 on amounts and 426/600 on reviews.
- NF4 scored 926/1,400 on amounts and 351/600 on reviews.

The gap in favor of BF16 simplifies to **(8p − 1) / 56** on a zero-to-one scale. At the observed 30% share the gap is +2.50 percentage points. It crosses zero at **12.5%**. At a hypothetical 10% review share, NF4 would lead by about 0.36 points.

![BF16 minus NF4 exact match as the review share changes. The models tie at 12.5% under fixed group rates. BF16 leads by 2.50 percentage points at the observed 30%.](Sayac-TR-Review-Mix.png)

This is a sensitivity calculation on the original counts. It assumes the same mix of easy and difficult cases inside each group and gives every error the same cost. Only the 30% point was observed. A different mix of missing readings and decreases could change the result again. I would ask an operations team for those frequencies and for the cost of returning a wrong amount before choosing a model.

## A few meter rollovers dominated the error

A numeric average needs a denominator. Of the 1,400 cases that required an amount, BF16 returned a number on 986. NF4 did so on 951. Their mean absolute errors on those respective subsets were 802.19 and 106.15 kWh. These averages cover different records.

I also looked at the 669 test cases where all five adapters produced a number and the reference was numeric. BF16 averaged 1,182.31 kWh of absolute error on that shared subset. NF4 averaged 150.90 kWh. This comparison holds the cases fixed, though it excludes cases where any adapter failed to return an amount.

The scenario breakdown helped explain the scale. BF16 returned 41 wrong amounts on rollover cases. NF4 returned five. Rollovers accounted for 98.8% of BF16's total absolute error across its own numeric answers. A system can get many everyday subtractions right and still be a poor choice for a meter close to its limit.

## Did further training help?

I started three independent branches from the selected NF4 adapter. Each received 256 prompts derived from two phrasings of 128 additional training events. I gave each branch 32 optimizer steps. Equal steps still left different compute costs and different amounts of feedback.

- **Extra supervised fine-tuning** learned only the preferred command. This gave me a control for the extra exposure to the prompts.
- **[Direct Preference Optimization](https://arxiv.org/abs/2305.18290)** compared a chosen and a rejected command against the fixed NF4 reference. I used the sum of completion log probabilities, including the end token, with beta 0.1.
- **[Group Relative Policy Optimization](https://arxiv.org/abs/2402.03300)** sampled four commands per prompt and used the executor to score them. A correct result earned +1. An amount where a review was required earned −1. Invalid completions earned −0.5 and other errors earned zero.

| Configuration | Locked test | Stress | Invalid test outputs |
|---|---:|---:|---:|
| Base BF16 | 0% | 0% | 2,000 |
| BF16 LoRA | 66.35% | 36.75% | 329 |
| NF4 QLoRA | 63.85% | 35.875% | 392 |
| NF4 + extra SFT | 61.85% | 36.375% | 412 |
| NF4 + DPO | 57.35% | 32.625% | 543 |
| NF4 + GRPO | 62.90% | 35.625% | 377 |

The base model never satisfied the single-command interface on the test. Its score tells me how poorly the prompt alone worked with this executor. It cannot tell me how well the model can subtract.

GRPO fixed 88 errors made by NF4 and lost 107 answers NF4 had correct. That gave a difference of −0.95 points with a paired 95% interval of −2.30 to +0.40. Only 90 of 256 groups contained different rewards. The other groups offered no relative reward signal, although the divergence penalty could still contribute. I would inspect candidate diversity before spending more compute on longer training.

DPO had 543 invalid test outputs. I would look at malformed completions and the rejected examples together before drawing a conclusion about the objective. The extra SFT control also lost accuracy. No branch improved the starting model's test score in this run.

## The result that would stop me from deploying

A simple rule that took the absolute difference of the first two readings and flagged a missing reading scored 40% on both splits. On stress records, every learned configuration fell below it. That same rule would mishandle the very first example in this article.

There was another warning. All six configurations missed all 200 records in the dedicated reverse-wording test scenario. Those cases shared one sentence pattern. The pattern was a clear failure. Two hundred variations of its numbers gave me very little independent evidence about other ways a person could express the same idea.

My paired intervals used 2,000 resamples with seed 42, keeping both answers to each question together. They describe variation across these records. They do not capture new training seeds, and repeated templates can make the intervals too narrow for claims about new wording.

For the next evaluation I would collect fresh, independently authored phrasings, protect a new holdout, repeat the training across seeds and compare against a stronger rule-based parser. I would test a policy that asks for explicit rollover evidence whenever the reading decreases. I would measure how many false amounts it prevents and how many legitimate cases it sends to a person.

The question I would take into a design review is simple. If the next note looks like the one at the top of this article, what evidence should we require before we let a number leave the system?

## Inspect the work

The [interactive report](https://huggingface.co/spaces/mehmetyayla/sayac-tr) compares the six configurations. The [aggregate metrics](https://huggingface.co/spaces/mehmetyayla/sayac-tr/blob/v1.0.0/metrics.csv), [scenario counts](https://huggingface.co/spaces/mehmetyayla/sayac-tr/blob/v1.0.0/scenarios.csv), [paired comparisons](https://huggingface.co/spaces/mehmetyayla/sayac-tr/blob/v1.0.0/paired.csv) and [experiment settings](https://huggingface.co/spaces/mehmetyayla/sayac-tr/blob/v1.0.0/experiment.json) are available with the public code. The release contains synthetic illustrations and aggregate results. Raw held-out records, individual predictions and adapter weights remain outside the release.
