# experiments.md

## What I Built

An API that takes a patient's current radiology exam and their past exams, and predicts which past exams a radiologist would actually want to see. Not all prior exams are useful — a knee X-ray isn't helpful when reading a chest CT.

## Starting Point: Understanding the Data

I started by exploring the public eval data to understand what I was working with:
- 996 patient cases, 27,614 total prior studies to classify
- About 24% of priors are relevant, 76% are not
- Each study only has a description (like "CT CHEST WITH CONTRAST") and a date
- There are only 278 unique current study descriptions and 812 unique prior descriptions

The most important finding: I checked if the same pair of descriptions always gets the same label, and it does 98.8% of the time. That meant description alone is almost always enough — I don't need dates or patient history.

## Experiment 1: Predict Everything as "Not Relevant"

Since 76% of priors are not relevant, predicting false for everything gives 76.2% accuracy. This is the dumbest possible approach but it sets the floor.

**Result: 76.2%**

## Experiment 2: Body Region Keyword Matching

My first real approach. I built a dictionary that maps keywords in study descriptions to body regions. For example, "chest", "lung", "pulmonary" all map to the chest region. "brain", "head", "skull" map to head. Then I check: does the current study's region overlap with the prior study's region? If yes, predict relevant.

I also added cross-region relationships — cardiac studies are related to chest, kidney is related to abdomen, etc. And a laterality check for breast studies (left mammogram isn't relevant to right breast exam).

**Result: 90.1%**

That was a big jump from 76%, which told me body region overlap is the strongest signal.

## Experiment 3: Iterative Error Analysis (where most of the work happened)

I wrote a script that shows me every wrong prediction. Then I'd look at the patterns, fix the rules, and test again. I did about 8-10 rounds of this. Here's what I found and fixed:

### Substring Bugs (biggest wins)
- `"iac"` (internal auditory canal) was matching inside `"cardiac"` → added a space: `" iac"`. This alone fixed ~310 false positives.
- `"c spine"` (cervical spine) was matching inside `"thoracic spine"` → removed it since other keywords already cover cervical spine. Fixed ~55 false positives.
- `"l spine"` (lumbar spine) was matching inside `"cervical spine"` → same fix. 

These three tiny bugs were responsible for hundreds of errors. Finding them was the single most impactful thing I did.

### Region Separation
- Split "neck" into three sub-regions: general neck, soft tissue neck, and vascular (carotid). This stopped thyroid ultrasounds from matching cervical spine studies.
- Gave vascular doppler studies their own isolated regions so leg doppler wouldn't match knee X-rays.
- Separated DXA, scrotum, esophagram, and bladder into their own regions.

### Rule Refinements
- Cardiac echo/SPECT should NOT match a plain chest X-ray (different clinical context), but SHOULD match if both are CT/MRI
- Whole-body scans (PET-CT, bone scan) should only match CT/MRI studies, not X-rays
- Different spine levels (cervical, thoracic, lumbar) should NOT match each other
- "US head and neck" is a neck study, not a brain study — strip out head_brain region
- Chest X-ray should not match thoracic spine X-ray

**Result after all rule iterations: ~93.6%**

### The BFS Fix (biggest single jump)

One thing that had been quietly wrong the whole time: my `expand_regions` function only did **one hop** through the relationship graph. So if I said shoulder is related to upper_extremity, and upper_extremity is related to elbow_forearm, a shoulder study still wouldn't match a forearm study because that requires two hops.

This meant pairs like "XR SHOULDER RT" ↔ "XR FOREARM RT" were being missed entirely — the graph had the right relationships, the function just wasn't traversing far enough.

Switching to a proper BFS (keep a queue, visit all reachable neighbors) fixed this across the whole graph at once. It also picked up things I hadn't explicitly noticed, like head/brain ↔ cervical spine being reachable via the maxface region.

The accuracy jump was the biggest single change I made:

| Before BFS | After BFS |
|---|---|
| 93.3% | **95.70%** |
| FP = 1358 | FP = 590 |
| FN = 494 | FN = 597 |

FP dropped by ~800 cases. FN went up a bit (some chains that were previously blocked by the overlap check now pass, which lets a few isolation rules fire differently), but the net gain was large.

**Result after BFS fix: 95.70%**

## Experiment 4: LLM Classification (what didn't work)

I thought an LLM would do better since it understands medical terminology. I tried:
- Gemini Flash (free tier) — hit daily rate limits before finishing
- Groq/Llama 3.3 70B (free tier) — also hit rate limits
- Claude Sonnet via Anthropic API — worked but...

I sent all 12,462 unique description pairs to Claude Sonnet in batches of 200. It classified each pair as relevant or not.

**Result: 92.1% — worse than the heuristic.**

The LLM was getting basic cases right but making mistakes on edge cases where my rules had been specifically tuned. For example, it would say cardiac echo is relevant to chest X-ray (reasonable but wrong per the data), or that cervical spine is relevant to lumbar spine (anatomically related but not what radiologists want).

The tuned heuristic beat the LLM because I'd spent hours analyzing the specific error patterns in this dataset and building rules for them. The LLM has general medical knowledge but doesn't know the specific labeling preferences of whoever created this dataset.

## Final Architecture

I kept the heuristic as the main predictor and added the LLM as a fallback for study descriptions where the heuristic can't identify a body region (returns empty). This way:
- Known study types → fast heuristic lookup (96% accurate)
- Unknown study types → Claude Sonnet API call → fallback if that fails too

All results are cached by (current description, prior description) pair in a JSON file. The server loads this at startup, so most requests are just dictionary lookups with no computation.

## Code Structure

Once the keyword tables got big enough that I kept accidentally editing the wrong thing, I split them out. Here's how the code is organized:

**`config.py` holds all the region data.** REGION_KEYWORDS and RELATED_REGIONS live here, separate from the logic. predictor.py imports them. Easier to scan, easier to edit a keyword without touching any rules.

**`settings.py` for runtime config.** Model name, LLM on/off, cache file path all come from environment variables. Nothing is hardcoded inside functions — if you want to swap models or run without an API key, you set an env var.

**Regression tests in `tests/`.** 28 pytest tests covering the main rules. The point isn't full coverage — it's that the error analysis took a lot of rounds to get right, and I don't want a one-line keyword change to silently undo that. If a known-correct pair breaks, the test tells you before you run the full eval.

**`analyze_errors.py` sorts by frequency.** It now shows accuracy/precision/recall at the top, and ranks false positives and negatives by how many times each pair appears across all cases. A mismatch that shows up 12 times is a systematic gap worth fixing; one that shows up once might just be a weird edge case.

## What I'd Do Differently / Next Steps

1. **Train an actual classifier** — I have 27,614 labeled pairs. I could compute text similarity features (TF-IDF, sentence embeddings from BioBERT) between the current and prior descriptions and train a logistic regression or random forest. This would generalize better than keyword rules.

2. **Combine heuristic + LLM** — Instead of using one or the other, I could use both and take the majority vote, or use the heuristic when it's confident and the LLM when the heuristic is uncertain.

3. **Add date features** — Some of the label inconsistency comes from cases where patients have dozens of the same study type and only the recent ones are marked relevant. A "keep top 3 most recent per study type" rule could help with those.

4. **Use medical NLP** — Instead of manual keyword lists, use something like SciSpaCy or MedSpaCy to extract anatomical entities from study descriptions. Would catch weird abbreviations I'm currently missing.

5. **Spend more time on the LLM prompt** — My prompt was generic. I could have included specific examples of tricky cases from the error analysis, or done few-shot prompting with labeled examples from the training data.

6. **Actually talk to a radiologist** — Pretty much every rule I wrote is based on my own reasoning about what a radiologist would want. Some of it is probably wrong or too simplified. Like, I assumed cardiac echo is never relevant to a plain chest X-ray, but maybe a cardiologist reading a chest film actually does want to see the echo for context? I don't know — I never asked anyone. The eval data gives signal but it doesn't tell you *why* something is labeled relevant. Getting even one radiologist to walk through 20-30 of the edge cases would probably surface assumptions I've been getting wrong the whole time.

## Final Score

**95.70% on public eval** (26,427 / 27,614 correct)  
TP=5970  FP=590  FN=597  TN=20457
