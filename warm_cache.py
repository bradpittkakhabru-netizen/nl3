"""
Pre-warm the LLM cache by classifying all unique (current, prior) description
pairs from the public eval JSON. Run this ONCE before deploying.

Usage:
    export OPENROUTER_API_KEY="your-key-here"
    python warm_cache.py
"""

import json
import time
import logging
from pathlib import Path
from predictor import classify_with_llm, load_cache, save_cache, heuristic_predict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EVAL_FILE = Path(__file__).parent / "relevant_priors_public.json"


def main():
    data = json.loads(EVAL_FILE.read_text())
    cases = data["cases"]

    # Step 1: Collect all unique (current_desc, prior_desc) pairs
    # grouped by current description for efficient batching
    unique_pairs = {}  # curr_desc -> set of prior_descs
    for case in cases:
        curr = case["current_study"]["study_description"]
        if curr not in unique_pairs:
            unique_pairs[curr] = set()
        for prior in case["prior_studies"]:
            unique_pairs[curr].add(prior["study_description"])

    total_pairs = sum(len(v) for v in unique_pairs.values())
    logger.info(f"Found {len(unique_pairs)} unique current descriptions")
    logger.info(f"Found {total_pairs} unique (current, prior) pairs")

    # Step 2: Load existing cache and skip already-done pairs
    cache = load_cache()
    already_cached = sum(
        1
        for curr, priors in unique_pairs.items()
        for pd in priors
        if (curr, pd) in cache
    )
    remaining = total_pairs - already_cached
    logger.info(f"Already cached: {already_cached}/{total_pairs}")
    logger.info(f"Remaining: {remaining}")

    if remaining == 0:
        logger.info("Cache is complete! Nothing to do.")
        evaluate(data, cache)
        return

    # Step 3: Process each current description, batch its uncached priors
    processed = 0
    for curr_desc, prior_desc_set in unique_pairs.items():
        uncached = [pd for pd in prior_desc_set if (curr_desc, pd) not in cache]
        if not uncached:
            continue

        # Process in chunks of 200
        for start in range(0, len(uncached), 200):
            chunk = uncached[start:start + 200]
            logger.info(
                f"[{processed}/{remaining}] '{curr_desc[:50]}...' — {len(chunk)} priors"
            )

            results = classify_with_llm(curr_desc, chunk)

            for desc, pred in zip(chunk, results):
                cache[(curr_desc, desc)] = pred

            # Save after each batch so we don't lose progress if interrupted
            save_cache(cache)
            processed += len(chunk)

            # Pause to respect rate limits (20 requests/min for free tier)
            time.sleep(3)

    logger.info(f"Done! Total cached: {len(cache)}")
    evaluate(data, cache)


def evaluate(data, cache):
    """Check accuracy against the public eval ground truth."""
    truth_map = {
        (t["case_id"], t["study_id"]): t["is_relevant_to_current"]
        for t in data["truth"]
    }

    tp = fp = tn = fn = 0
    for case in data["cases"]:
        curr_desc = case["current_study"]["study_description"]
        for prior in case["prior_studies"]:
            key = (curr_desc, prior["study_description"])
            pred = cache.get(key, heuristic_predict(curr_desc, prior["study_description"]))
            label = truth_map[(case["case_id"], prior["study_id"])]

            if pred and label: tp += 1
            elif pred and not label: fp += 1
            elif not pred and label: fn += 1
            else: tn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total

    logger.info(f"\n{'='*50}")
    logger.info(f"PUBLIC EVAL RESULTS")
    logger.info(f"{'='*50}")
    logger.info(f"Accuracy:  {accuracy:.4f} ({tp+tn}/{total})")
    logger.info(f"Precision: {tp/(tp+fp):.4f}" if (tp+fp) else "Precision: N/A")
    logger.info(f"Recall:    {tp/(tp+fn):.4f}" if (tp+fn) else "Recall: N/A")
    logger.info(f"TP={tp} FP={fp} FN={fn} TN={tn}")
    logger.info(f"{'='*50}")


if __name__ == "__main__":
    main()