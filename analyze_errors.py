import json
import sys
from collections import Counter
from pathlib import Path
from predictor import heuristic_predict, classify_with_llm

EVAL_FILE = Path(__file__).parent / "relevant_priors_public.json"
TOP_N = 30
BATCH_SIZE = 50


def main():
    use_llm = "--llm" in sys.argv
    data = json.loads(EVAL_FILE.read_text())
    truth_map = {
        (t["case_id"], t["study_id"]): t["is_relevant_to_current"]
        for t in data["truth"]
    }

    fn_counts: Counter = Counter()
    fp_counts: Counter = Counter()
    tp = fp = tn = fn = 0
    total_cases = len(data["cases"])

    for ci, case in enumerate(data["cases"]):
        curr = case["current_study"]["study_description"]
        prior_descs = [p["study_description"] for p in case["prior_studies"]]

        if use_llm and prior_descs:
            preds = []
            for i in range(0, len(prior_descs), BATCH_SIZE):
                batch = prior_descs[i:i + BATCH_SIZE]
                preds.extend(classify_with_llm(curr, batch))
            if ci % 50 == 0:
                print(f"  [{ci+1}/{total_cases}]", flush=True)
        else:
            preds = [heuristic_predict(curr, pd) for pd in prior_descs]

        for prior, pred in zip(case["prior_studies"], preds):
            label = truth_map[(case["case_id"], prior["study_id"])]
            if label and pred:
                tp += 1
            elif not label and pred:
                fp += 1
                fp_counts[(curr, prior["study_description"])] += 1
            elif label and not pred:
                fn += 1
                fn_counts[(curr, prior["study_description"])] += 1
            else:
                tn += 1

    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall    = tp / (tp + fn) if (tp + fn) else 0

    mode = "LLM" if use_llm else "Heuristic"
    print(f"\n[{mode}] Accuracy:  {(tp+tn)/total:.4f}  ({tp+tn}/{total})")
    print(f"Precision: {precision:.4f}   Recall: {recall:.4f}")
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")

    print(f"\n=== FALSE NEGATIVES — top {TOP_N} by frequency ({len(fn_counts)} unique pairs) ===")
    for (curr, prior), count in fn_counts.most_common(TOP_N):
        print(f"  [{count}x]  CURR:  {curr}")
        print(f"         PRIOR: {prior}")
        print()

    print(f"\n=== FALSE POSITIVES — top {TOP_N} by frequency ({len(fp_counts)} unique pairs) ===")
    for (curr, prior), count in fp_counts.most_common(TOP_N):
        print(f"  [{count}x]  CURR:  {curr}")
        print(f"         PRIOR: {prior}")
        print()


if __name__ == "__main__":
    main()