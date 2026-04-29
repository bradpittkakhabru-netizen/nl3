import json
import time
import requests

EVAL_FILE = "relevant_priors_public.json"
ENDPOINT = "http://localhost:8000/predict"


def main():
    # Load the public eval data
    with open(EVAL_FILE) as f:
        data = json.load(f)

    # Build a lookup of correct answers
    truth_map = {
        (t["case_id"], t["study_id"]): t["is_relevant_to_current"]
        for t in data["truth"]
    }

    # Build the request payload (cases only, no truth)
    payload = {
        "challenge_id": data["challenge_id"],
        "schema_version": data["schema_version"],
        "cases": data["cases"],
    }

    total_priors = sum(len(c["prior_studies"]) for c in data["cases"])
    print(f"Sending {len(data['cases'])} cases with {total_priors} priors...")

    # Send to our server
    start = time.time()
    resp = requests.post(ENDPOINT, json=payload, timeout=400)
    elapsed = time.time() - start

    if resp.status_code != 200:
        print(f"ERROR: {resp.status_code} — {resp.text}")
        return

    result = resp.json()
    predictions = result["predictions"]
    print(f"Got {len(predictions)} predictions in {elapsed:.1f}s")

    # Score the predictions
    tp = fp = tn = fn = 0
    pred_map = {
        (p["case_id"], p["study_id"]): p["predicted_is_relevant"]
        for p in predictions
    }

    for key, label in truth_map.items():
        pred = pred_map.get(key)
        if pred is None:
            # Skipped prediction counts as wrong
            if label:
                fn += 1
            continue

        if pred and label:
            tp += 1
        elif pred and not label:
            fp += 1
        elif not pred and label:
            fn += 1
        else:
            tn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0

    print(f"\n{'='*40}")
    print(f"ACCURACY: {accuracy:.4f} ({tp + tn}/{total})")
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"Time: {elapsed:.1f}s")
    print(f"{'='*40}")


if __name__ == "__main__":
    main()