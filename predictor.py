import re
import json
import logging

from anthropic import Anthropic

from config import (
    REGION_KEYWORDS, RELATED_REGIONS,
    BODY_REGIONS, EXTREMITY_REGIONS, SPINE_REGIONS,
)
from settings import ANTHROPIC_API_KEY, LLM_ENABLED, LLM_MODEL, LLM_MAX_TOKENS, CACHE_FILE

logger = logging.getLogger(__name__)


def load_cache() -> dict:
    if CACHE_FILE.exists():
        raw = json.loads(CACHE_FILE.read_text())
        cache = {tuple(k.split("|||")): v for k, v in raw.items()}
        logger.info(f"Loaded {len(cache)} cached pairs")
        return cache
    return {}


def save_cache(cache: dict):
    raw = {"|||".join(k): v for k, v in cache.items()}
    CACHE_FILE.write_text(json.dumps(raw))
    logger.info(f"Saved {len(cache)} cached pairs")


CACHE = load_cache()


def get_regions(desc: str) -> set:
    d = desc.lower()
    regions = set()
    for region, keywords in REGION_KEYWORDS.items():
        for kw in keywords:
            if kw in d:
                regions.add(region)
                break
    return regions


def expand_regions(regions: set) -> set:
    """BFS over RELATED_REGIONS so multi-hop chains (e.g. shoulder→forearm) resolve."""
    expanded = set(regions)
    queue = list(regions)
    while queue:
        for neighbor in RELATED_REGIONS.get(queue.pop(), set()):
            if neighbor not in expanded:
                expanded.add(neighbor)
                queue.append(neighbor)
    return expanded


def get_laterality(desc: str) -> set:
    d = desc.upper()
    sides = set()
    if re.search(r"\bRT\b|\bRIGHT\b", d):
        sides.add("R")
    if re.search(r"\bLT\b|\bLEFT\b", d):
        sides.add("L")
    if re.search(r"\bBI\b|\bBILAT\b|\bBILATERAL\b", d):
        sides.update(["R", "L"])
    return sides


def heuristic_predict(curr_desc: str, prior_desc: str) -> bool:
    cd = curr_desc.lower().strip()
    pd = prior_desc.lower().strip()

    # Rule 1: Exact match
    if cd == pd:
        return True

    curr_regions = get_regions(curr_desc)
    prior_regions = get_regions(prior_desc)
    
    # Rule 1b: "head and neck" soft tissue studies are neck, not brain
    if "head and neck" in cd:
        curr_regions = curr_regions - {"head_brain"}
    if "head and neck" in pd:
        prior_regions = prior_regions - {"head_brain"}

    # Rule 2: Whole body scans — relevant to torso CT/MRI, not XR
    if "whole_body" in prior_regions:
        if "whole_body" in curr_regions:
            return True
        if curr_regions & BODY_REGIONS:
            is_ct_mri = "ct " in cd or "mri " in cd or "mr " in cd
            if is_ct_mri:
                return True
        return False
    if "whole_body" in curr_regions:
        if prior_regions & BODY_REGIONS:
            is_ct_mri = "ct " in pd or "mri " in pd or "mr " in pd
            if is_ct_mri:
                return True
        return False

    # Rule 3: DXA is isolated
    if "dxa" in curr_regions or "dxa" in prior_regions:
        return "dxa" in curr_regions and "dxa" in prior_regions

    # Rule 4: Vascular LE — only matches other vascular LE
    if "vascular_le" in curr_regions or "vascular_le" in prior_regions:
        return "vascular_le" in curr_regions and "vascular_le" in prior_regions

    # Rule 5: Vascular UE — only matches other vascular UE
    if "vascular_ue" in curr_regions or "vascular_ue" in prior_regions:
        return "vascular_ue" in curr_regions and "vascular_ue" in prior_regions

    if not curr_regions or not prior_regions:
        return False

    curr_expanded = expand_regions(curr_regions)

    # Rule 6: Check region overlap
    if not (curr_expanded & prior_regions):
        return False

    # Rule 7: Cardiac is NOT relevant to plain chest and vice versa
    # EXCEPTION: allow if both are CT/MRI studies
    if "cardiac" in prior_regions and "chest_thorax" in curr_regions:
        if "cardiac" not in curr_regions and "chest_thorax" not in prior_regions:
            both_ct_mri = ("ct " in cd or "mri " in cd or "mr " in cd) and \
                          ("ct " in pd or "mri " in pd or "mr " in pd)
            if not both_ct_mri:
                return False
    if "cardiac" in curr_regions and "chest_thorax" in prior_regions:
        if "chest_thorax" not in curr_regions and "cardiac" not in prior_regions:
            both_ct_mri = ("ct " in cd or "mri " in cd or "mr " in cd) and \
                          ("ct " in pd or "mri " in pd or "mr " in pd)
            if not both_ct_mri:
                return False

    # Rule 8: Laterality for breast
    if "breast" in curr_regions and "breast" in prior_regions:
        curr_lat = get_laterality(curr_desc)
        prior_lat = get_laterality(prior_desc)
        if curr_lat and prior_lat and not (curr_lat & prior_lat):
            return False

    # Rule 9: Laterality for extremities
    if curr_regions & EXTREMITY_REGIONS and prior_regions & EXTREMITY_REGIONS:
        curr_lat = get_laterality(curr_desc)
        prior_lat = get_laterality(prior_desc)
        if curr_lat and prior_lat and not (curr_lat & prior_lat):
            return False

    # Rule 10: Different spine levels — only adjacent levels match
    curr_spine = curr_regions & SPINE_REGIONS
    prior_spine = prior_regions & SPINE_REGIONS
    if curr_spine and prior_spine and not (curr_spine & prior_spine):
        if "spine_general" not in curr_regions and "spine_general" not in prior_regions:
            curr_spine_expanded = set()
            for s in curr_spine:
                curr_spine_expanded.update(RELATED_REGIONS.get(s, set()) & SPINE_REGIONS)
            if not (curr_spine_expanded & prior_spine):
                return False

    # Rule 11: Pelvis-only ↔ abdomen-only don't cross-match
    if "pelvis" in prior_regions and "abdomen" in curr_regions:
        if "pelvis" not in curr_regions and "abdomen" not in prior_regions:
            return False
    if "pelvis" in curr_regions and "abdomen" in prior_regions:
        if "abdomen" not in curr_regions and "pelvis" not in prior_regions:
            return False

    # Rule 12: Head/brain ↔ neck — only via carotid/vascular
    if "head_brain" in curr_regions and "neck" in prior_regions:
        if "neck_vascular" not in prior_regions and "head_brain" not in prior_regions:
            if "neck" not in curr_regions:
                return False
    if "neck" in curr_regions and "head_brain" in prior_regions:
        if "neck_vascular" not in curr_regions and "neck" not in prior_regions:
            if "head_brain" not in curr_regions:
                return False

    # Rule 13: Thyroid/plain neck ↔ cervical spine — don't match
    if "neck" in curr_regions and "spine_cervical" in prior_regions:
        if "neck_soft" not in curr_regions and "spine_cervical" not in curr_regions:
            if "neck_vascular" not in curr_regions:
                return False
    if "spine_cervical" in curr_regions and "neck" in prior_regions:
        if "neck_soft" not in prior_regions and "spine_cervical" not in prior_regions:
            if "neck_vascular" not in prior_regions:
                return False

    # Rule 14: Chest ↔ thoracic spine — don't match
    if "chest_thorax" in curr_regions and "spine_thoracic" in prior_regions:
        if "chest_thorax" not in prior_regions and "spine_thoracic" not in curr_regions:
            return False
    if "spine_thoracic" in curr_regions and "chest_thorax" in prior_regions:
        if "spine_thoracic" not in prior_regions and "chest_thorax" not in curr_regions:
            return False

    # Rule 15: Head/brain ↔ maxface — don't cross-match
    if "maxface" in curr_regions and "head_brain" in prior_regions:
        if "maxface" not in prior_regions and "head_brain" not in curr_regions:
            return False
    if "head_brain" in curr_regions and "maxface" in prior_regions:
        if "head_brain" not in prior_regions and "maxface" not in curr_regions:
            return False

    # Rule 16: Scrotum isolated
    if "scrotum" in curr_regions:
        if "scrotum" not in prior_regions:
            return False
    if "scrotum" in prior_regions:
        if "scrotum" not in curr_regions:
            return False

    # Rule 17: Neck vascular ↔ head — only match if both are angio/vascular
    if "neck_vascular" in curr_regions and "head_brain" in prior_regions:
        if "neck_vascular" not in prior_regions and "head_brain" not in curr_regions:
            both_angio = ("angio" in cd or "carotid" in cd or "transcranial" in cd) and \
                         ("angio" in pd or "carotid" in pd or "transcranial" in pd)
            if not both_angio:
                return False
    if "head_brain" in curr_regions and "neck_vascular" in prior_regions:
        if "head_brain" not in prior_regions and "neck_vascular" not in curr_regions:
            both_angio = ("angio" in cd or "carotid" in cd or "transcranial" in cd) and \
                         ("angio" in pd or "carotid" in pd or "transcranial" in pd)
            if not both_angio:
                return False

    return True


SYSTEM_PROMPT = """You are a radiology relevance classifier. Given a current radiology study and a list of prior studies, decide which priors a radiologist would want to see when reading the current study.

Return true if the prior is RELEVANT, false if NOT.

## CORE PRINCIPLE
Two studies are relevant if they image the SAME or OVERLAPPING anatomical region, regardless of modality (CT, MRI, XR, US are all interchangeable for relevance). The question is: "Would a radiologist reading the current study benefit from seeing this prior?"

## RULES — apply in order:

1. SAME REGION = RELEVANT. If both studies target the same body part, they are relevant. Examples: CT chest ↔ XR chest, MRI brain ↔ CT head, US abdomen ↔ CT abdomen.

2. LATERALITY MATTERS for paired organs. LEFT knee is NOT relevant to RIGHT knee. LEFT breast is NOT relevant to RIGHT breast. Bilateral matches either side. Watch for abbreviations: RT=right, LT/LFT=left, BI/BILAT=bilateral.

3. CARDIAC studies (echo, TTE, TEE, stress test, SPECT, myocardial perfusion) ARE RELEVANT to CT/MRI chest studies. Cardiac studies are NOT relevant to plain chest X-rays (XR chest, chest 1-view, chest 2-view frontal).

4. THORACIC SPINE ↔ CHEST are RELEVANT to each other (all modalities). The thoracic spine is within the chest field of view.

5. LUMBAR SPINE ↔ ABDOMEN are RELEVANT. The lumbar spine is visible on abdominal imaging.

6. CT ANGIO CHEST (pulmonary embolism study) is NOT relevant to plain chest X-ray. It IS relevant to other CT/MRI chest studies.

7. CERVICAL SPINE ↔ HEAD/BRAIN: relevant ONLY when both are CT or MRI. Not relevant when one is plain XR.

8. CAROTID/NECK VASCULAR ↔ HEAD/BRAIN: relevant ONLY when both are CT/MRI (e.g., CT angio carotid ↔ CT angio head = relevant). Carotid ultrasound or transcranial doppler ↔ CT/MRI head = NOT relevant.

9. EEG is a BRAIN study. Relevant to other brain/head imaging (CT head, MRI brain, CT angio head, CT brain perfusion, CT angio carotid).

10. SPINE LEVELS: Adjacent levels are relevant (cervical↔thoracic, thoracic↔lumbar). Non-adjacent levels are NOT (cervical↔lumbar). Scoliosis surveys are relevant to ALL spine levels AND chest.

11. ABDOMEN and PELVIS are related but NOT interchangeable:
    - "CT abdomen/pelvis" or "CT abd/pel" covers BOTH → relevant to abdomen AND pelvis studies.
    - Pure "abdomen" study is NOT relevant to pure "pelvis" study and vice versa.
    - BUT abdomen IS relevant to kidney/renal studies.

12. WHOLE-BODY SCANS (PET/CT, PET-CT): relevant to CT/MRI of torso regions (chest, abdomen, pelvis, spine). NOT relevant to plain X-rays.

13. BONE SCAN: relevant ONLY to other bone scans or PET/CT. NOT relevant to MRI/CT of specific regions.

14. DXA/DEXA (bone density): relevant ONLY to other DXA/DEXA studies.

15. VASCULAR DOPPLER studies of extremities (venous doppler LE/UE): relevant ONLY to other vascular doppler of the SAME extremity type.

16. SCROTUM/TESTICULAR: relevant ONLY to other scrotal/testicular studies.

17. HEAD/BRAIN ↔ NECK (thyroid, general neck): NOT relevant. These are different clinical domains.

18. HEAD/BRAIN ↔ MAXILLOFACIAL (jaw, TMJ, mandible): NOT relevant. Different clinical focus.

19. PLAIN XR studies with very generic descriptions like just "Abdomen" or "Pelvic" or "Chest" (single word, no modality specified) — these are simple plain films. They ARE relevant to other same-region studies.

20. EXTREMITY regions are related by anatomical chain: shoulder↔upper extremity↔elbow/forearm↔wrist/hand, hip↔femur/thigh↔knee↔ankle/foot. Same-side only.

21. CT guided FNA/biopsy without a body part specified is AMBIGUOUS — default to relevant if the prior is chest CT (common biopsy target).

22. ESOPHAGRAM/BARIUM SWALLOW is relevant to chest studies.

## OUTPUT FORMAT
Respond with ONLY a JSON array of booleans, one per prior study. Example: [true, false, true]
Do NOT include any explanation or markdown formatting."""


def classify_with_llm(curr_desc: str, prior_descs: list[str]) -> list[bool]:
    if not LLM_ENABLED:
        return [heuristic_predict(curr_desc, pd) for pd in prior_descs]

    numbered = "\n".join(f"  {i+1}. {d}" for i, d in enumerate(prior_descs))
    user_msg = f"Current study: {curr_desc}\n\nPrior studies:\n{numbered}"

    try:
        client = Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=LLM_MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        text = response.content[0].text.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        results = json.loads(text)
        if isinstance(results, list) and len(results) == len(prior_descs):
            return [bool(r) for r in results]
        logger.warning(f"LLM returned {len(results)} vs {len(prior_descs)} expected")
    except Exception as e:
        logger.error(f"LLM call failed: {e}")

    return [heuristic_predict(curr_desc, pd) for pd in prior_descs]


def predict_case(curr_desc: str, priors: list[dict]) -> list[dict]:
    global CACHE
    results = [None] * len(priors)
    uncached_indices = []
    uncached_descs = []

    for i, prior in enumerate(priors):
        key = (curr_desc, prior["study_description"])
        if key in CACHE:
            results[i] = {
                "study_id": prior["study_id"],
                "predicted_is_relevant": CACHE[key],
            }
        else:
            uncached_indices.append(i)
            uncached_descs.append(prior["study_description"])

    if uncached_descs:
        llm_results = classify_with_llm(curr_desc, uncached_descs)

        for idx, desc, pred in zip(uncached_indices, uncached_descs, llm_results):
            CACHE[(curr_desc, desc)] = pred
            results[idx] = {
                "study_id": priors[idx]["study_id"],
                "predicted_is_relevant": pred,
            }

        save_cache(CACHE)

    return results