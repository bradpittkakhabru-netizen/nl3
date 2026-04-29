"""
Region configuration for the radiology prior-relevance heuristic.

REGION_KEYWORDS  — maps each anatomical region to keyword fragments that
                   identify it in a study description (lowercase matching).
RELATED_REGIONS  — maps each region to the set of regions that are
                   clinically adjacent/related for relevance purposes.

Helper sets used by heuristic rules are defined at the bottom.
"""

REGION_KEYWORDS: dict[str, list[str]] = {
    "head_brain": [
        "head", "brain", "skull", "cranial", "intracranial", "orbit",
        "sella", "pituitary", " iac", "face", "facial", "sinus",
        "temporal", "cerebral", "brain perfusion",
        "datscan", "nm brain",
    ],
    "chest_thorax": [
        "chest", "lung", "thorax", "pulmonary", "mediastin",
        "ribs", "rib ", "perfusion scan", "pul perfusion",
        "v/q scan", "thoracentesis", "biopsy lung",
        "biopsy lymph node", "sternum", "cap(",
    ],
    "cardiac": [
        "cardiac", "heart", "coronary", "echo ", "tte", "tee",
        "myo perf", "myocard", "spect rest", "spect str",
        "stress test", "transthoracic", "transesophageal",
        "definity", "doppl complete", "mr cardiac", "ct ffr",
        "ct heart", "coronary calc",
        "angiogram cardiac", "angiogram, coronary",
        "angiogram, chest", "ct angio chest", "angio chest",
        "calcification study",
    ],
    "breast": [
        "breast", "mam ", "mamm", "mammog", "screener",
        "screening combo", "screen 3d", "r2 mammog",
        "digital screener", "screen bi", "screen rt", "screen lt",
        "diag 3d", "mam diag", "mam screen", "mam us",
        "us guide biopsy breast", "standard screening",
        "seed localization", "ultrasound bilat screen",
        "ultrasound bilat diag", "ultrasound rt diag",
        "ultrasound lt diag", "dx bilateral combo", "dx unilateral",
        "nm lymphocnt breast", "combohd", "screencombo",
        "fna rt", "fna lt", "biopsy us guide",
        "post bx unilateral", "post bx bilateral",
        "mam/tomo", "mammo ", "tomo dx", "tomo scrn",
        "screening w/cad", "screening w/ cad",
        "w/cad - g0202", "w/ cad/tomo",
        "breast specimen", "mam stereo",
        "lymph node biopsy",
    ],
    "abdomen": [
        "abdomen", "abdom", "abd ", "abd/", "abd_",
        "liver", "gallbladder", "pancrea", "spleen", "bowel",
        "mesentery", "urogram", "enterog", "colonog",
        "peritoneal", "drain peritoneal", "upper gi",
        "biopsy abdominl", "biopsy liver", "biopsy abdomen",
        "cholangio", "hepato", "abscess drainage",
        "abcess drainage", "cath change", "lumbar puncture",
        "gi series", "barium", "loopogram", "paracentesis",
        "nephrostomy",
    ],
    "kidney_urinary": [
        "kidney", "renal", "ureter", "urology",
        "renal colic", "ct urogram",
    ],
    "pelvis": [
        "pelvis", "pelvic", "prostate", "uterus", "ovary",
        "ovaries", "endovag", "rectum", "rectal", "transvag",
        "gyn", "ob us", "fetus",
    ],
    "bladder": ["bladder"],
    "spine_cervical": [
        "cervical spine", "c-spine",
        "cervicl spine", "cerv spine", "spine^cervical",
    ],
    "spine_thoracic": ["thoracic spine", "t-spine", "t spine"],
    "spine_lumbar":   ["lumbar spine", "l-spine", "lumbar"],
    "spine_general":  ["scoliosis"],
    "neck_soft":      ["soft tissue neck", "neck soft tissue"],
    "neck_vascular":  ["carotid", "transcranial doppler"],
    "neck":           ["neck", "thyroid", "parathyroid"],
    "maxface":        ["maxfacial", "maxillofacial", "mandible", "jaw", "tmj"],
    "shoulder":       ["shoulder", "clavicle"],
    "elbow_forearm":  ["elbow", "forearm"],
    "wrist_hand":     ["wrist", "hand", "finger", "thumb", "carpal"],
    "hip":            ["hip"],
    "knee":           ["knee"],
    "ankle_foot":     ["ankle", "foot", "toe", "calcan"],
    "femur_leg": [
        "femur", "thigh", "tibia", "fibula", "lower extrem",
        " le lt", " le rt", " le bi",
    ],
    "upper_extremity": [
        "upper extrem", "uppr", "humerus",
        " ue rt", " ue lt", " ue bi",
        "extremity nonvas",
    ],
    "scrotum":    ["scrotum", "scrotal", "testic"],
    "whole_body": [
        "pet-ct", "pet/ct", "pet^petct", "bone scan",
        "total body", "whole body", "skull to thigh",
        "skullbase_to_midthigh", "skull_to_thigh",
    ],
    "dxa":         ["dxa", "dexa", "bone density"],
    "vascular_le": [
        "venous doppler le", "us venous doppler le",
        "arterial imaging", "vas venous doppler le",
        "venous imaging", "dop left leg", "dop right leg",
    ],
    "vascular_ue": [
        "venous doppler ue", "vas venous doppler ue",
        "hemodial access",
    ],
    "esophagram": ["esophag"],
}

RELATED_REGIONS: dict[str, set[str]] = {
    "kidney_urinary":  {"abdomen"},
    "abdomen":         {"kidney_urinary", "pelvis", "bladder"},
    "pelvis":          {"abdomen", "bladder"},
    "bladder":         {"pelvis", "kidney_urinary"},
    "shoulder":        {"upper_extremity"},
    "upper_extremity": {"shoulder", "elbow_forearm"},
    "elbow_forearm":   {"upper_extremity", "wrist_hand"},
    "wrist_hand":      {"elbow_forearm"},
    "hip":             {"femur_leg"},
    "femur_leg":       {"hip", "knee", "ankle_foot"},
    "knee":            {"femur_leg"},
    "ankle_foot":      {"femur_leg"},
    "spine_general":   {"spine_cervical", "spine_thoracic", "spine_lumbar"},
    "spine_lumbar":    set(),
    "spine_thoracic":  set(),
    "neck":            {"spine_cervical", "neck_soft", "neck_vascular"},
    "neck_soft":       {"neck", "spine_cervical"},
    "neck_vascular":   {"neck"},
    "spine_cervical":  {"neck", "neck_soft"},
    "maxface":         {"head_brain", "spine_cervical"},
    "head_brain":      {"maxface"},
    "esophagram":      {"chest_thorax"},
    "chest_thorax":    set(),
}

# Regions that whole-body scans (PET-CT, bone scan) are relevant to.
BODY_REGIONS: frozenset[str] = frozenset({
    "chest_thorax", "cardiac", "abdomen", "kidney_urinary",
    "pelvis", "spine_cervical", "spine_thoracic", "spine_lumbar",
})

# Regions where laterality (left/right) governs cross-study relevance.
EXTREMITY_REGIONS: frozenset[str] = frozenset({
    "shoulder", "elbow_forearm", "wrist_hand", "hip",
    "knee", "ankle_foot", "femur_leg", "upper_extremity",
})

# Spine regions used to enforce "no cross-level" rule.
SPINE_REGIONS: frozenset[str] = frozenset({
    "spine_cervical", "spine_thoracic", "spine_lumbar",
})
