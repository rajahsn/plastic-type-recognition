"""Project-wide constants."""

CLASS_NAMES = ["HDPE", "LDPA", "Other", "PET", "PP", "PS", "PVC"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {idx: name for name, idx in CLASS_TO_ID.items()}
RANDOM_SEED = 42
