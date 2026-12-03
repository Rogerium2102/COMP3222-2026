from collections import Counter

from coursework3_setup import load_resample, DATASETS

display_names = {
    "DistalPhalanxOutlineAgeGroup": "Distal Phalanx Outline Age Group",
    "DistalPhalanxTW": "Distal Phalanx TW",
    "ECGFiveDays": "ECG Five Days",
    "FaceFour": "Face Four",
    "GunPoint": "Gun Point",
    "InsectWingbeatSound": "Insect Wingbeat Sound",
    "ItalyPowerDemand": "Italy Power Demand",
    "MoteStrain": "Mote Strain",
    "SmoothSubspace": "Smooth Subspace",
    "SonyAIBORobotSurface1": "Sony AIBO Robot Surface 1",
    "SonyAIBORobotSurface2": "Sony AIBO Robot Surface 2",
    "SyntheticControl": "Synthetic Control",
    "ToeSegmentation1": "Toe Segmentation",
    "TwoLeadECG": "Two Lead ECG"
}

for name in DATASETS:
    X_train, y_train, X_test, y_test = load_resample(name, 0)
    all_labels = list(y_train) + list(y_test)
    counts = Counter(all_labels)
    n_classes = len(counts)
    total = len(all_labels)
    n_attributes = X_train.shape[-1]

    sorted_classes = sorted(counts.keys(), key=lambda x: float(x) if x.lstrip('-').isdigit() else x)

    dist_str = " / ".join(
        f"{round(counts[c] / total * 100)}\\%" for c in sorted_classes
    )

    display_name = display_names.get(name, name)
    print(f"{display_name} & {n_attributes} & {len(y_train)} / {len(y_test)} & {n_classes} & {dist_str} & \\\\ \\hline")