import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import NUM_CLASSES, SEED, VAL_RATIO

def get_group_id(row):
    match = re.search(
        r"_g(\d+)_",
        row["video_name"]
    )

    if match is None:
        raise ValueError(
            f"Cannot extract group: {row['video_name']}"
        )

    return f"{row['tag']}_g{match.group(1)}"


def load_annotations(train_csv_path, test_csv_path):
    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)

    required = {"video_name", "tag"}

    for df in (train_df, test_df):
        if not required.issubset(df.columns):
            raise ValueError("Invalid CSV columns")

        df["tag"] = df["tag"].astype(str)

    classes = sorted(train_df["tag"].unique())

    if len(classes) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, "
            f"found {len(classes)}: {classes}"
        )

    class_to_idx = {
        name: idx
        for idx, name in enumerate(classes)
    }

    train_df["label"] = train_df["tag"].map(
        class_to_idx
    )

    test_df["label"] = test_df["tag"].map(
        class_to_idx
    )

    if test_df["label"].isna().any():
        raise ValueError(
            "Test contains classes absent from training"
        )

    train_df["group"] = train_df.apply(
        get_group_id, axis=1
    )

    test_df["group"] = test_df.apply(
        get_group_id, axis=1
    )

    overlap = (
        set(train_df["group"])
        & set(test_df["group"])
    )

    if overlap:
        raise ValueError(
            f"Train/test group leakage: {overlap}"
        )

    splitter = GroupShuffleSplit(
        n_splits=100,
        test_size=VAL_RATIO,
        random_state=SEED
    )

    train_idx, val_idx = None, None

    for candidate_train, candidate_val in splitter.split(
        train_df,
        train_df["label"],
        groups=train_df["group"]
    ):
        candidate_train_df = train_df.iloc[candidate_train]
        candidate_val_df = train_df.iloc[candidate_val]

        if (
            set(candidate_train_df["label"])
            == set(range(NUM_CLASSES))
            and
            set(candidate_val_df["label"])
            == set(range(NUM_CLASSES))
        ):
            train_idx = candidate_train
            val_idx = candidate_val
            break

    if train_idx is None:
        raise RuntimeError(
            "Could not find a group-aware split "
            "containing all classes in both partitions."
        )

    train_split = train_df.iloc[train_idx].reset_index(
        drop=True
    )

    val_split = train_df.iloc[val_idx].reset_index(
        drop=True
    )

    return (
        train_split,
        val_split,
        test_df.reset_index(drop=True),
        class_to_idx
    )
