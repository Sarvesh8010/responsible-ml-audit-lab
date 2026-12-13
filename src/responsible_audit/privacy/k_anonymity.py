
# from pathlib import Path

# import matplotlib
# matplotlib.use("Agg")

# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd

# from responsible_audit.preprocessing.preprocessor import (
#     load_data,
#     extract_sensitive_features,
# )


# def create_age_groups(age, interval):
#     """Generalise age into intervals of a specified width."""

#     lower = (age // interval) * interval
#     upper = lower + interval - 1

#     return f"{lower}-{upper}"


# def calculate_equivalence_classes(data):
#     """Calculate the size of each equivalence class."""

#     return (
#         data.groupby(
#             ["age_group", "gender"],
#             observed=True,
#         )
#         .size()
#         .reset_index(name="Class Size")
#     )


# def calculate_k_anonymity(data):
#     """Calculate k-anonymity statistics."""

#     equivalence_classes = calculate_equivalence_classes(data)

#     minimum_class_size = equivalence_classes[
#         "Class Size"
#     ].min()

#     violating_classes = equivalence_classes[
#         equivalence_classes["Class Size"] < 5
#     ]

#     violating_records = violating_classes[
#         "Class Size"
#     ].sum()

#     return {
#         "Minimum K": int(minimum_class_size),
#         "Number of Equivalence Classes": len(equivalence_classes),
#         "Classes Below K=5": len(violating_classes),
#         "Records in Classes Below K=5": int(violating_records),
#         "K=5 Satisfied": minimum_class_size >= 5,
#     }


# def run_k_anonymity():

#     print("\n========== K-ANONYMITY PRIVACY AUDIT ==========")

#     # Load original dataset.
#     features, targets = load_data()

#     sensitive = extract_sensitive_features(features)

#     # Construct the quasi-identifier dataset.
#     privacy_data = pd.DataFrame({
#         "age": features["Attribute13"].astype(int),
#         "gender": sensitive["gender"].values,
#     })

#     print("\nOriginal quasi-identifiers:")
#     print(privacy_data.head())

#     # Different age generalisation levels.
#     generalisation_levels = [1, 5, 10, 20]

#     results = []
#     equivalence_results = []

#     for interval in generalisation_levels:

#         transformed = privacy_data.copy()

#         if interval == 1:
#             transformed["age_group"] = (
#                 transformed["age"].astype(str)
#             )
#         else:
#             transformed["age_group"] = transformed[
#                 "age"
#             ].apply(
#                 lambda age: create_age_groups(
#                     age,
#                     interval,
#                 )
#             )

#         # Retain only the generalised quasi-identifiers.
#         transformed = transformed[
#             ["age_group", "gender"]
#         ]

#         statistics = calculate_k_anonymity(
#             transformed
#         )

#         statistics["Age Generalisation Interval"] = (
#             f"{interval} year(s)"
#         )

#         results.append(statistics)

#         equivalence_classes = calculate_equivalence_classes(
#             transformed
#         )

#         equivalence_classes[
#             "Age Generalisation Interval"
#         ] = f"{interval} year(s)"

#         equivalence_results.append(
#             equivalence_classes
#         )

#         print(
#             f"\nAge generalisation: {interval} year(s)"
#         )

#         for key, value in statistics.items():
#             print(f"{key}: {value}")

#     # Also evaluate the project's broader age categories.
#     blueprint_groups = pd.DataFrame({
#         "age_group": sensitive["age_group"].values,
#         "gender": sensitive["gender"].values,
#     })

#     blueprint_statistics = calculate_k_anonymity(
#         blueprint_groups
#     )

#     blueprint_statistics[
#         "Age Generalisation Interval"
#     ] = "Blueprint age bands"

#     results.append(blueprint_statistics)

#     blueprint_classes = calculate_equivalence_classes(
#         blueprint_groups
#     )

#     blueprint_classes[
#         "Age Generalisation Interval"
#     ] = "Blueprint age bands"

#     equivalence_results.append(
#         blueprint_classes
#     )

#     # Consolidate results.
#     results_df = pd.DataFrame(results)

#     equivalence_df = pd.concat(
#         equivalence_results,
#         ignore_index=True,
#     )

#     output_dir = Path(
#         "results/privacy/k_anonymity"
#     )

#     output_dir.mkdir(
#         parents=True,
#         exist_ok=True,
#     )

#     results_df.to_csv(
#         output_dir / "k_anonymity_summary.csv",
#         index=False,
#     )

#     equivalence_df.to_csv(
#         output_dir / "equivalence_class_sizes.csv",
#         index=False,
#     )

#     # Plot minimum k for each generalisation level.
#     plt.figure(figsize=(10, 6))

#     plt.bar(
#         results_df["Age Generalisation Interval"],
#         results_df["Minimum K"],
#     )

#     plt.axhline(
#         5,
#         linestyle="--",
#         label="Minimum K = 5",
#     )

#     plt.title("K-Anonymity Under Different Age Generalisation Levels")
#     plt.xlabel("Age Generalisation")
#     plt.ylabel("Minimum Equivalence Class Size")
#     plt.legend()
#     plt.tight_layout()

#     plt.savefig(
#         output_dir / "k_anonymity_comparison.png",
#         dpi=300,
#         bbox_inches="tight",
#     )

#     plt.close()

#     print("\n========== K-ANONYMITY AUDIT COMPLETED ==========")

#     print("\nSummary:")
#     print(
#         results_df[
#             [
#                 "Age Generalisation Interval",
#                 "Minimum K",
#                 "Number of Equivalence Classes",
#                 "Classes Below K=5",
#                 "K=5 Satisfied",
#             ]
#         ].to_string(index=False)
#     )

#     print("\nSaved files:")
#     print("- k_anonymity_summary.csv")
#     print("- equivalence_class_sizes.csv")
#     print("- k_anonymity_comparison.png")


# if __name__ == "__main__":
#     run_k_anonymity()


from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from responsible_audit.preprocessing.preprocessor import (
    load_data,
    extract_sensitive_features,
)


K_THRESHOLD = 5
AGE_INTERVALS = [5, 10, 20]


def generalise_age(age, interval):
    """Replace exact age with the interval containing that age."""
    lower = (int(age) // interval) * interval
    upper = lower + interval - 1
    return f"{lower}-{upper}"


def generalise_employment(value):
    """Combine German Credit employment-duration categories."""
    mapping = {
        "A71": "Unemployed_or_under_1_year",
        "A72": "Unemployed_or_under_1_year",
        "A73": "1_to_under_4_years",
        "A74": "4_or_more_years",
        "A75": "4_or_more_years",
    }
    value = str(value)
    if value not in mapping:
        raise ValueError(
            f"Unexpected Attribute7 employment category: {value}"
        )
    return mapping[value]


def calculate_equivalence_classes(data):
    """Count records sharing the same quasi-identifier combination."""
    qi_columns = [
        "age_group",
        "employment_group",
        "gender",
    ]
    return (
        data.groupby(qi_columns, dropna=False, observed=True)
        .size()
        .reset_index(name="Class Size")
    )


def calculate_k_anonymity(data):
    """Summarise k-anonymity before or after suppression."""
    if data.empty:
        return {
            "Minimum K": 0,
            "Number of Equivalence Classes": 0,
            "Classes Below K=5": 0,
            "Records in Classes Below K=5": 0,
            "K=5 Satisfied": False,
        }

    classes = calculate_equivalence_classes(data)
    minimum_k = int(classes["Class Size"].min())
    violating = classes[classes["Class Size"] < K_THRESHOLD]

    return {
        "Minimum K": minimum_k,
        "Number of Equivalence Classes": int(len(classes)),
        "Classes Below K=5": int(len(violating)),
        "Records in Classes Below K=5": int(violating["Class Size"].sum()),
        "K=5 Satisfied": minimum_k >= K_THRESHOLD,
    }


def calculate_information_loss(original, age_interval, retained_mask):
    """
    Estimate information loss for this release transformation.

    Age loss is the average normalised distance from exact age to the
    midpoint of its released age interval. Suppression loss is the
    fraction of records removed. These are transparent project-level
    indicators, not a universal information-theoretic measure.
    """
    released_original = original.loc[retained_mask]

    if released_original.empty:
        age_loss = np.nan
    else:
        age = released_original["age"].astype(float)
        midpoint = (
            (age // age_interval) * age_interval
            + (age_interval - 1) / 2
        )
        age_loss = float(
            (age - midpoint).abs().mean()
            / max(float(original["age"].max() - original["age"].min()), 1.0)
        )

    suppression_rate = 1.0 - (
        int(retained_mask.sum()) / max(len(original), 1)
    )

    return age_loss, suppression_rate


def run_k_anonymity():
    print("\\n========== K-ANONYMITY PRIVACY AUDIT ==========")

    features, _ = load_data()
    sensitive = extract_sensitive_features(features)

    # This is a separate privacy-release copy. The source data used by
    # preprocessing and model training is never modified.
    original = pd.DataFrame({
        "age": features["Attribute13"].astype(int).to_numpy(),
        "employment": features["Attribute7"].astype(str).to_numpy(),
        "gender": sensitive["gender"].astype(str).to_numpy(),
    })

    original["employment_group"] = original["employment"].apply(
        generalise_employment
    )

    print(f"Original records available for release audit: {len(original)}")
    print("Quasi-identifiers: age, employment duration, gender")

    summary_rows = []
    class_rows = []
    export_dir = Path("results/privacy/k_anonymity")
    export_dir.mkdir(parents=True, exist_ok=True)

    for interval in AGE_INTERVALS:
        transformed = pd.DataFrame({
            "age_group": original["age"].apply(
                lambda age: generalise_age(age, interval)
            ),
            "employment_group": original["employment_group"],
            "gender": original["gender"],
        })

        before_stats = calculate_k_anonymity(transformed)

        # Suppress complete equivalence classes smaller than k.
        class_sizes = calculate_equivalence_classes(transformed)
        safe_classes = class_sizes.loc[
            class_sizes["Class Size"] >= K_THRESHOLD,
            ["age_group", "employment_group", "gender"],
        ]
        safe_keys = set(map(tuple, safe_classes.to_numpy()))
        row_keys = list(map(tuple, transformed.to_numpy()))
        retained_mask = pd.Series(
            [key in safe_keys for key in row_keys],
            index=transformed.index,
        )

        released = transformed.loc[retained_mask].copy()
        after_stats = calculate_k_anonymity(released)
        age_loss, suppression_rate = calculate_information_loss(
            original, interval, retained_mask
        )

        label = f"{interval}-year age bands"

        summary_rows.append({
            "Age Generalisation": label,
            "Records Before Suppression": len(transformed),
            "Minimum K Before Suppression": before_stats["Minimum K"],
            "Classes Below K=5 Before Suppression": before_stats[
                "Classes Below K=5"
            ],
            "Records Released": len(released),
            "Records Suppressed": int((~retained_mask).sum()),
            "Suppression Rate": suppression_rate,
            "Minimum K After Suppression": after_stats["Minimum K"],
            "K=5 Satisfied After Suppression": after_stats["K=5 Satisfied"],
            "Normalised Age Information Loss": age_loss,
        })

        before_classes = calculate_equivalence_classes(transformed)
        before_classes["Age Generalisation"] = label
        before_classes["Stage"] = "Before suppression"
        class_rows.append(before_classes)

        if not released.empty:
            after_classes = calculate_equivalence_classes(released)
            after_classes["Age Generalisation"] = label
            after_classes["Stage"] = "After suppression"
            class_rows.append(after_classes)

        # Export only the transformed, retained quasi-identifiers.
        # Exact age, original employment code and model data are excluded.
        released.to_csv(
            export_dir / f"anonymised_release_age_{interval}.csv",
            index=False,
        )

        print(f"\\n{label}")
        print(f"Records released: {len(released)} / {len(original)}")
        print(f"Suppression rate: {suppression_rate:.3f}")
        print(f"Minimum k after suppression: {after_stats['Minimum K']}")
        print(f"K=5 satisfied: {after_stats['K=5 Satisfied']}")

    summary_df = pd.DataFrame(summary_rows)
    classes_df = pd.concat(class_rows, ignore_index=True)

    summary_df.to_csv(
        export_dir / "k_anonymity_summary.csv",
        index=False,
    )
    classes_df.to_csv(
        export_dir / "equivalence_class_sizes.csv",
        index=False,
    )

    # Compact comparison: suppression required and information lost.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(
        summary_df["Age Generalisation"],
        summary_df["Suppression Rate"],
    )
    axes[0].set_title("Record Suppression by Generalisation Level")
    axes[0].set_ylabel("Fraction of records suppressed")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(
        summary_df["Age Generalisation"],
        summary_df["Normalised Age Information Loss"],
    )
    axes[1].set_title("Age Information Loss")
    axes[1].set_ylabel("Normalised mean age deviation")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(
        export_dir / "k_anonymity_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("\\n========== K-ANONYMITY AUDIT COMPLETED ==========")
    print(summary_df.to_string(index=False))
    print("\\nSaved outputs in:", export_dir)


if __name__ == "__main__":
    run_k_anonymity()
