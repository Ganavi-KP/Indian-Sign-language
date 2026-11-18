import os
import pandas as pd

# ------------------------------------------------
# PROJECT FOLDER
# ------------------------------------------------

base_dir = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

dataset_folder = os.path.join(
    base_dir,
    "dataset"
)

output_file = os.path.join(
    dataset_folder,
    "isl_landmarks.csv"
)


# ------------------------------------------------
# DATASETS TO COMBINE
# ------------------------------------------------

all_data = []

print("--------------------------------")
print("Combining datasets...")
print("--------------------------------")


for file in os.listdir(dataset_folder):

    # Read only CSV files
    if file.endswith(".csv"):

        # IMPORTANT:
        # Do not read the already combined file
        if file.lower() == "isl_landmarks.csv":
            continue

        file_path = os.path.join(
            dataset_folder,
            file
        )

        try:

            df = pd.read_csv(
                file_path,
                header=None,
                dtype=str,
                low_memory=False,
            )

            # Make sure the file has
            # 63 landmarks + 1 label
            if df.shape[1] != 64:

                print(
                    f"Skipped {file} - "
                    f"expected 64 columns, "
                    f"found {df.shape[1]}"
                )

                continue

            # Validate all 63 landmark columns before adding this file. A
            # single text corruption such as "-1.7co..." must not make the
            # combined dataset unusable for training.
            numeric_features = df.iloc[:, :-1].apply(
                pd.to_numeric,
                errors="coerce",
            )
            invalid_feature_rows = numeric_features.isna().any(axis=1)
            empty_label_rows = df.iloc[:, -1].isna() | (
                df.iloc[:, -1].astype(str).str.strip() == ""
            )
            invalid_rows = invalid_feature_rows | empty_label_rows

            if invalid_rows.any():
                invalid_indexes = (df.index[invalid_rows] + 1).tolist()
                print(
                    f"Skipped {int(invalid_rows.sum())} invalid row(s) in "
                    f"{file}; CSV row(s): {invalid_indexes}"
                )
                df = df.loc[~invalid_rows].copy()

            if df.empty:
                print(f"Skipped {file} - no valid rows remain")
                continue

            all_data.append(df)

            print(
                f"Added: {file:<20} "
                f"Samples: {len(df)}"
            )

        except Exception as e:

            print(
                f"Error reading {file}: {e}"
            )


# ------------------------------------------------
# CHECK DATA
# ------------------------------------------------

if len(all_data) == 0:

    print("\nNo valid CSV files found!")

    exit()


# ------------------------------------------------
# COMBINE ALL DATA
# ------------------------------------------------

combined = pd.concat(
    all_data,
    ignore_index=True
)


# ------------------------------------------------
# REMOVE DUPLICATES
# ------------------------------------------------

before = len(combined)

combined = combined.drop_duplicates()

after = len(combined)

print("\nDuplicate rows removed:",
      before - after)


# ------------------------------------------------
# SHUFFLE DATA
# ------------------------------------------------

combined = combined.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ------------------------------------------------
# SAVE COMBINED DATASET
# ------------------------------------------------

combined.to_csv(
    output_file,
    header=False,
    index=False
)


# ------------------------------------------------
# SHOW LABELS
# ------------------------------------------------

labels = combined.iloc[:, -1].unique()

print("\n--------------------------------")
print("Dataset Combined Successfully!")
print("--------------------------------")

print(
    "Total Samples:",
    combined.shape[0]
)

print(
    "Total Columns:",
    combined.shape[1]
)

print(
    "Total Classes:",
    len(labels)
)

print("\nClasses:")

for label in sorted(labels):

    count = (
        combined.iloc[:, -1] == label
    ).sum()

    print(
        f"{label:<15} : {count} samples"
    )

print("\nSaved as:")
print(output_file)

print("--------------------------------")
