import pandas as pd
import os

# === 1. Load demo data ===
base_path = r"{PATH}\mimic-iv-clinical-database-demo-2.2"

patients    = pd.read_csv(os.path.join(base_path, "hosp", "patients.csv"))
diagnoses   = pd.read_csv(os.path.join(base_path, "hosp", "diagnoses_icd.csv"))
icd_dict    = pd.read_csv(os.path.join(base_path, "hosp", "d_icd_diagnoses.csv"))

# === 2. Merge ICD dictionary with diagnoses ===
merged = diagnoses.merge(icd_dict, on=["icd_code","icd_version"], how="left")
merged = merged.merge(patients, on="subject_id", how="left")

# === 3. Add lung-cancer label ===
merged["label"] = merged["icd_code"].astype(str).apply(
    lambda x: 1 if x.startswith(("162", "C34")) else 0
)

# === 4. Generate synthetic note text ===
def create_note(row):
    if row["label"] == 1:
        return f"{row['anchor_age']}-year-old {row['gender'].lower()} diagnosed with {row['long_title'].lower()}."
    else:
        return f"{row['anchor_age']}-year-old {row['gender'].lower()} admitted for {row['long_title'].lower()}, no evidence of cancer."

merged["text"] = merged.apply(create_note, axis=1)

# === 5. Select useful columns ===
final_df = merged[["subject_id","gender","anchor_age","icd_code","long_title","text","label"]]

# === 6. Save ===
final_df.to_csv("final_mimic_demo_text.csv", index=False)
print(f"✅ Saved final dataset with {len(final_df)} rows.")
print(final_df.sample(5))
