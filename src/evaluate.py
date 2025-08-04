# src/evaluate.py

import pandas as pd
import json

def normalize(text):
    if isinstance(text, float):
        text = str(text)
    return str(text).strip().lower()

def extract_predicted_field(json_str, field):
    try:
        parsed = json.loads(json_str)
        return normalize(parsed.get(field, ""))
    except:
        return ""

def compute_recall_per_field(pred_csv_path, true_csv_path):
    pred_df = pd.read_csv(pred_csv_path)
    true_df = pd.read_csv(true_csv_path)

    fields = ["agreement_value", "start_date", "end_date", "renewal_notice", "party_one", "party_two"]
    correct_counts = {field: 0 for field in fields}
    total_counts = {field: 0 for field in fields}

    for _, row in true_df.iterrows():
        file_name = row["File Name"]
        pred_row = pred_df[pred_df["File Name"] == file_name]

        if pred_row.empty:
            continue

        pred_json = pred_row.iloc[0]["Predicted Metadata"]

        for field in fields:
            true_val = normalize(row.get(field.replace("_", " ").title()))
            pred_val = extract_predicted_field(pred_json, field)

            if true_val:
                total_counts[field] += 1
                if true_val == pred_val:
                    correct_counts[field] += 1

    recall_scores = {
        field: round(correct_counts[field] / total_counts[field], 4) if total_counts[field] > 0 else 0
        for field in fields
    }

    return recall_scores
