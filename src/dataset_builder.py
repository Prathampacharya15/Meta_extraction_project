# src/dataset_builder.py

import os
import pandas as pd
from tqdm import tqdm
from src.preprocessing import extract_text

def build_training_data(data_dir, csv_file):
    df = pd.read_csv(csv_file)
    examples = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        file_name = row['File Name']
        file_path = os.path.join(data_dir, file_name)

        text = extract_text(file_path)

        if text.strip() == "":
            continue  # skip empty files

        metadata = {
            "agreement_value": str(row['Aggrement Value']),
            "start_date": row['Aggrement Start Date'],
            "end_date": row['Aggrement End Date'],
            "renewal_notice": str(row['Renewal Notice (Days)']),
            "party_one": row['Party One'],
            "party_two": row['Party Two'],
        }

        examples.append({
            "input_text": text,
            "labels": metadata
        })

    return examples
