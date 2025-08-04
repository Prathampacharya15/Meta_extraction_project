import os
import pandas as pd
from PIL import Image
from tqdm import tqdm
from src.model import DonutMetadataModel
from src.train_model import get_image

def predict_all(test_dir, model_path, output_csv="predictions.csv"):
    #  Load model from local trained directory
    model = DonutMetadataModel(model_name_or_path=model_path)

    if not os.path.exists(test_dir):
        print(f" Test directory not found: {test_dir}")
        return

    predictions = []

    for file_name in tqdm(os.listdir(test_dir), desc="🔍 Predicting"):
        file_path = os.path.join(test_dir, file_name)
        image = get_image(file_path)

        if image is None:
            print(f" Skipping unreadable file: {file_name}")
            continue

        try:
            result = model.predict(image)  # or model.predict(image, prompt="<s_metadata>")
        except Exception as e:
            print(f" Error predicting {file_name}: {e}")
            result = "{}"

        predictions.append({
            "File Name": file_name,
            "Predicted Metadata": result
        })

    pd.DataFrame(predictions).to_csv(output_csv, index=False)
    print(f"\n Predictions saved to {os.path.abspath(output_csv)}")

if __name__ == "__main__":
    test_dir = "data/test"
    model_path = "model_output"
    output_csv = "predictions.csv"
    predict_all(test_dir, model_path, output_csv)
