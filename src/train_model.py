# src/train_model.py

import os
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
from src.model import DonutMetadataModel
from src.dataset_builder import build_training_data
from pdf2image import convert_from_path


def convert_docx_to_image(docx_path):
    try:
        from docx2pdf import convert
        import tempfile

        tmp_dir = tempfile.mkdtemp()
        pdf_path = os.path.join(tmp_dir, "temp.pdf")
        img_path = os.path.join(tmp_dir, "temp.png")

        convert(docx_path, pdf_path)
        images = convert_from_path(pdf_path)
        images[0].save(img_path, "PNG")

        return Image.open(img_path)

    except Exception as e:
        print(f"[DOCX->IMG] Error: {e}")
        return None


def get_image(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".png":
        return Image.open(file_path).convert("RGB")
    elif ext == ".docx":
        return convert_docx_to_image(file_path)
    else:
        return None


class DonutDataset(torch.utils.data.Dataset):
    def __init__(self, examples, processor):
        self.examples = examples
        self.processor = processor

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        item = self.examples[idx]
        image = get_image(item['file_path'])
        if image is None:
            return None

        prompt = "<s_metadata>"
        target = (
            f'{{'
            f'"agreement_value":"{item["labels"]["agreement_value"]}",'
            f'"start_date":"{item["labels"]["start_date"]}",'
            f'"end_date":"{item["labels"]["end_date"]}",'
            f'"renewal_notice":"{item["labels"]["renewal_notice"]}",'
            f'"party_one":"{item["labels"]["party_one"]}",'
            f'"party_two":"{item["labels"]["party_two"]}"'
            f'}}'
        )

        inputs = self.processor(image, return_tensors="pt", padding="max_length", truncation=True)
        labels = self.processor.tokenizer(target, return_tensors="pt").input_ids.squeeze(0)
        inputs["pixel_values"] = inputs["pixel_values"].squeeze(0)
        inputs["labels"] = labels
        return inputs


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": torch.nn.utils.rnn.pad_sequence(
            [item["labels"] for item in batch], batch_first=True, padding_value=-100
        ),
    }


def train_model(data_dir, csv_path, output_dir="model_output", epochs=3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_wrapper = DonutMetadataModel()
    processor = model_wrapper.processor

    examples = build_training_data(data_dir, csv_path)
    for ex in examples:
        ex['file_path'] = os.path.join(data_dir, ex['labels'].get('file_name', ''))

    dataset = DonutDataset(examples, processor)

    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,  #  small batch size to avoid OOM
        num_train_epochs=epochs,
        save_strategy="epoch",
        logging_dir="./logs",
        logging_steps=10,
        evaluation_strategy="no",
        fp16=torch.cuda.is_available()
    )

    trainer = Seq2SeqTrainer(
        model=model_wrapper.model,
        args=args,
        train_dataset=dataset,
        tokenizer=processor.tokenizer,
        data_collator=collate_fn
    )

    trainer.train()
    model_wrapper.save(output_dir)


# MAIN ENTRYPOINT
if __name__ == "__main__":
    train_model(
        data_dir="data/train",
        csv_path="data/train_labels.csv",
        output_dir="model_output",
        epochs=3
    )
