# src/model.py

from transformers import VisionEncoderDecoderModel, DonutProcessor
import torch
import os

class DonutMetadataModel:
    def __init__(self, model_name_or_path="naver-clova-ix/donut-base-finetuned-docvqa", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if os.path.isdir(model_name_or_path):
            self.processor = DonutProcessor.from_pretrained(model_name_or_path)
            self.model = VisionEncoderDecoderModel.from_pretrained(model_name_or_path)
        else:
            self.processor = DonutProcessor.from_pretrained(model_name_or_path)
            self.model = VisionEncoderDecoderModel.from_pretrained(model_name_or_path)

        self.model.to(self.device)

    def prepare_inputs(self, image, prompt="<s_metadata>"):
        inputs = self.processor(image, return_tensors="pt").to(self.device)
        decoder_input_ids = self.processor.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)
        inputs["decoder_input_ids"] = decoder_input_ids
        return inputs

    def predict(self, image, prompt="<s_metadata>"):
        self.model.eval()
        with torch.no_grad():
            inputs = self.prepare_inputs(image, prompt)
            outputs = self.model.generate(**inputs)
        return self.processor.batch_decode(outputs, skip_special_tokens=True)[0]

    def save(self, path):
        self.processor.save_pretrained(path)
        self.model.save_pretrained(path)

    def load(self, path):
        self.processor = DonutProcessor.from_pretrained(path)
        self.model = VisionEncoderDecoderModel.from_pretrained(path).to(self.device)
