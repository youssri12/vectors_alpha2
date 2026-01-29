import torch
from sentence_transformers import SentenceTransformer
from PIL import Image
import whisper
import os


class FinsmartBrain:
    def __init__(self):
        print("🧠 Loading Multimodal Brain (CLIP-ViT-B-32)...")
        # CRITICAL: We use 'clip-ViT-B-32'. This model connects Text and Images.
        self.clip_model = SentenceTransformer('sentence-transformers/clip-ViT-B-32')

        print("🎙️ Loading Voice Model (Whisper Base)...")
        self.whisper_model = whisper.load_model("base")

    def process_text(self, text: str):
        """Converts text into a vector."""
        # Returns a list of floats (compatible with Qdrant)
        return self.clip_model.encode(text).tolist()

    def process_image(self, image_input):
        """Converts an image file into a vector."""
        try:
            if not isinstance(image_input, Image.Image):
                image = Image.open(image_input)
            else:
                image = image_input

            return self.clip_model.encode(image).tolist()
        except Exception as e:
            print(f"⚠️ Image Error: {e}")
            return [0.0] * 512  # Return empty vector on failure

    def process_audio(self, audio_path: str):
        """Transcribes Audio -> Text -> Vector"""
        print(f"🎧 Transcribing: {audio_path}")
        result = self.whisper_model.transcribe(audio_path)
        text = result["text"]
        print(f"   -> Detected: '{text}'")
        return self.process_text(text), text