"""
VoxBridge AI - Multi-modal Engine
Core AI engine using BLIP (Bootstrapping Language-Image Pre-training)
for Visual Question Answering and contextual danger inference.
"""

import os
import time
import torch
import requests
import numpy as np
from PIL import Image
from io import BytesIO
from transformers import (
    BlipProcessor,
    BlipForQuestionAnswering,
    BlipForConditionalGeneration,
)
from danger_classifier import DangerClassifier


class MultiModalEngine:
    """
    Multi-modal AI engine that combines BLIP vision-language models
    with a contextual danger inference layer to analyze images and
    respond intelligently to ambiguous queries.
    """

    def __init__(self, use_gpu: bool = True):
        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        self.vqa_model = None
        self.vqa_processor = None
        self.caption_model = None
        self.caption_processor = None
        self.danger_classifier = DangerClassifier()
        self._models_loaded = False

    def load_models(self, progress_callback=None):
        """
        Lazily load BLIP models. Called once on first use.
        Loads both VQA and image captioning models.
        """
        if self._models_loaded:
            return

        if progress_callback:
            progress_callback("Loading BLIP Image Captioning model...", 0.2)

        # Load captioning model (BLIP base)
        self.caption_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        self.caption_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(self.device)
        self.caption_model.eval()

        if progress_callback:
            progress_callback("Loading BLIP Visual Question Answering model...", 0.6)

        # Load VQA model (BLIP VQA)
        self.vqa_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-vqa-base"
        )
        self.vqa_model = BlipForQuestionAnswering.from_pretrained(
            "Salesforce/blip-vqa-base"
        ).to(self.device)
        self.vqa_model.eval()

        if progress_callback:
            progress_callback("Models loaded successfully!", 1.0)

        self._models_loaded = True

    def generate_caption(self, image: Image.Image) -> str:
        """Generate a detailed caption for the given image."""
        with torch.no_grad():
            inputs = self.caption_processor(image, return_tensors="pt").to(self.device)
            output = self.caption_model.generate(
                **inputs,
                max_new_tokens=100,
                num_beams=5,
                early_stopping=True
            )
            caption = self.caption_processor.decode(output[0], skip_special_tokens=True)
        return caption

    def answer_visual_question(self, image: Image.Image, question: str) -> str:
        """Use BLIP VQA to answer a specific question about the image."""
        with torch.no_grad():
            inputs = self.vqa_processor(image, question, return_tensors="pt").to(self.device)
            output = self.vqa_model.generate(**inputs, max_new_tokens=50)
            answer = self.vqa_processor.decode(output[0], skip_special_tokens=True)
        return answer

    def probe_image_content(self, image: Image.Image) -> dict:
        """
        Ask multiple targeted VQA questions to extract detailed scene understanding.
        This multi-probe strategy enables better danger inference.
        """
        probe_questions = [
            "What objects are visible in this image?",
            "Is there any water or liquid in this image?",
            "Is there any electrical equipment or wiring in this image?",
            "What hazards or dangers can you see?",
            "Is this environment safe?",
            "What is on the floor?",
        ]

        probes = {}
        for q in probe_questions:
            probes[q] = self.answer_visual_question(image, q)

        return probes

    def analyze(self, image: Image.Image, query: str) -> dict:
        """
        Full multi-modal analysis pipeline:
        1. Generate image caption
        2. Probe image with targeted questions
        3. Answer the user's specific query via VQA
        4. Classify potential dangers using the danger classifier
        5. Generate coherent, context-aware response

        Returns a structured result dict.
        """
        start_time = time.time()

        # Step 1: Generate caption
        caption = self.generate_caption(image)

        # Step 2: Direct VQA on user query
        vqa_answer = self.answer_visual_question(image, query)

        # Step 3: Multi-probe scene understanding
        probes = self.probe_image_content(image)

        # Step 4: Danger classification
        danger_result = self.danger_classifier.classify(
            caption=caption,
            vqa_answer=vqa_answer,
            probes=probes,
            query=query
        )

        elapsed = round(time.time() - start_time, 2)

        return {
            "caption": caption,
            "vqa_raw_answer": vqa_answer,
            "scene_probes": probes,
            "danger_analysis": danger_result,
            "processing_time_sec": elapsed,
            "device_used": self.device,
            "model": "BLIP (Salesforce/blip-vqa-base + blip-image-captioning-base)"
        }

    def analyze_simulated(self) -> dict:
        """
        Run analysis on the assignment's simulated scenario without
        requiring an actual image file. Uses the described image context
        to demonstrate full pipeline behavior.
        """
        from simulated_scenario import SimulatedScenario
        scenario = SimulatedScenario()
        return scenario.run_analysis(self)
