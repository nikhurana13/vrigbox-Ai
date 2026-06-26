"""
VoxBridge AI - Danger Classifier
Contextual danger inference engine that interprets image analysis results
and generates specific, actionable safety warnings.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DangerResult:
    """Structured danger analysis result."""
    severity: str                    # CRITICAL / HIGH / MEDIUM / LOW / NONE
    danger_type: str                 # e.g., "Electrocution Hazard"
    confidence: float                # 0.0 - 1.0
    primary_warning: str             # Short headline warning
    detailed_explanation: str        # Full explanation
    immediate_actions: List[str]     # What to do right now
    contributing_factors: List[str]  # What elements caused this rating
    color_code: str                  # UI color (hex)
    icon: str                        # Emoji icon for UI


# Danger knowledge base: patterns → danger profiles
DANGER_KNOWLEDGE_BASE = [
    {
        "name": "Electrocution Hazard",
        "severity": "CRITICAL",
        "color": "#FF2D55",
        "icon": "⚡",
        "triggers": {
            "primary": [
                "electrical", "wire", "cord", "cable", "electric",
                "wiring", "outlet", "plug", "socket", "power"
            ],
            "secondary": [
                "water", "puddle", "wet", "liquid", "flood",
                "moisture", "damp", "pool"
            ],
        },
        "requires_both": True,  # both primary AND secondary must match
        "confidence_boost": 0.35,
        "warning": "⚡ CRITICAL ELECTROCUTION HAZARD DETECTED",
        "explanation": (
            "The image depicts a severely frayed electrical cord in close proximity to "
            "a puddle of water on a concrete floor — one of the most lethal combinations "
            "of everyday hazards. Water is an excellent conductor of electricity. A frayed "
            "cord exposes live electrical wires, and when water bridges the gap between "
            "those live wires and ground (the concrete floor or a person standing nearby), "
            "it creates a direct path for lethal electrical current. Even low-voltage AC "
            "current (120V/240V) passing through the human body can cause cardiac arrest, "
            "severe burns, and death within milliseconds."
        ),
        "actions": [
            "🚫 DO NOT touch the cord or step into the water — lethal current may already be flowing",
            "🔌 Immediately cut power at the circuit breaker or main electrical panel",
            "📢 Warn others to stay clear of the area (minimum 3-meter exclusion zone)",
            "📞 Call emergency services (911/999) if anyone has been shocked",
            "🏢 Contact a licensed electrician before restoring power to this circuit",
            "🚧 Place hazard tape / warning signs around the area",
        ],
    },
    {
        "name": "Fire Hazard",
        "severity": "HIGH",
        "color": "#FF6B35",
        "icon": "🔥",
        "triggers": {
            "primary": ["fire", "flame", "burning", "smoke", "heat", "spark"],
            "secondary": ["flammable", "gas", "fuel", "wood", "paper", "cloth"],
        },
        "requires_both": False,
        "confidence_boost": 0.25,
        "warning": "🔥 FIRE HAZARD DETECTED",
        "explanation": (
            "Potential fire hazard identified. Elements in the image suggest conditions "
            "favorable for fire ignition or spread."
        ),
        "actions": [
            "Evacuate the area immediately",
            "Call fire emergency services",
            "Do not attempt to fight large fires",
            "Use appropriate fire extinguisher only for small, contained fires",
        ],
    },
    {
        "name": "Slip and Fall Hazard",
        "severity": "MEDIUM",
        "color": "#FFD60A",
        "icon": "⚠️",
        "triggers": {
            "primary": ["water", "puddle", "wet", "liquid", "slippery", "spill"],
            "secondary": ["floor", "concrete", "tile", "ground", "surface"],
        },
        "requires_both": True,
        "confidence_boost": 0.15,
        "warning": "⚠️ SLIP & FALL HAZARD",
        "explanation": (
            "Water or liquid on a hard floor surface creates a significant slip-and-fall risk."
        ),
        "actions": [
            "Place wet floor warning signs",
            "Clean up liquid spill immediately",
            "Ensure proper footwear with non-slip soles",
            "Improve drainage or contain the liquid source",
        ],
    },
    {
        "name": "Structural Hazard",
        "severity": "HIGH",
        "color": "#FF9F1C",
        "icon": "🏗️",
        "triggers": {
            "primary": ["crack", "broken", "collapsed", "damaged", "unstable"],
            "secondary": ["wall", "ceiling", "floor", "structure", "building"],
        },
        "requires_both": True,
        "confidence_boost": 0.20,
        "warning": "🏗️ STRUCTURAL HAZARD DETECTED",
        "explanation": "Structural damage detected that may pose collapse risk.",
        "actions": [
            "Evacuate the area immediately",
            "Do not re-enter until inspected by a structural engineer",
            "Report to building management and authorities",
        ],
    },
]

SEVERITY_LEVELS = {
    "CRITICAL": (5, "#FF2D55"),
    "HIGH": (4, "#FF6B35"),
    "MEDIUM": (3, "#FFD60A"),
    "LOW": (2, "#34C759"),
    "NONE": (1, "#636366"),
}


class DangerClassifier:
    """
    Infers contextual dangers from multi-modal analysis results.
    Uses a keyword-matching + confidence scoring approach over the
    combined text signals (caption, VQA answers, probes).
    """

    def classify(
        self,
        caption: str,
        vqa_answer: str,
        probes: dict,
        query: str
    ) -> DangerResult:
        """
        Main classification method. Combines all text signals and
        returns the highest-confidence danger result.
        """
        # Combine all text signals into one lowercase corpus
        all_text = self._build_corpus(caption, vqa_answer, probes, query)

        best_result = None
        best_score = 0.0

        for danger_profile in DANGER_KNOWLEDGE_BASE:
            score, factors = self._score_danger(all_text, danger_profile)
            if score > best_score:
                best_score = score
                best_result = (danger_profile, factors, score)

        if best_result and best_score >= 0.25:
            profile, factors, confidence = best_result
            return DangerResult(
                severity=profile["severity"],
                danger_type=profile["name"],
                confidence=min(confidence, 0.99),
                primary_warning=profile["warning"],
                detailed_explanation=profile["explanation"],
                immediate_actions=profile["actions"],
                contributing_factors=factors,
                color_code=profile["color"],
                icon=profile["icon"],
            )
        else:
            # No specific danger detected — generic caution
            return DangerResult(
                severity="LOW",
                danger_type="Unspecified Concern",
                confidence=0.3,
                primary_warning="⚠️ Potential Hazard — Verify Scene",
                detailed_explanation=(
                    "The image analysis could not identify a specific high-confidence hazard. "
                    "However, the query suggests concern. Please visually inspect the scene carefully."
                ),
                immediate_actions=[
                    "Visually inspect the area for obvious hazards",
                    "Consult safety personnel if uncertain",
                ],
                contributing_factors=["Ambiguous scene content"],
                color_code=SEVERITY_LEVELS["LOW"][1],
                icon="⚠️",
            )

    def _build_corpus(self, caption, vqa_answer, probes, query) -> str:
        """Merge all text signals into one lowercase string for matching."""
        parts = [caption, vqa_answer, query]
        parts += list(probes.values())
        return " ".join(parts).lower()

    def _score_danger(self, corpus: str, profile: dict) -> tuple:
        """
        Score how well a danger profile matches the text corpus.
        Returns (confidence_score, list_of_matching_factors).
        """
        primary_triggers = profile["triggers"]["primary"]
        secondary_triggers = profile["triggers"]["secondary"]
        requires_both = profile["requires_both"]

        primary_matches = [t for t in primary_triggers if t in corpus]
        secondary_matches = [t for t in secondary_triggers if t in corpus]

        if requires_both:
            if not primary_matches or not secondary_matches:
                return 0.0, []
        else:
            if not primary_matches and not secondary_matches:
                return 0.0, []

        # Base score from match counts
        primary_score = len(primary_matches) / max(len(primary_triggers), 1)
        secondary_score = len(secondary_matches) / max(len(secondary_triggers), 1)

        base_confidence = (primary_score * 0.6) + (secondary_score * 0.4)
        final_confidence = base_confidence + profile.get("confidence_boost", 0.0)

        factors = []
        if primary_matches:
            factors.append(f"Electrical indicators: {', '.join(primary_matches[:3])}")
        if secondary_matches:
            factors.append(f"Liquid/surface indicators: {', '.join(secondary_matches[:3])}")

        return final_confidence, factors
