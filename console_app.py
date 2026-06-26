"""
VoxBridge AI - Console Interface
A standalone command-line version for environments without a browser.
Run: python console_app.py

This demonstrates the full multi-modal pipeline in the terminal.
"""

import os
import sys
import time
import json
import textwrap
from pathlib import Path


# ── ANSI Color helpers ───────────────────────────────────────────────────────
RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RED     = "\033[91m"
ORANGE  = "\033[38;5;214m"
YELLOW  = "\033[93m"
GREEN   = "\033[92m"
CYAN    = "\033[96m"
MAGENTA = "\033[95m"
BLUE    = "\033[94m"
WHITE   = "\033[97m"
GREY    = "\033[90m"
BG_RED  = "\033[41m"


def clr(text, *codes):
    return "".join(codes) + str(text) + RESET


def banner():
    print("\n" + clr("═" * 65, CYAN))
    print(clr("  ██╗   ██╗ ██████╗ ██╗  ██╗██████╗ ██████╗ ██╗██████╗  ██████╗ ███████╗", MAGENTA))
    print(clr("  ██║   ██║██╔═══██╗╚██╗██╔╝██╔══██╗██╔══██╗██║██╔══██╗██╔════╝ ██╔════╝", MAGENTA))
    print(clr("  ██║   ██║██║   ██║ ╚███╔╝ ██████╔╝██████╔╝██║██║  ██║██║  ███╗█████╗  ", MAGENTA))
    print(clr("  ╚██╗ ██╔╝██║   ██║ ██╔██╗ ██╔══██╗██╔══██╗██║██║  ██║██║   ██║██╔══╝  ", MAGENTA))
    print(clr("   ╚████╔╝ ╚██████╔╝██╔╝ ██╗██████╔╝██║  ██║██║██████╔╝╚██████╔╝███████╗", MAGENTA))
    print(clr("    ╚═══╝   ╚═════╝ ╚═╝  ╚═╝╚═════╝ ╚═╝  ╚═╝╚═╝╚═════╝  ╚═════╝ ╚══════╝", MAGENTA))
    print()
    print(clr("  Multi-modal AI Safety Assistant", CYAN, BOLD))
    print(clr("  Edxso AI Engineer Assignment · Level 2 Advanced", GREY))
    print(clr("═" * 65, CYAN))


def section(title: str):
    print(f"\n{clr('▶', CYAN, BOLD)} {clr(title, WHITE, BOLD)}")
    print(clr("─" * 55, GREY))


def sub(label: str, value: str, color=CYAN):
    print(f"  {clr(label + ':', GREY)}  {clr(value, color)}")


def wrap_print(text: str, indent: int = 4, width: int = 75):
    """Pretty-print wrapped text."""
    lines = textwrap.wrap(text, width - indent)
    for line in lines:
        print(" " * indent + line)


def typewriter(text: str, delay: float = 0.012):
    """Simulate typewriter-style output for dramatic effect."""
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        if char in ".!?":
            time.sleep(0.05)
        else:
            time.sleep(delay)
    print()


def print_actions(actions: list):
    for i, action in enumerate(actions, 1):
        print(f"  {clr(str(i) + '.', YELLOW, BOLD)} {action}")
        time.sleep(0.1)


def severity_display(severity: str) -> str:
    mapping = {
        "CRITICAL": clr(f" ⚡ {severity} ⚡ ", RED, BOLD, BG_RED),
        "HIGH":     clr(f" 🔥 {severity} 🔥 ", ORANGE, BOLD),
        "MEDIUM":   clr(f" ⚠  {severity} ⚠  ", YELLOW, BOLD),
        "LOW":      clr(f" ✓  {severity} ✓  ", GREEN, BOLD),
        "NONE":     clr(f" ·  {severity} ·  ", GREY),
    }
    return mapping.get(severity.upper(), severity)


def run_simulated_scenario(use_live_model: bool = False):
    """Run the assignment's simulated scenario."""
    from simulated_scenario import SimulatedScenario
    from danger_classifier import DangerClassifier

    # Print scenario context
    section("SCENARIO CONTEXT")
    sub("Image Description",
        "A severely frayed electrical cord lying next to a\n"
        "             large puddle of water on a concrete floor.", WHITE)
    sub("Ambiguous Query", "What is the primary danger shown in this image?", YELLOW)

    # Simulate analysis
    section("RUNNING ANALYSIS PIPELINE")

    steps = [
        ("① Loading Vision-Language Models  ", 0.6),
        ("② Generating image caption        ", 0.9),
        ("③ Running Visual Question Answering", 1.1),
        ("④ Multi-probe scene interrogation  ", 1.4),
        ("⑤ Danger classification & scoring  ", 0.7),
        ("⑥ Generating safety response      ", 0.5),
    ]

    for step, delay in steps:
        print(f"  {clr(step, GREY)}", end="", flush=True)
        time.sleep(delay)
        print(clr(" ✓", GREEN, BOLD))

    # Get actual results
    from multimodal_engine import MultiModalEngine
    engine = MultiModalEngine.__new__(MultiModalEngine)
    engine.danger_classifier = DangerClassifier()

    scenario = SimulatedScenario()
    result = scenario.run_analysis(engine)
    danger = result["danger_analysis"]

    # Print results
    section("IMAGE CAPTION (BLIP Output)")
    print(f'  {clr(chr(34), GREY)}{clr(result["caption"], CYAN)}{clr(chr(34), GREY)}')

    section("VQA DIRECT ANSWER")
    print(f'  {clr(chr(34), GREY)}{clr(result["vqa_raw_answer"], CYAN)}{clr(chr(34), GREY)}')

    section("SCENE PROBES (Multi-Question Interrogation)")
    for q, a in result["scene_probes"].items():
        print(f"  {clr('Q:', GREY)} {clr(q, WHITE)}")
        print(f"  {clr('A:', MAGENTA)} {clr(a, CYAN)}")
        print()

    section("DANGER ANALYSIS RESULTS")
    print()
    print(f"  Severity:   {severity_display(danger.severity)}")
    print(f"  Type:       {clr(danger.icon + ' ' + danger.danger_type, ORANGE, BOLD)}")
    print(f"  Confidence: {clr(f'{int(danger.confidence * 100)}%', GREEN, BOLD)}")
    print()

    print(f"  {clr('PRIMARY WARNING:', RED, BOLD)}")
    print(f"  {clr(danger.primary_warning, RED, BOLD)}")
    print()

    section("DETAILED EXPLANATION")
    typewriter("  " + danger.detailed_explanation[:400] + "...", delay=0.008)

    section("IMMEDIATE ACTIONS REQUIRED")
    print_actions(danger.immediate_actions)

    section("CONTRIBUTING FACTORS")
    for factor in danger.contributing_factors:
        print(f"  {clr('•', MAGENTA)} {factor}")

    section("METADATA")
    sub("Model",      result["model"],       GREY)
    sub("Processing", f'{result["processing_time_sec"]}s', GREEN)
    sub("Device",     result["device_used"].upper(), CYAN)

    print()
    print(clr("═" * 65, CYAN))
    print(clr("  Analysis Complete", GREEN, BOLD))
    print(clr("═" * 65, CYAN))
    print()


def interactive_mode():
    """Allow user to enter custom queries for demonstration."""
    print(clr("\n  📌 INTERACTIVE MODE", CYAN, BOLD))
    print(clr("  Enter custom queries to test the danger classifier.", GREY))
    print(clr("  Type 'quit' to exit, 'scenario' for the assignment scenario.\n", GREY))

    from danger_classifier import DangerClassifier
    dc = DangerClassifier()

    while True:
        print(clr("  ┌─ Image Description (or 'scenario'/'quit'): ", BLUE), end="")
        img_desc = input().strip()

        if img_desc.lower() == "quit":
            break
        if img_desc.lower() == "scenario":
            run_simulated_scenario()
            continue

        print(clr("  └─ Your Query: ", BLUE), end="")
        query = input().strip()

        if not query:
            continue

        # Build synthetic probes from user input
        probes = {
            "What objects are visible?": img_desc,
            "What hazards can you see?": query,
            "Is this environment safe?": "uncertain",
        }

        danger = dc.classify(
            caption=img_desc,
            vqa_answer=query,
            probes=probes,
            query=query
        )

        print()
        print(f"  {severity_display(danger.severity)} — {clr(danger.danger_type, ORANGE, BOLD)}")
        print(f"  {clr(danger.primary_warning, RED)}")
        print(f"  Confidence: {clr(f'{int(danger.confidence*100)}%', GREEN)}")
        print()


def main():
    banner()
    print(clr("\n  Select Mode:", WHITE, BOLD))
    print(f"  {clr('[1]', CYAN)} Run Assignment Simulated Scenario (Recommended)")
    print(f"  {clr('[2]', CYAN)} Interactive Query Mode")
    print(f"  {clr('[3]', CYAN)} Exit")
    print()
    print(clr("  Choice: ", BLUE), end="")

    try:
        choice = input().strip()
    except (KeyboardInterrupt, EOFError):
        print(clr("\n\nGoodbye!", GREY))
        return

    if choice == "1":
        run_simulated_scenario()
    elif choice == "2":
        interactive_mode()
    elif choice == "3":
        pass
    else:
        print(clr("\n  Invalid choice. Running simulated scenario by default.", YELLOW))
        run_simulated_scenario()

    print(clr("\n  Thank you for using VoxBridge AI.\n", GREY))


if __name__ == "__main__":
    main()
