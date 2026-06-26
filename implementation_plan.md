# VoxBridge AI - Multi-modal Assistant Implementation Plan

## Architecture
- **Frontend**: Streamlit UI (beautiful, dark-themed)
- **Vision Model**: BLIP (Salesforce/blip-vqa-base) via Hugging Face Transformers
- **Language Reasoning**: Custom danger-context inference engine + optional OpenAI GPT
- **Simulation**: Built-in simulated image scenario for the assignment

## Files
1. `app.py` - Main Streamlit application
2. `multimodal_engine.py` - Core AI engine (BLIP + reasoning)
3. `danger_classifier.py` - Contextual danger inference
4. `simulated_scenario.py` - Assignment's simulated image context
5. `requirements.txt` - Dependencies
6. `README.md` - Full documentation
