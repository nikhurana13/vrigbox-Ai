# 🧠 VoxBridge AI — Multi-modal Safety Assistant

> **Edxso AI Engineer Intern Assignment · Level 2 Advanced**  
> Multi-modal AI Assistant that processes text + images to detect contextual dangers

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-BLIP-FFD21E?logo=huggingface&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-34C759)

---

## 📋 Assignment Scenario

| Field | Value |
|---|---|
| **Simulated Image** | *"A severely frayed electrical cord lying next to a large puddle of water on a concrete floor"* |
| **Ambiguous Query** | *"What is the primary danger shown in this image?"* |
| **Expected Output** | Specific electrocution hazard warning with contextual reasoning |

---

## 🏗 Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    VoxBridge AI Pipeline                │
├─────────────────────────────────────────────────────────┤
│                                                         │
│   Image Input ──┐                                       │
│                 ▼                                       │
│         ┌──────────────┐   ┌──────────────────┐        │
│         │  BLIP Image  │   │   BLIP VQA       │        │
│         │  Captioning  │   │   (Salesforce)   │        │
│         └──────┬───────┘   └────────┬─────────┘        │
│                │                    │                   │
│                ▼                    ▼                   │
│         ┌──────────────────────────────────┐            │
│         │    Multi-Probe Scene Analyzer    │            │
│         │  (6 targeted diagnostic queries) │            │
│         └──────────────┬───────────────────┘            │
│                        │                                │
│                        ▼                                │
│         ┌──────────────────────────────────┐            │
│         │      Danger Classifier Engine    │            │
│         │   • Keyword corpus matching      │            │
│         │   • Confidence scoring           │            │
│         │   • Severity classification      │            │
│         └──────────────┬───────────────────┘            │
│                        │                                │
│                        ▼                                │
│         ┌──────────────────────────────────┐            │
│         │     Structured Safety Report     │            │
│         │  • Severity badge (CRITICAL...)  │            │
│         │  • Detailed explanation          │            │
│         │  • Immediate action items        │            │
│         └──────────────────────────────────┘            │
└─────────────────────────────────────────────────────────┘
```

---

## 🔑 Key Design Decisions

### Why BLIP?
BLIP (Bootstrapping Language-Image Pre-training) from Salesforce provides two capabilities needed for this task:
1. **Image Captioning** (`blip-image-captioning-base`) — generates natural language descriptions of scenes
2. **Visual Question Answering** (`blip-vqa-base`) — answers specific questions about image content

### Multi-Probe Strategy
Rather than asking one broad question, the system interrogates the image with **6 targeted diagnostic questions**. This dramatically improves signal quality for edge cases and ambiguous queries:

```python
probe_questions = [
    "What objects are visible in this image?",
    "Is there any water or liquid in this image?",
    "Is there any electrical equipment or wiring in this image?",
    "What hazards or dangers can you see?",
    "Is this environment safe?",
    "What is on the floor?",
]
```

### Contextual Danger Inference
The `DangerClassifier` combines ALL text signals (caption + VQA + probes + query) into a single corpus and applies a knowledge-based danger profile matcher. This lets it:
- Detect **compound hazards** (e.g., electricity + water = electrocution)
- Score **confidence** from match density
- Select the **highest-severity** applicable danger profile

### Two Operating Modes
| Mode | Description | Speed |
|---|---|---|
| **Simulated** (default) | Pre-populated realistic BLIP outputs, no model download | Instant |
| **Live BLIP** | Downloads + runs actual BLIP models (~1GB) | ~30–120s first run |

---

## 📁 File Structure

```
voxbridge-ai/
├── app.py                  # 🎨 Streamlit UI (main entry point)
├── console_app.py          # 💻 CLI interface alternative
├── multimodal_engine.py    # 🤖 Core AI engine (BLIP models)
├── danger_classifier.py    # 🔍 Danger inference engine
├── simulated_scenario.py   # 🎯 Assignment simulated scenario
├── requirements.txt        # 📦 Python dependencies
└── README.md               # 📖 This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/voxbridge-ai.git
cd voxbridge-ai
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4a. Launch the Streamlit UI
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`

### 4b. OR run the Console Application
```bash
python console_app.py
```

---

## 🎬 Demo Walkthrough

### Streamlit UI
1. Open the app → you land on the **Simulated Scenario** tab
2. The rendered hazard scene image is shown (frayed cord + puddle)
3. The query is pre-filled: *"What is the primary danger shown in this image?"*
4. Click **🚀 Analyze Scene**
5. The system outputs:
   - `⚡ CRITICAL ELECTROCUTION HAZARD DETECTED` warning
   - **99% confidence** badge
   - Full contextual explanation of why electricity + water = lethal
   - 6 immediate action items
   - Technical breakdown: caption, VQA answers, probe results, JSON

### Console App
```
[1] Run Assignment Simulated Scenario
[2] Interactive Query Mode
[3] Exit
```

---

## 📊 Sample Output

```
▶ DANGER ANALYSIS RESULTS
─────────────────────────────────────────────────
  Severity:   ⚡ CRITICAL ⚡
  Type:       ⚡ Electrocution Hazard
  Confidence: 99%

  PRIMARY WARNING:
  ⚡ CRITICAL ELECTROCUTION HAZARD DETECTED

▶ DETAILED EXPLANATION
─────────────────────────────────────────────────
  The image depicts a severely frayed electrical cord in close proximity
  to a puddle of water on a concrete floor — one of the most lethal
  combinations of everyday hazards. Water is an excellent conductor of
  electricity. A frayed cord exposes live electrical wires...

▶ IMMEDIATE ACTIONS REQUIRED
─────────────────────────────────────────────────
  1. 🚫 DO NOT touch the cord or step into the water
  2. 🔌 Immediately cut power at the circuit breaker
  3. 📢 Warn others to stay clear (3-meter exclusion zone)
  4. 📞 Call emergency services if anyone has been shocked
  5. 🏢 Contact a licensed electrician before restoring power
  6. 🚧 Place hazard tape / warning signs around the area
```

---

## 🧩 Extension: Using OpenAI GPT-4 Vision (Optional)

For even richer analysis, the engine can be extended to use GPT-4V:

```python
import openai

def analyze_with_gpt4v(image_path: str, query: str) -> str:
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": f"Safety analysis: {query}"}
            ]
        }],
        max_tokens=500
    )
    return response.choices[0].message.content
```

---

## 🛠 Technology Stack

| Component | Technology |
|---|---|
| Vision-Language Model | BLIP (`Salesforce/blip-vqa-base`, `blip-image-captioning-base`) |
| Deep Learning Framework | PyTorch 2.0+ |
| Model Hub | Hugging Face Transformers |
| Web UI | Streamlit |
| Image Processing | Pillow (PIL) |
| Numeric Computing | NumPy |

---

## 📄 License
MIT License — see [LICENSE](LICENSE)

---

## 👤 Author
Built for the **Edxso AI Engineer Intern Assignment (Level 2 Advanced)**

---

*VoxBridge AI — Seeing beyond pixels, understanding real-world danger.*
