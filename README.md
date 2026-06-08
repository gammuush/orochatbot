# 🌐 OroChatbot: Production-Ready Afaan Oromo AI Chatbot

A high-fidelity, production-grade conversational AI framework designed specifically for the **Afaan Oromo** language. Built utilizing **FastAPI**, **React SPAs**, **Hugging Face Transformers**, and **Docker**.

---

## 🚀 Key Architectural Strengths

- **Afaan Oromo Digraph Awareness**: Tokenizer is fine-tuned to properly digest Afaan Oromo specific digraph segments (like `dh`, `ch`, `sh`, `ny`, `ph`) without sub-tokenizing them incorrectly.
- **Morphological Suffix Parsing**: The preprocessing pipeline breaks words down, extracting suffixes (like `oota`, `ummaa`, `dhaan`, `tti`) dynamically to allow morph-semantic similarity matching.
- **Dual-Engine Response Pipeline**:
  - **Primary**: Sequence-to-Sequence (Seq2Seq) text generator using fine-tuned `xlm-roberta-base` encoder-decoders.
  - **Fallback**: Multilingual semantic similarity retrieval engine. If custom model checkpoints are not yet compiled, the system automatically pools raw question representations and serves appropriate Q&A matches.
- **Interactive Controls**: Live training dashboard inside the UI which triggers asynchronous background fine-tuning pipelines and monitors training loss metrics in real-time.
- **Complete Validation Suite**: Built-in score calculators computing BLEU-4, ROUGE-1/2/L, accuracy, and model perplexity scores dynamically.

---

## 📁 System Blueprint Structure

```
orochatbot/
├── backend/
│   ├── app/
│   │   ├── api/             # FastAPI Endpoint Controllers & Limiters
│   │   ├── models/          # Schemas & Model Generators
│   │   ├── preprocessing/   # Digraph-aware Text Normalizers
│   │   ├── training/        # PyTorch Dataset Loaders & Trainer Loop
│   │   ├── utils/           # Structured Logger
│   │   └── main.py          # App bootstrapper
│   ├── data/
│   │   └── raw/             # Curated conversational datasets
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/                 # React components & UI Styles
│   ├── index.html           # SEO templates
│   ├── nginx.conf           # Reverse Proxy Router Configuration
│   └── Dockerfile
├── docker-compose.yml       # Production Orchastrator
└── README.md
```

---

## 🛠️ Step-by-Step Installation

### Option A: Complete Docker Orchestration (Recommended)

To compile and launch the entire multi-container service environment (React frontend served by Nginx + Python FastAPI backend) in one command:

```bash
# 1. Clone the repository
git clone https://github.com/your-username/orochatbot.git
cd orochatbot

# 2. Fire up the docker services
docker-compose up --build
```

- The high-fidelity React UI will be live at: **`http://localhost`** (Port 80)
- The interactive FastAPI Swagger documents will be live at: **`http://localhost:8000/docs`**

---

### Option B: Local Developer Launch (No Docker)

#### 1. Setup & Launch the FastAPI Backend
Ensure you have Python 3.10+ installed:

```bash
cd backend

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install optimized packages
pip install -r requirements.txt

# Start the uvicorn API server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

#### 2. Setup & Launch the Vite+React Frontend
Ensure you have Node.js 18+ installed:

```bash
cd ../frontend

# Install dependencies
npm install

# Run the development server
npm run dev
```

Visit: **`http://localhost:3000`** in your browser.

---

## 📊 Core API Endpoints

| Endpoint | Method | Purpose | Key Params |
| :--- | :--- | :--- | :--- |
| `/api/chat` | `POST` | Core Conversational Bot | `{ message, conversation_id, temperature }` |
| `/api/preprocess` | `POST` | Pipeline Visualizer Diagnostics | `{ text }` |
| `/api/train` | `POST` | Trigger Model Fine-Tuning | `{ epochs, batch_size, learning_rate }` |
| `/api/train/status` | `GET` | Fetch Fine-Tuning Status | - |
| `/api/evaluate` | `POST` | Run BLEU, ROUGE & Perplexity Tests | - |
| `/health` | `GET` | Health Status Dashboard Probe | - |

---

## 🧪 Quality and Evaluation Methodology

The system evaluates models against reference conversations libraries:
- **BLEU-4**: Measures n-gram lexical overlap, penalizing repetitive generation patterns.
- **ROUGE-1/2/L**: Gauges recall accuracy over unigrams, bigrams, and Longest Common Subsequences.
- **Perplexity**: Tracks likelihood confidence distributions (lower perplexity denotes higher generation coherence).

Click **"Evaluation & Quality"** on the UI sidebar to view dynamic scorecard runs!

---

## 🤝 Contributing

We welcome contributions! Please open issues or submit pull requests.
1. Fork the Project.
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`).
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the Branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📄 License
Distributed under the **MIT License**. See `LICENSE` for details.
