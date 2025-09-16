# LLM Classifier API (FastAPI + LangChain + Llama 3.1 via Ollama)

## 🚀 Setup

1. Install [Ollama](https://ollama.com) and pull model:
   ```bash
   ollama pull llama3.1:8b
   ollama serve

2. Create virtualenv & install deps:
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

3. Run API:
uvicorn app.main:app --reload --port 8000

4. Test:
curl -X POST "http://127.0.0.1:8000/classify" \
  -H "Content-Type: application/json" \
  -d '{"text":"You are worthless and I hate you","mode":"zero"}'

Evaluation:
python eval/run.py --mode zero
