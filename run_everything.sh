#!/usr/bin/env bash
# One-shot: set up, run every experiment with real local models, and build the result tables.
# Usage (macOS / Linux, from the repo folder):   bash run_everything.sh
# Progress is written to results/run_console.txt
set -u
cd "$(dirname "$0")"
MODEL_A="${MODEL_A:-qwen2.5:3b-instruct}"
MODEL_B="${MODEL_B:-llama3.2:3b}"
mkdir -p results logs
CONSOLE=results/run_console.txt
exec > >(tee -a "$CONSOLE") 2>&1
echo "=== start $(date) ==="

# 1. Python environment
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt || { echo "pip install failed"; exit 1; }
python --version

# 2. Ollama
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Install it from https://ollama.com/download and run this script again."; exit 1
fi
if ! curl -s http://localhost:11434/api/tags >/dev/null; then
  echo "starting ollama serve in the background"; (ollama serve > logs/ollama_serve.txt 2>&1 &); sleep 5
fi
ollama pull "$MODEL_A" && ollama pull "$MODEL_B" || { echo "model download failed"; exit 1; }

# 3. Unit tests (mock model, no LLM)
SM_BACKEND=mock python -m pytest -q || echo "WARNING: unit tests failed"

# 4. Archive any previous run (kept as evidence for the failure analysis), so the live log
#    contains ONLY the final runs
if [ -f logs/servicemate.jsonl ]; then
  A="logs/archive/run_$(date +%Y%m%d_%H%M)"; mkdir -p "$A"
  mv logs/servicemate.jsonl "$A/"; mv results/*.json results/REPORT_TABLES.md results/figures "$A/" 2>/dev/null
  cp results/run_console.txt "$A/" 2>/dev/null
  echo "previous run archived in $A"
fi
rm -f results/RUN_FINISHED
rm -rf runs state/*.json data/servicemate.db

# 5. All experiments + tables (about 60-120 minutes)
export SM_BACKEND=ollama SM_BASE_URL=http://localhost:11434
python -m experiments.run_all --prefix qwen --model "$MODEL_A" --model-b "$MODEL_B"

echo "=== done $(date) ==="
echo "Result tables: results/REPORT_TABLES.md   Log: logs/servicemate.jsonl"
touch results/RUN_FINISHED
