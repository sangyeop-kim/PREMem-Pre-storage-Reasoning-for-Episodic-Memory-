# PREMem: Pre-Storage Reasoning for Episodic Memory

This repository contains the implementation of PREMem, a novel approach for conversational memory that shifts complex reasoning processes from response generation to memory construction.

## Setup

### Environment Setup
```bash
conda create -n premem python=3.11.11
conda activate premem
pip install -r requirements.txt
```

### Dataset Download
The datasets used in this project are:
- LoCoMo: [CC-BY-NC-4.0 License](https://github.com/snap-research/locomo/blob/main/LICENSE.txt)
- LongMemEval: [MIT License](https://github.com/xiaowu0162/LongMemEval/blob/main/LICENSE)

Quick setup with provided dataset:
Download PREMem_dataset.zip from [Google Drive](https://drive.google.com/file/d/19LYeJ0SYU2MUsdpM_vZRiY8EbpMgWvMM/view?usp=drive_link), then:
```bash
unzip PREMem_dataset.zip
```

Alternatively, download datasets from source:
```bash
bash script/setup_dataset.sh
```

## Serving LLM with VLLM

The `serve_llm.sh` script supports various parameters:
- `-m, --model`: Model name (default: gemma3-27b)
- `-d, --device`: GPU device IDs (default: 0)
- `-t, --tensor_parallel_size`: Number of GPUs for tensor parallelism (default: 1)
- `-p, --port`: Port for the server (default: 8000)
- `-l, --max_model_len`: Maximum sequence length (default: 1024)
- `-g, --gpu_memory_utilization`: GPU memory utilization ratio (default: 0.9)

### Example Commands
```bash
# Basic usage
bash script/serve_llm.sh

# Specific model with single GPU
bash script/serve_llm.sh --model llama3.1-8b -t 1

# Multi-GPU setup with custom parameters
bash script/serve_llm.sh -m qwen2.5-72b -d 4,5,6,7 -t 4 -p 8001 -l 25000

# Serving multiple models on different ports
bash script/serve_llm.sh -m gemma3-4b -d 2 -t 1 -p 8001 -l 25000
bash script/serve_llm.sh -m qwen2.5-14b -d 3 -t 1 -p 8002 -l 25000
```

### Server Management
Check server status:
```bash
./script/check_llm.sh
```

Stop running servers:
```bash
./script/stop_llm.sh
```

## Running PREMem

### Step 1: Episodic Memory Extraction
```bash
python src/premem/run_extract_episodic_memory.py
python src/premem/save_episodic_embedding.py
```

### Step 2: Pre-Storage Reasoning
```bash
python src/premem/run_reasoning.py
python src/premem/save_reasoning.py
```

### Common Parameters
- `model_name`: Supported models include:
  - OpenAI models: `gpt-4.1-nano`, `gpt-4.1-mini`, `gpt-4.1`
  - Qwen models: `Qwen/Qwen2.5-72B-Instruct`, `Qwen/Qwen2.5-14B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`
  - Gemma models: `google/gemma-3-27b-it`, `google/gemma-3-12b-it`, `google/gemma-3-4b-it`, `google/gemma-3-1b-it`
- `api_base`: API endpoint (modify when using VLLM, e.g., `http://localhost:8001/v1`)
- `mode`: Set to `"ours/[model_name]"` when running `save_reasoning.py`

### Running Experiments
```bash
python src/experiment.py --dataset_name [dataset_name] \
                        --mode ours_final/[extract_and_reason_llm_model_name] \
                        --model_name [model_name] \
                        --batch_size [batch_size] \
                        --token_budget [token_budget] \
                        --api_base [api_base]
```

Where `extract_and_reason_llm_model_name` refers to the model used for both $LLM_{extract}$ and $LLM_{reason}$.

## Evaluation

Run evaluation with:
```bash
python -m src.evaluation.run --evaluate_with_gpt4 True --api_key OPENAI_API_KEY --load_path [results.jsonl path]
```

Experiment results are stored in the `output` folder.