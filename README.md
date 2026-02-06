# FarmMatrix_RAG

Soil health analysis using a small RAG pipeline and Hugging Face models.

**What this project does**
- Loads a PDF (`document.pdf`) as research context and builds a FAISS-based vector index.
- Runs a simple RAG + decider graph to determine whether to use retrieved context or a fallback.
- Generates a professional PDF soil health report (`soil_health_report.pdf`).

## Prerequisites
- Python 3.10+ recommended
- A Hugging Face API token 

## Installation
1. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Windows cmd
.\.venv\Scripts\activate.bat
```

2. Install dependencies. Adjust as needed or create a `requirements.txt`:

```bash
pip install python-dotenv pydantic reportlab faiss-cpu sentence-transformers

```

## Configuration (secrets)
- Create a `.env` file in the repository root with your Hugging Face token and any other secrets.
- Example `.env` contents:

```
HUGGINGFACE_TOKEN=hf_XXXXXXXXXXXXXXXXXXXX
```



## Usage
Run the main script to generate a report:

```bash
python research.py
```

The script prints a console summary and writes `soil_health_report.pdf` to the current directory.

## Files of interest
- [research.py](research.py) — main script to run the pipeline and generate the PDF
- [document.pdf](document.pdf) — source research document used for retrieval 

