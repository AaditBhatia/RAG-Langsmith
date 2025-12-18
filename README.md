# LangSmith Observability Quickstart

A RAG (Retrieval-Augmented Generation) system with LangSmith observability for chess strategy PDFs.

## What This Does

This project demonstrates how to build a RAG system that:
- Extracts text from multiple PDF files
- Chunks content intelligently for retrieval
- Answers questions using OpenAI's GPT-4
- Tracks everything with LangSmith observability

## Step 1: Basic Setup

Following the [LangSmith observability quickstart](https://docs.langchain.com/langsmith/observability-quickstart).

The key is wrapping your OpenAI client:

```python
from langsmith.wrappers import wrap_openai  # traces openai calls

client = wrap_openai(OpenAI())  # log traces by wrapping the model calls
```

That's it. Every call gets traced automatically.

## Step 2: Setting Up PDF Extractor

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install openai langsmith pdfplumber
```

### Environment Variables

Create a `.env` file:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="your-langsmith-key"
export OPENAI_API_KEY="your-openai-key"
```

Then source it:

```bash
source .env
```

### Running the App

```bash
python app.py
```

## Issues I Fixed

### 1. Token Limit Exceeded

**Error:**
```
Error code: 429 - Request too large for gpt-4o-mini
Limit 200000, Requested 241619
```

**Fix:** Reduced chunk sizes from 1500 to 600 characters and limited retrieval to top 2 chunks.

### 2. Corrupted PDF Files

**Error:**
```
Data-loss while decompressing corrupted data
```

**Fix:** Don't use corrupted PDFs lol. Use `pdfplumber` instead of `PyPDF2` for better extraction.

### 3. Poor Retrieval Results

**Problem:** The system wasn't finding relevant content because chunks were too large (478k+ characters each).

**Fix:** Implemented sentence-based chunking with a 600-character limit. This creates thousands of smaller, more relevant chunks instead of 3 massive ones.

**Before chunking fix:**
```
Answer: The provided information does not specifically outline 
the key principles for improving in dynamics in chess...
```

**After chunking fix:**
```
Answer: The key principles for improving in dynamics in chess include:

1. Seizing the Initiative: Focus on taking control of the game...
2. Coordination of Pieces: Aim for active and well-coordinated pieces...
3. Exploiting Tactical Opportunities: Be attentive to tactical opportunities...
4. Calculated Decision-Making: Approach each decision with precise calculation...
5. Understanding Imbalances: Recognize the imbalances in the position...
```

Much better!

## LangSmith Dashboard

The cool part is seeing everything in LangSmith:

### Performance Metrics
![Performance graphs](image.png)

### Cost Analysis
Track costs, cost per token, and p50 latency:
![Cost metrics](image-1.png)

### Request Dashboard
![Dashboard overview](image-4.png)

### Successful Requests
See exactly what worked:
![Successful requests](image-3.png)

### Error Tracking
And guess what, I can see exact errors here:
![Error details](image-2.png)

What's so cool is we can also see the cost per request. Makes it easy to optimize and debug.

## Features

- Automatically loads all PDFs from `data/` directory
- Interactive question-answering interface
- Keyword-based retrieval with relevance scoring
- Full observability with LangSmith
- Cost tracking per request
- Error monitoring and debugging

## Usage

```bash
source .env && python app.py
```

## Next Steps - 
Start using threads https://docs.langchain.com/langsmith/threads

Commands:
- Type your question to get answers from the PDFs
- Type `debug` to see chunk samples
- Type `quit` or `exit` to stop


