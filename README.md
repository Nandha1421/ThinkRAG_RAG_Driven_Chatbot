# RAG Chatbot

A production-ready Retrieval-Augmented Generation (RAG) chatbot for daily use with OpenAI and LangChain.

## Features

✅ PDF document loading and processing  
✅ Text chunking with overlap  
✅ Vector embeddings using HuggingFace  
✅ FAISS vector database for fast retrieval  
✅ Interactive chat interface  
✅ Source document tracking  
✅ Error handling and logging  

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Edit `.env` file and add your OpenAI API key:

```
OPENAI_API_KEY=your_actual_openai_api_key_here
```

Get your API key from: https://platform.openai.com/api-keys

### 3. Add PDF Document

Place your PDF file in the `data/` folder:

```
data/
└── data.pdf
```

### 4. Run the Chatbot

```bash
python app.py
```

## Usage

Once running, you can:

- Ask questions about your PDF content
- Type `exit` or `quit` to stop
- Press `Ctrl+C` to interrupt

Example interaction:

```
You: What is the main topic of this document?
🤖 Answer: The document primarily focuses on...
📚 Sources:
  - Page 1
  - Page 3
```

## Architecture

1. **PDF Loader**: Extracts text from PDF documents
2. **Text Splitter**: Chunks text with overlap for context preservation
3. **Embeddings**: Converts text chunks to vector embeddings (HuggingFace)
4. **Vector Store**: FAISS database for efficient similarity search
5. **LLM**: OpenAI GPT for generating contextual answers
6. **Retrieval QA**: Combines retrieval and generation for RAG

## Troubleshooting

- **"OPENAI_API_KEY not found"**: Ensure `.env` file has valid API key
- **"PDF file not found"**: Add a PDF to `data/` folder
- **Slow first run**: Model downloading happens on first use (normal)

## Requirements

- Python 3.8+
- OpenAI API key
- Internet connection (for model downloads)
