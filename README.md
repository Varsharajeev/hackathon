# Intelligent Multi-Mode Conversational AI Agent

A hackathon-ready Streamlit chatbot that intelligently routes user queries to one of three modes:

1. **General Chat Mode** — Uses only the LLM.
2. **Web Search Mode** — Uses DuckDuckGo search for current information.
3. **RAG Mode** — Uses uploaded PDF documents and a ChromaDB vector store.

## Features

- Streamlit chat interface with conversation history
- Intelligent routing to General, Web, or RAG mode
- PDF upload, document chunking, embedding, and ChromaDB persistence
- DuckDuckGo search and summarization
- Source citations and retrieval confidence
- Session memory via Streamlit state
- Tool usage visualization and routing explanation

## Project Structure

```
project/
│
├── app.py
├── agent/
│   ├── graph.py
│   ├── router.py
│   ├── state.py
├── rag/
│   ├── ingest.py
│   ├── retriever.py
├── tools/
│   ├── web_search.py
├── utils/
│   ├── llm.py
├── data/
│   ├── uploads/
├── chroma_db/
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

1. Clone or copy this repository to your local machine.
2. Create a virtual environment for Python 3.11+.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Copy `.env.example` to `.env` and add your API keys:

```bash
cp .env.example .env
```

5. Set your environment variables or use the `.env` file.

## Usage

Run the Streamlit app:

```bash
streamlit run app.py
```

Then open the browser URL shown by Streamlit.

## Notes

- General mode handles standard questions and coding requests.
- Web mode retrieves live information via DuckDuckGo.
- RAG mode answers questions from uploaded PDF content.
- If no PDFs are indexed, the router will avoid RAG mode.
- Source citations and retrieved document context are displayed for transparency.

## Troubleshooting

- Ensure `GROQ_API_KEY` is set and valid.
- Upload at least one PDF before asking RAG-specific questions.
- If ChromaDB fails, delete `chroma_db/` and re-index PDFs.
- If the Groq call fails, confirm network access and API quota.
