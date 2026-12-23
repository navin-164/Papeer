# Groq migration (Windows)

1. Create a Groq API key at https://console.groq.com/keys.
2. Copy `.env.example` to `.env`.
3. Put your key in `GROQ_API_KEY` in `.env`. Keep the key private.
4. Open a terminal in the project folder and activate your existing environment.
5. Install the updated dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

6. Start the app:

   ```powershell
   streamlit run app.py
   ```

The first run downloads `sentence-transformers/all-MiniLM-L6-v2` for local embeddings.
An internet connection is needed for this initial download. Later embedding operations
run locally. The new Qdrant collections end in `_hf384`; re-upload/reload documents in
each session because the previous collections contain 1536-dimensional OpenAI vectors.

The runtime application no longer requires `OPENAI_API_KEY` or calls OpenAI for chat
or embeddings. `evaluate.py` is a separate DeepEval evaluation workflow and may still
require an LLM provider configuration of its own; it is not part of normal Streamlit
chat execution.
