# app.py
import gradio as gr
import os
import tempfile
import PyPDF2
import docx
from sentence_transformers import SentenceTransformer
import faiss
from groq import Groq
from dotenv import load_dotenv
import numpy as np
import logging

# --------------------------
# Setup logging
# --------------------------
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(message)s")

# --------------------------
# Load environment
# --------------------------
load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")
if not groq_key:
    raise ValueError("Please set GROQ_API_KEY in your .env")
groq_client = Groq(api_key=groq_key)

# --------------------------
# File text extraction
# --------------------------
def extract_text(file):
    filename = getattr(file, "name", None)
    logging.debug(f"Received file: {filename}")
    if not filename:
        return "❌ Could not read file name."
    
    filename = filename.lower()
    
    try:
        if filename.endswith(".pdf"):
            logging.debug("Processing PDF file...")
            reader = PyPDF2.PdfReader(file)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            logging.debug(f"PDF text (first 100 chars): {text[:100]}...")
            return text

        elif filename.endswith(".docx"):
            logging.debug("Processing DOCX file...")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
                tmp.write(file.read())
                tmp.flush()
                doc = docx.Document(tmp.name)
            text = "\n".join(p.text for p in doc.paragraphs)
            logging.debug(f"DOCX text (first 100 chars): {text[:100]}...")
            return text

        elif filename.endswith(".txt"):
            logging.debug("Processing TXT file...")
            # If file is a path string, open it
            if isinstance(file, str):
                with open(file, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            else:
                # If file-like object
                content = file.read()
                if isinstance(content, bytes):
                    content = content.decode("utf-8", errors="ignore")
            logging.debug(f"TXT text (first 100 chars): {content[:100]}...")
            return content.strip()

        else:
            return "❌ Unsupported file type. Please upload PDF, DOCX, or TXT."
    
    except Exception as e:
        logging.exception("Error extracting text:")
        return f"❌ Failed to read file: {str(e)}"

# --------------------------
# Chunking text
# --------------------------
def chunk_text(text, chunk_size=500):
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start = end
    logging.debug(f"Total chunks created: {len(chunks)}")
    return chunks

# --------------------------
# Build FAISS index
# --------------------------
def build_index(chunks, model_name="all-MiniLM-L6-v2"):
    logging.debug("Building FAISS index...")
    model = SentenceTransformer(model_name)
    embs = model.encode(chunks, convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(embs)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    logging.debug(f"FAISS index built with {index.ntotal} vectors.")
    return model, index, embs

# --------------------------
# Groq GPT-OSS query
# --------------------------
def generate_with_groq(system_prompt, user_prompt):
    logging.debug(f"Generating answer with Groq...")
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20B",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=512,
    )
    answer = response.choices[0].message.content.strip()
    logging.debug(f"Groq answer: {answer[:100]}...")
    return answer

# --------------------------
# Retrieve top chunks using FAISS
# --------------------------
def retrieve(index, model, chunks, question, k=4):
    q_emb = model.encode([question], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    top_chunks = [chunks[i] for i in I[0] if i != -1]
    logging.debug(f"Top FAISS scores: {D[0].tolist()}")
    return top_chunks, D[0].tolist()

# --------------------------
# State
# --------------------------
state = {"chunks": None, "index": None, "model": None}

# --------------------------
# Upload file
# --------------------------
def upload_file(file):
    if not file:
        return "⚠️ Please upload a file first."
    text = extract_text(file)
    if not text.strip():
        return "❌ Could not extract text from file."
    chunks = chunk_text(text)
    model, index, _ = build_index(chunks)
    state.update({"chunks": chunks, "index": index, "model": model})
    return f"✅ File processed successfully — {len(chunks)} chunk(s) created."

# --------------------------
# Ask a question
# --------------------------
def ask_question(question, k=4, threshold=0.01):
    if not state.get("index"):
        return "⚠️ Please upload a document first."
    if not question.strip():
        return "⚠️ Please enter a question."
    
    top_chunks, scores = retrieve(state["index"], state["model"], state["chunks"], question, k=k)
    best_score = max(scores) if scores else 0.0
    
    context = "\n\n---\n\n".join(top_chunks) if top_chunks else ""
    
    system_prompt = (
        "You are a helpful assistant that answers questions using only the provided context. "
        "If the answer is not in the context, provide a polite response saying you could not find relevant information."
    )
    
    if best_score < threshold or not context:
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nRespond politely indicating the answer is not found."
    else:
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
    
    answer = generate_with_groq(system_prompt, user_prompt)
    return answer

# --------------------------
# Gradio UI
# --------------------------
with gr.Blocks(title="DocRAG – Groq GPT-OSS") as demo:
    gr.Markdown("## 📘 DocRAG — Ask Your Document (Groq GPT-OSS)")

    with gr.Row():
        file = gr.File(label="Upload PDF / DOCX / TXT", file_types=[".pdf", ".docx", ".txt"])
        upload_status = gr.Textbox(label="Upload Status")
    file.upload(upload_file, inputs=file, outputs=upload_status)

    question = gr.Textbox(
        label="Ask a Question",
        placeholder="e.g. I want to know about Education",
    )
    answer = gr.Textbox(label="Answer", lines=8)
    ask_btn = gr.Button("Ask")

    ask_btn.click(ask_question, inputs=question, outputs=answer)
    question.submit(ask_question, inputs=question, outputs=answer)

demo.launch()
