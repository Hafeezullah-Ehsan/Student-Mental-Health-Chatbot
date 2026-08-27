import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import requests
load_dotenv()
# === Config ===
FAISS_INDEX_PATH = "student_qa_index.faiss"
CHUNKS_PATH = "student_qa_chunks.pkl"
MODEL_NAME = "all-mpnet-base-v2"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-20b"

# === Load resources ===
print("📦 Loading FAISS index and chunk data...")
with open(CHUNKS_PATH, "rb") as f:
    chunk_list = pickle.load(f)

# Load the FAISS index
index = faiss.read_index(FAISS_INDEX_PATH)

# Debugging: Check the type of the index
print(f"Loaded FAISS index type: {type(index)}")  # Should print <class 'faiss.swigfaiss.py::Index'>

if not isinstance(index, faiss.Index):
    raise TypeError(f"Failed to load FAISS index, got {type(index)} instead of 'faiss.Index'.")

embedder = SentenceTransformer(MODEL_NAME)

# === RAG Retrieval Function ===
def retrieve_context(query, top_k=5):
    query_embedding = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, top_k)
    context = "\n".join([chunk_list[i] for i in indices[0]])
    return context

# === Call Groq ===
def query_llama_groq(prompt, model=GROQ_MODEL):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful mental health assistant for students."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7
    }
    response = requests.post(url, headers=headers, json=body)
    print("GROQ RESPONSE:", response.json())
    return response.json()['choices'][0]['message']['content']

# === Flask App ===
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    query = data.get("query", "")

    if not query:
        return jsonify({"error": "Missing 'query' in request."}), 400

    # Retrieve context from FAISS
    context = retrieve_context(query)
    prompt = f"Context:\n{context}\n\nUser Query: {query}\nAnswer:"

    # Get model response from Groq
    answer = query_llama_groq(prompt)

    return jsonify({"response": answer})

# === Run App ===
if __name__ == "__main__":
    app.run(debug=True)
