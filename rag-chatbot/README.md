RAG Chatbot


* Features
No hallucination (strict context-based answers)
Supports PDF, TXT, HTML
Shows sources


* Tech Stack
LangChain
FAISS
Sentence Transformers
HuggingFace


* How to Run
pip install -r requirements.txt
python app.py


* Workflow
Load documents
Split into chunks
Create embeddings
Store in FAISS
Retrieve top-K
Generate answer using LLM