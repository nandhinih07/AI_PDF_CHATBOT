from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv

import shutil
import os

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_db = None


@app.get("/")
def home():
    return {"message": "Backend Running"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_db

    os.makedirs("uploads", exist_ok=True)

    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = text_splitter.split_documents(documents)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )

    vector_db = FAISS.from_documents(
        docs,
        embeddings
    )

    return {
        "message": "PDF uploaded successfully"
    }


@app.post("/ask")
async def ask_question(data: dict):
    global vector_db

    question = data["question"]

    if vector_db is None:
        return {
            "answer": "Upload PDF first"
        }

    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash"
    )

    retriever = vector_db.as_retriever()

    docs = retriever.invoke(question)

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
Answer the question based on the context below.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }