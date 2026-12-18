!pip install -q -U langchain langchain-community langchain-google-genai langchain-huggingface langchain-text-splitters faiss-cpu pypdf sentence-transformers gradio

import os
import gradio as gr

from getpass import getpass
from google.colab import files

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

api_key = getpass("Enter your Gemini API Key: ").strip()

if api_key.startswith("GOOGLE_API_KEY="):
    api_key = api_key.replace("GOOGLE_API_KEY=", "", 1).strip()

if not api_key:
    raise ValueError("Gemini API Key is missing!")

os.environ["GOOGLE_API_KEY"] = api_key

uploaded = files.upload()

if not uploaded:
    raise ValueError("Please upload a PDF file!")

pdf_path = list(uploaded.keys())[0]

loader = PyPDFLoader(pdf_path)
documents = loader.load()

if not documents:
    raise ValueError("No readable text found in PDF!")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

if not chunks:
    raise ValueError("No text chunks generated!")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.2
)


def get_answer(question):

    docs = vector_db.similarity_search(
        question,
        k=4
    )

    if not docs:
        return (
            "The answer is not available in the uploaded PDF.",
            []
        )

    context = "\n\n".join(
        [
            f"Page {doc.metadata.get('page', 0) + 1}:\n"
            f"{doc.page_content}"
            for doc in docs
        ]
    )

    prompt = f"""
You are an intelligent PDF chatbot.

Answer the question using ONLY
the information in the provided context.

If the answer is not available,
say:
"The answer is not available in the uploaded PDF."

Give a clear and simple answer.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = llm.invoke(prompt)
    content = response.content

    if isinstance(content, str):
        answer = content

    elif isinstance(content, list):
        answer = "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        )

    else:
        answer = str(content)

    sources = []

    for doc in docs:

        page = doc.metadata.get("page", 0) + 1

        source = doc.metadata.get(
            "source",
            pdf_path
        )

        sources.append(
            f"{source} | Page {page}"
        )

    sources = list(dict.fromkeys(sources))

    return answer, sources


def chat(message, history):

    if not message.strip():
        return "Please enter a question."

    try:

        answer, sources = get_answer(message)

        source_text = "\n".join(
            [f"- {source}" for source in sources]
        )

        return (
            answer
            + "\n\n📄 SOURCES:\n"
            + source_text
        )

    except Exception as e:

        return f"Error: {str(e)}"


demo = gr.ChatInterface(
    fn=chat,
    title="📚 AI PDF Chatbot",
    description=(
        "Upload your PDF and ask questions "
        "using Gemini LLM, FAISS and RAG."
    ),
    examples=[
        "What is Artificial Intelligence?",
        "Explain the main topics in this PDF.",
        "What are the real-world applications of AI?"
    ]
)

demo.launch(share=True)
