from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_core.callbacks.manager import CallbackManager
from langchain_core.callbacks.stdout import StdOutCallbackHandler
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_community.llms import HuggingFacePipeline
from pypdf import PdfReader
from langchain_groq import ChatGroq
import os

os.environ["API_KEY"] = "your groq api key"
def extract_pdf_text(pdf_file):
    reader=PdfReader(pdf_file)
    text=""

    for page in reader.pages:
        text+=page.extract_text() or ""
    return text
def build_vectorstore(text):
    # split text
    splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separator="\n"
    )
    chunks = splitter.split_text(text)
    # embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # vector store
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    return vector_store
def summarize_with_llm(vector_store,style="short",model_name="llama-3.3-70b-versatile"):

    llm=ChatGroq(api_key=os.getenv("your api key"), model=model_name)
    #retreival QA chain
    qa_chain=RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(),
        chain_type="stuff"
    )
    if style == "short":
        prompt = "Summarize this PDF in a short, clear paragraph."
    elif style == "detailed":
        prompt = "Summarize this PDF in a detailed explanation."
    elif style == "bullets":
        prompt = "Summarize this PDF as concise bullet points."
    else:
        prompt = "Summarize this PDF in simple language."

    #ask for summery
    summary=qa_chain.run(query=prompt)
    return summary


