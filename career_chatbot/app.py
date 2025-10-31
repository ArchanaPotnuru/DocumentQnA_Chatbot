import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.chat_models import AzureChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain_openai import AzureOpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import ConversationChain, create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
HF_API_KEY = os.getenv("HF_API_KEY")
INDEX_NAME = "handson-chatbot-index"

st.set_page_config(page_title="Hands-on Chatbot", layout="wide")
st.title("Hands-on Chatbot (Azure/Hugging Face + Pinecone)")

st.sidebar.header("Settings")
model_choice = st.sidebar.selectbox(
    "Choose Model:",
    options=["azure", "huggingface"],
    format_func=lambda x: "Azure OpenAI" if x == "azure" else "Hugging Face",
)
custom_system_prompt = st.sidebar.text_input("Custom System Prompt (optional):")
pinecone_enabled = st.sidebar.checkbox("Enable Pinecone Retrieval", value=True)
uploaded_pdf = st.sidebar.file_uploader("Upload PDF (for Pinecone Retrieval)", type=["pdf"])

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "pdf_uploaded" not in st.session_state:
    st.session_state.pdf_uploaded = False
if "pinecone_index" not in st.session_state:
    st.session_state.pinecone_index = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)

def get_llm(model_choice: str):
    if model_choice == "azure":
        return AzureChatOpenAI(
            openai_api_key=AZURE_OPENAI_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            openai_api_version="2023-05-15",
            deployment_name=DEPLOYMENT_NAME,
            openai_api_type="azure",
            temperature=0.2,
        )
    elif model_choice == "huggingface":
        from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
        llm_base = HuggingFaceEndpoint(
            repo_id="mistralai/Mistral-7B-Instruct-v0.2",
            huggingfacehub_api_token=HF_API_KEY,
            max_new_tokens=512,
            temperature=0.2,
        )
        return ChatHuggingFace(llm=llm_base)

def setup_pinecone_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    if INDEX_NAME not in [x.name for x in pc.list_indexes()]:
        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(INDEX_NAME)

def store_pdf_in_pinecone(pdf_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        temp_path = tmp.name
    pdf_loader = PyPDFLoader(temp_path)
    docs = pdf_loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n"], chunk_size=10000, chunk_overlap=100
    )
    chunks = text_splitter.split_documents(docs)
    embeddings = AzureOpenAIEmbeddings(
        deployment="text-embedding-3-small",
        model="text-embedding-3-small",
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        openai_api_key=AZURE_OPENAI_KEY,
        openai_api_version="2023-05-15",
        openai_api_type="azure",
        chunk_size=2048,
    )
    return PineconeVectorStore.from_documents(
        chunks,
        embedding=embeddings,
        index_name=INDEX_NAME,
    )

llm = get_llm(model_choice)

default_system_prompt = (
    "You are a helpful and knowledgeable AI assistant. "
    "Your goal is to answer questions, provide information, and assist the user in any topic they request. "
    "If you do not know an answer, state clearly that you are unsure and offer to help with related information."
)
if pinecone_enabled:
    retrieval_system_prompt = (
        "You are a helpful AI assistant.\n"
        "Answer ONLY using information provided in the retrieved context below.\n"
        "If the context does not help answer the user's question, reply: \"Sorry, I can't answer that from the uploaded content.\""
    )
else:
    retrieval_system_prompt = default_system_prompt

system_prompt = custom_system_prompt.strip() if custom_system_prompt.strip() else (retrieval_system_prompt if pinecone_enabled else default_system_prompt)

if pinecone_enabled:
    if uploaded_pdf is not None:
        pdf_bytes = uploaded_pdf.read()
        if st.session_state.pinecone_index is None:
            st.session_state.pinecone_index = setup_pinecone_index()
        vectorstore = store_pdf_in_pinecone(pdf_bytes)
        st.session_state.vectorstore = vectorstore
        st.session_state.pdf_uploaded = True
        st.success("PDF uploaded and indexed successfully.")
    elif st.session_state.pdf_uploaded and st.session_state.vectorstore is not None:
        vectorstore = st.session_state.vectorstore
    else:
        st.info("Upload a PDF to enable Pinecone retrieval.")
else:
    st.session_state.vectorstore = None
    st.session_state.pdf_uploaded = False

user_input = st.text_input("Your Message:")
send_clicked = st.button("Send")

def run_chat(user_input):
    st.session_state.chat_history.append({"role": "User", "text": user_input})
    memory = st.session_state.memory
    messages = []
    for msg in st.session_state.chat_history:
        if msg["role"].lower() == "user":
            messages.append({"role": "human", "content": msg["text"]})
        else:
            messages.append({"role": "ai", "content": msg["text"]})
    memory.chat_memory.messages = messages

    if pinecone_enabled and st.session_state.vectorstore and model_choice == "azure":
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 2})
        contextualize_question_prompt = ChatPromptTemplate.from_messages([
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            ("system", "Given the above conversation, create a search query to find relevant information."),
        ])
        history_aware_retriever = create_history_aware_retriever(
            llm=llm,
            retriever=retriever,
            prompt=contextualize_question_prompt,
        )
        retrieval_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "Based on the following context:\n{context}\n\nAnswer the user's question:\n{input}"),
        ])
        combine_docs_chain = create_stuff_documents_chain(llm, retrieval_prompt)
        retrieval_chain = create_retrieval_chain(history_aware_retriever, combine_docs_chain)
        response = retrieval_chain.invoke({
            "input": user_input,
            "chat_history": memory.load_memory_variables({}).get("history", [])
        })
        ai_response = response.get("answer", "")
    else:
        conversation_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{input}"),
            ]
        )
        chain = ConversationChain(llm=llm, memory=memory, prompt=conversation_prompt)
        ai_response = chain.invoke({"input": user_input})["response"]

    st.session_state.chat_history.append({"role": "AI", "text": ai_response})

if send_clicked and user_input:
    run_chat(user_input)

st.markdown("### Conversation")
for msg in st.session_state.chat_history:
    st.markdown(f"**{msg['role']}**: {msg['text']}")
