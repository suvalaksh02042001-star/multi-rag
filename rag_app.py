import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 6

PROMPT = ChatPromptTemplate.from_template(
    """You answer questions using ONLY the context below. Each context block is
labelled with its file name and page number.

Rules:
- If the answer is not in the context, say you could not find it in the uploaded documents.
- If different documents give conflicting answers, do NOT pick one. State clearly
  that the documents disagree and say what each file says, naming file and page.
- Be concise. Mention the file name and page for key facts.

Context:
{context}

Question: {question}

Answer:"""
)

st.set_page_config(page_title="Multi-PDF RAG", page_icon="📚")
st.title("📚 Multi-PDF RAG with Sources")

if not os.environ.get("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Set it in the terminal and restart.")
    st.stop()


def build_store(files):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.getbuffer())
            tmp_path = tmp.name
        try:
            pages = PyPDFLoader(tmp_path).load()
        finally:
            os.remove(tmp_path)

        for p in pages:
            p.metadata["source"] = f.name
            p.metadata["page"] = int(p.metadata.get("page", 0)) + 1
        chunks.extend(splitter.split_documents(pages))

    if not chunks:
        return None, 0
    store = FAISS.from_documents(chunks, OpenAIEmbeddings())
    return store, len(chunks)


files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if files:
    st.write("**Uploaded:** " + ", ".join(f.name for f in files))
    signature = tuple((f.name, f.size) for f in files)

    rebuild = st.button("Build / rebuild index")
    if rebuild or ("store" not in st.session_state):
        with st.spinner("Chunking and embedding..."):
            store, n = build_store(files)
        if store is None:
            st.error("No text found. Scanned PDFs need OCR first.")
        else:
            st.session_state.store = store
            st.session_state.signature = signature
            st.session_state.n_chunks = n
    elif st.session_state.get("signature") != signature:
        st.info("Files changed. Click 'Build / rebuild index' to re-index.")

if "store" in st.session_state:
    st.success(f"Indexed {st.session_state.n_chunks} chunks.")

    question = st.text_input("Ask a question across all your documents")
    if question:
        retriever = st.session_state.store.as_retriever(
            search_type="mmr", search_kwargs={"k": TOP_K, "fetch_k": 20}
        )
        docs = retriever.invoke(question)

        context = "\n\n".join(
            f"[{d.metadata['source']} - page {d.metadata['page']}]\n{d.page_content}"
            for d in docs
        )
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        with st.spinner("Thinking..."):
            answer = (PROMPT | llm).invoke(
                {"context": context, "question": question}
            ).content

        st.markdown(f"**Q:** {question}")
        st.markdown(f"**A:** {answer}")

        sources = sorted({(d.metadata["source"], d.metadata["page"]) for d in docs})
        st.markdown("**Sources:** " + " | ".join(f"{s} - page {p}" for s, p in sources))

        if len(sources) >= 5:
            st.warning(
                f"This answer draws on {len(sources)} different pages. "
                "Consider a smaller chunk size or a smaller k."
            )

        with st.expander("Show retrieved passages"):
            for d in docs:
                st.caption(f"{d.metadata['source']} - page {d.metadata['page']}")
                st.write(d.page_content)