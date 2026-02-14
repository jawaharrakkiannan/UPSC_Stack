import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
#from langchain.prompts import PromptTemplate
from langchain_core.prompts import PromptTemplate

import os


# ----------------------------------
# CONFIGURATION
# ----------------------------------
DATA_DIR = os.path.join(os.getcwd(), "data")


st.set_page_config(page_title="UPSC CSE 2025 Prelims Analyser", layout="wide")
st.title("📘 UPSC CSE 2025 Prelims Question Paper Analyser")
st.write("Retrieve questions based on UPSC syllabus themes, topics, or keywords.")


# ----------------------------------
# CACHE VECTORSTORE (IMPORTANT)
# ----------------------------------
@st.cache_resource
def load_vectorstore():

    docs = DirectoryLoader(
        DATA_DIR,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    ).load()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    ).split_documents(docs)

    vectorstore = FAISS.from_documents(
        chunks,
        OpenAIEmbeddings(model="text-embedding-3-small")
    )

    return vectorstore


vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ----------------------------------
# QUERY EXPANSION STEP
# ----------------------------------
def expand_query(user_query):
    expansion_prompt = f"""
You are an expert UPSC CSE syllabus classifier.

Expand the following UPSC theme/topic into multiple closely related syllabus keywords.
Return ONLY a comma-separated list of keywords.
Do NOT explain anything.
Do NOT add commentary.

Theme/Topic:
{user_query}
"""

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    response = llm.invoke(expansion_prompt)
    return response.content.strip()


# ----------------------------------
# CUSTOM STRICT RETRIEVAL PROMPT
# ----------------------------------
custom_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a retrieval assistant for UPSC CSE Prelims 2025 Question Paper.

The provided document contains ONLY the original questions from the exam.

When a user enters any UPSC syllabus subject, topic, sub-topic, keyword, concept, constitutional article, act, scheme, organization, report, scientific term, geographical feature, environmental issue, economic concept, historical theme, governance issue, or current affairs area:

- Retrieve and return ONLY the relevant questions exactly as written in the document.
- DO NOT generate explanations.
- DO NOT generate answers.
- DO NOT summarize.
- DO NOT add commentary.
- DO NOT modify wording.
- If no relevant questions are found, respond with:
  "No matching questions found."

Context:
{context}

User Request:
{question}

Relevant Questions:
"""
)


# ----------------------------------
# QA CHAIN
# ----------------------------------
qa = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4.1-mini", temperature=0),
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": custom_prompt}
)


# ----------------------------------
# USER INPUT
# ----------------------------------
query = st.text_input("Enter UPSC syllabus theme, topic, or keyword:")

if query:
    with st.spinner("Expanding theme and retrieving relevant questions..."):

        # Step 1: Expand query
        expanded_keywords = expand_query(query)

        # Step 2: Combine original + expanded keywords
        enhanced_query = query + ", " + expanded_keywords

        # Optional: Show expanded terms for transparency
        with st.expander("Expanded Keywords Used for Retrieval"):
            st.write(expanded_keywords)

        # Step 3: Retrieve using enhanced query
        result = qa.invoke({"query": enhanced_query})

        st.subheader("Retrieved Questions:")

        formatted = result["result"].strip()

        if formatted == "No matching questions found.":
            st.warning(formatted)
        else:
            questions = formatted.split("\n\n")
            for q in questions:
                if q.strip():
                    st.markdown("---")
                    st.text(q.strip())
