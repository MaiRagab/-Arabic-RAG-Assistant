import os
import streamlit as st
import requests
from rag_pipeline import answer_question, ABSTENTION


# Page Configuration
st.set_page_config(
    page_title="Arabic RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom Design
st.markdown("""
<style>

textarea {
    direction: rtl;
    text-align: right;
}

[data-testid="stMain"] p {
    text-align: right;
}

[data-testid="stSidebar"] {
    direction: ltr;
}

.stButton > button {
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# Main Title
st.title("📚 Arabic RAG Assistant")

st.write(
    "نظام للإجابة عن الأسئلة العربية "
    "بالاعتماد على المعلومات المسترجعة من المستندات."
)


# Sidebar
with st.sidebar:

    st.header("Settings")

    api_key = st.text_input(
        "Groq API Key",
        type="password"
    )

    api_key = api_key.strip() or os.getenv("GROQ_API_KEY")

    top_k = st.selectbox(
        "عدد المستندات المسترجعة",
        options=[1, 3],
        index=1
    )

    st.divider()

    st.subheader("System Information")

    st.write("Dataset: ArabicRAGB")
    st.write("Documents: 800")
    st.write("Embedding: Multilingual E5")
    st.write("Search Engine: FAISS")
    st.write("LLM: GPT-OSS 120B")


# Question Input
with st.form("question_form"):

    question = st.text_area(
        "اكتب سؤالك باللغة العربية",
        placeholder="متى انسحب العثمانيون من سوريا؟"
    )

    submitted = st.form_submit_button(
        "ابحث وأجب",
        use_container_width=True
    )


# RAG Pipeline
if submitted:

    st.session_state.pop("result", None)

    if not question.strip():

        st.warning("برجاء إدخال سؤال.")

    elif not api_key:

        st.warning("برجاء إدخال مفتاح Groq API.")

    else:

        try:

            with st.spinner("جاري البحث وتوليد الإجابة..."):

                result = answer_question(
                    question,
                    top_k=top_k,
                    api_key=api_key
                )

                st.session_state["result"] = result

        except requests.exceptions.HTTPError as error:

            st.error(
                f"API request failed: "
                f"{error.response.status_code}"
            )

        except requests.exceptions.RequestException:

            st.error("حدث خطأ في الاتصال بخدمة Groq.")

        except Exception:

            st.error("حدث خطأ أثناء تشغيل النظام.")


# Display Results
if "result" in st.session_state:

    result = st.session_state["result"]

    st.divider()

    st.subheader("السؤال")

    st.write(result["question"])

    st.subheader("الإجابة")

    if result["answer"].strip() == ABSTENTION:

        st.warning(result["answer"])

    else:

        st.success(result["answer"])

    st.divider()

    st.subheader("المصادر المسترجعة")

    st.caption(
        f"عدد المستندات: {len(result['passages'])}"
    )

    for i, passage in enumerate(result["passages"], start=1):

        with st.expander(
            f"Source {i} | Document ID: {passage['doc_id']}"
            f" | Score: {passage['score']:.4f}",
            expanded=True
        ):

            st.text_area(
                "النص الأصلي المسترجع",
                value=passage["text"],
                height=250,
                disabled=True,
                key=f"source_{i}_{passage['doc_id']}"
            )