import streamlit as st
import os

from utils import extract_pdf_text, build_vectorstore,summarize_with_llm


def main():
    st.set_page_config(page_title="PDF Summarizer")
    st.title("PDF Summarizer App")
    st.write("This app summarizes PDF files in just a few seconds")
    st.divider()

    pdf=st.file_uploader("Upload PDF", type="pdf")

    submit=st.button("Summarize",key="summary_btn_top")
    style = st.radio(
        "Select summary style:",
        options=["short", "detailed", "bullets"]
    )

    if pdf:
        st.success("pdf uploaded successfully")
    if submit:
        if not pdf:
            st.error("Please upload a PDF file")
        else:
            with st.spinner("Summarizing..."):
                text=extract_pdf_text(pdf)
                vector_store=build_vectorstore(text)
                summary=summarize_with_llm(vector_store, style=style)
                st.subheader("Summary:")
                st.write(summary)

if __name__ == "__main__":
    main()