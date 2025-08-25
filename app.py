import validators
import streamlit as st
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader
from langchain_community.document_loaders import UnstructuredURLLoader
from dotenv import load_dotenv
import os

load_dotenv()
# initialise streamlit app
st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader('Summarize URL')

groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(api_key=groq_api_key,model_name="Llama3-8b-8192")

prompt_template = """
Summarize the given below content.
Content : {text}
"""

prompt = PromptTemplate(template=prompt_template , input_variables=["text"])

generic_url = st.text_input("URL" , placeholder="Enter the url" , label_visibility="collapsed")

if st.button("Summarize the entire URL"):

    if not generic_url.strip():
        st.error("URL is required")
    elif not validators.url(generic_url):
        st.error("Invalid url")
    else:
        # do
        try:
            with st.spinner("Waiting..."):
                if "youtube.com" in generic_url:
                    try:
                        loader = YoutubeLoader.from_youtube_url(
                            generic_url,
                            add_video_info=True
                        )
                    except Exception as e:
                        st.error(f"Failed to load YouTube video: {e}")
                        st.stop()
                else:
                    loader = UnstructuredURLLoader(urls=[generic_url],ssl_verify=False,
                                                    headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"})
                
                try:
                    docs = loader.load()
                except Exception as e:
                    st.error(f"Failed to load URL: {generic_url}\nError: {e}")
                    st.stop()
                chain = load_summarize_chain(llm=llm,chain_type="stuff" , prompt=prompt)
                output = chain.run(docs)
                st.success(output)
        except Exception as e:
            st.exception(f"error: {e}")