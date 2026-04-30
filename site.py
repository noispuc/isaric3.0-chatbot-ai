import streamlit as st
from agent import get_isaac_agent

st.set_page_config(page_title="Isaac ISARIC Agent", page_icon="🩺")
st.title("Isaac Interface")

@st.cache_resource
def init_agent():
    return get_isaac_agent()

isaac = init_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("Como posso ajudar com informações da ISARIC?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Consultando base de dados ISARIC..."):
            try:
                response = isaac(prompt)["output"]
            except Exception as e:
                response = "Desculpe, ocorreu um erro ao processar sua pergunta."
                st.error(f"Erro interno: {e}")
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})