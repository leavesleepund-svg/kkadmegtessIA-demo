import streamlit as st
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

st.title("🤖 kkadmegtessIA - Chat")
st.write("Modèle Qwen2.5-0.5B fine-tuné (LoRA). Posez vos questions en français !")

# Token Hugging Face (depuis secrets Streamlit ou env)
hf_token = None
try:
    hf_token = st.secrets["HF_TOKEN"]
except Exception:
    hf_token = os.environ.get("HF_TOKEN")

@st.cache_resource
def load_model(token):
    base = "Qwen/Qwen2.5-0.5B-Instruct"
    adapter = "CJDGFJDF/kkadmegtessIA"
    tok = AutoTokenizer.from_pretrained(adapter, token=token)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, token=token)
    model = PeftModel.from_pretrained(model, adapter, token=token)
    model.eval()
    return model, tok

model, tok = load_model(hf_token)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Votre message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        messages = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120, temperature=0.7, top_p=0.9, do_sample=True)
        resp = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        st.markdown(resp)
        st.session_state.messages.append({"role": "assistant", "content": resp})
