import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import threading
import time

st.title("Apertus-70B Streaming Demo")

prompt = st.text_area("Enter your prompt:", height=150)

@st.cache_resource(show_spinner=True)
def load_model():
    model_name = "swiss-ai/Apertus-70B-Instruct-2509"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    return model, tokenizer

model, tokenizer = load_model()

def generate_text(prompt, max_tokens=1024):
    messages_think = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages_think, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    thread = threading.Thread(
        target=model.generate,
        kwargs={
            **model_inputs,
            "max_new_tokens": max_tokens,
            "streamer": streamer
        }
    )
    thread.start()
    return streamer, thread

if st.button("Generate"):
    if prompt.strip() == "":
        st.warning("Please enter a prompt first!")
    else:
        # Placeholder for streaming text
        output_container = st.empty()
        generated_text = ""

        streamer, thread = generate_text(prompt)

        # Update using st.empty().write(), not text_area repeatedly
        for idx, token in enumerate(streamer):
            generated_text += token
            output_container.text_area("Output", value=generated_text, height=300, key=f"{idx}")

        thread.join()
