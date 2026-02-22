import gradio as gr
from transformers import pipeline

# Load GPT-2 model
generator = pipeline("text-generation", model="gpt2")

def chat(message, history):
    response = generator(
        message,
        max_length=100,
        num_return_sequences=1
    )
    return response[0]["generated_text"]

demo = gr.ChatInterface(
    fn=chat,
    title="🤖 Mini GPT-2 Chatbot",
    description="Deployed using Hugging Face Spaces"
)

demo.launch()