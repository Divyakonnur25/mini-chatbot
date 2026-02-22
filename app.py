import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load a chat-trained model
model_name = "microsoft/DialoGPT-small"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Store conversation history
chat_history_ids = None

def chat(message, history):
    global chat_history_ids
    
    # Encode user input
    new_input_ids = tokenizer.encode(
        message + tokenizer.eos_token,
        return_tensors='pt'
    )

    # Append to chat history
    if chat_history_ids is not None:
        input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1)
    else:
        input_ids = new_input_ids

    # Generate response
    chat_history_ids = model.generate(
        input_ids,
        max_length=500,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

    # Decode only new response
    response = tokenizer.decode(
        chat_history_ids[:, input_ids.shape[-1]:][0],
        skip_special_tokens=True
    )

    return response


demo = gr.ChatInterface(
    fn=chat,
    title="🤖 Mini AI Chatbot",
    description="Chatbot built using DialoGPT and deployed on Hugging Face Spaces"
)

demo.launch()
