import gradio as gr
from rag_chain import ask_question

def chat(user_message, history):
    bot_message = ask_question(user_message)
    history.append((user_message, bot_message))
    return "", history

with gr.Blocks() as demo:
    gr.Markdown("## 📚 Local Study Assistant (Fine-tuned + RAG)")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(placeholder="Ask me anything from your book + notes...")
    clear = gr.Button("Clear Chat")

    msg.submit(chat, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: None, None, chatbot, queue=False)

demo.launch()
