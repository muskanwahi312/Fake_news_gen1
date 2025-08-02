!pip install -q transformers torch gradio
import gradio as gr
from transformers import pipeline, GPT2LMHeadModel, GPT2Tokenizer, AutoTokenizer, AutoModelForSequenceClassification
import torch

# === Load Detection Model ===
detect_tokenizer = AutoTokenizer.from_pretrained("mrm8488/bert-tiny-finetuned-fake-news-detection")
detect_model = AutoModelForSequenceClassification.from_pretrained("mrm8488/bert-tiny-finetuned-fake-news-detection")
detect_pipeline = pipeline("text-classification", model=detect_model, tokenizer=detect_tokenizer)

# === Load GPT-2 Model for Generation ===
generator_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
generator_model = GPT2LMHeadModel.from_pretrained("gpt2")
generator_model.eval()

# === Generate Fake News ===
def generate_fake_news(prompt):
    inputs = generator_tokenizer.encode(prompt, return_tensors="pt")
    outputs = generator_model.generate(inputs, max_length=150, do_sample=True, top_k=50, top_p=0.95, temperature=0.9)
    return generator_tokenizer.decode(outputs[0], skip_special_tokens=True)

# === Improved Fake News Detection with Patch ===
def detect_news(text):
    known_fake = [
        " elephant is the president of india",
        "earth is flat",
        "moon is made of cheese"
    ]
    if text.lower().strip() in known_fake:
        return "🟥 Fake News (Rule-Based)\nConfidence: 1.00"

    result = detect_pipeline(text[:512])[0]
    label = result['label']
    score = result['score']
    if label == "LABEL_0":
        return f"🟥 Fake News\nConfidence: {score:.2f}"
    else:
        return f"🟩 Real News\nConfidence: {score:.2f}"

# === Custom Theme Styling (Fun + Colorful) ===
custom_css = """
body {
    background: #111;
    color: #fff;
}
.gr-button {
    font-size: 16px;
    font-weight: bold;
    background: linear-gradient(45deg, #ff4b2b, #ff416c);
    color: white;
    border: none;
    padding: 10px 20px;
    border-radius: 10px;
}
textarea, input {
    background-color: #1e1e2f;
    color: #f1f1f1;
}
.output-class {
    background-color: #2e2e3d;
    padding: 10px;
    border-radius: 8px;
    font-size: 16px;
}
"""

# === Launch UI ===
with gr.Blocks(css=custom_css, title="Fake News Generator & Detector") as demo:
    gr.Markdown(
        """
        <div style="text-align: center;">
            <h1 style="color:#FFDD00;">📰 Fake News Generator & Detector</h1>
            <p style="color:#AAAAAA;">Using <b>GPT-2</b> to generate news & <b>BERT</b> to detect fake vs real.</p>
        </div>
        """
    )

    with gr.Tab("🎭 Generate Fake News"):
        gr.Markdown("💬 Write a news topic or headline. Let GPT-2 write fake news for you!")
        with gr.Row():
            input_text = gr.Textbox(label="📝 Enter Headline or Prompt", placeholder="e.g. Aliens land in Delhi...", lines=2)
        with gr.Row():
            generate_btn = gr.Button("🎬 Generate News")
        with gr.Row():
            output_text = gr.Textbox(label="📰 Generated Fake News Article", lines=8)
        generate_btn.click(generate_fake_news, inputs=input_text, outputs=output_text)

    with gr.Tab("🕵️ Detect Fake or Real"):
        gr.Markdown("🔍 Paste a news article or paragraph to check if it's fake or real.")
        with gr.Row():
            detect_input = gr.Textbox(label="🧾 Enter News Article", placeholder="Paste news here...", lines=6)
        with gr.Row():
            detect_btn = gr.Button("🧠 Detect")
        with gr.Row():
            detect_output = gr.Textbox(label="📊 Detection Result", elem_classes="output-class")
        detect_btn.click(detect_news, inputs=detect_input, outputs=detect_output)

demo.launch()
