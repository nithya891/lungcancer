from flask import Flask, render_template, request
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = Flask(__name__)

# --- Load fine-tuned BioBERT model ---
MODEL_PATH = "biobert_lung_model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

def predict_lung_cancer(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
    label = "🫁 Lung Cancer Detected" if pred == 1 else "✅ Non-Cancer Case"
    confidence = round(probs[0][pred].item() * 100, 2)
    return label, confidence

# --- Routes ---
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        text = request.form["note"]
        label, confidence = predict_lung_cancer(text)
        return render_template("index.html", result=label, confidence=confidence, text=text)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
