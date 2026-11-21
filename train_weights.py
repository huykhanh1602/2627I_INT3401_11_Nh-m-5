"""
Train all models and save weights to ui_weights/ for demo.
Run: python train_weights.py
"""
import os
import sys
import torch
import backend

# Redirect stdout to see progress
import models
import train
import losses

WEIGHT_DIR = "ui_weights"
os.makedirs(WEIGHT_DIR, exist_ok=True)

def save_weights(model, name):
    torch.save(model.state_dict(), os.path.join(WEIGHT_DIR, name + ".pt"))
    print(f"  -> Saved {name}.pt")

# ============================================================
# Q1: Perceptron
# ============================================================
print("=" * 50)
print("Q1: Training Perceptron...")
model_q1 = models.PerceptronModel(3)
dataset_q1 = backend.PerceptronDataset(model_q1)
train.train_perceptron(model_q1, dataset_q1)
save_weights(model_q1, "q1")
print("  Q1 done.\n")

# ============================================================
# Q2: Regression (sin(x))
# ============================================================
print("=" * 50)
print("Q2: Training Regression (sin(x))...")
model_q2 = models.RegressionModel()
dataset_q2 = backend.RegressionDataset(model_q2)
train.train_regression(model_q2, dataset_q2)
save_weights(model_q2, "q2")
print("  Q2 done.\n")

# ============================================================
# Q3: Digit Classification (MLP)
# ============================================================
print("=" * 50)
print("Q3: Training Digit Classifier (MLP)...")
model_q3 = models.DigitClassificationModel()
dataset_q3 = backend.DigitClassificationDataset(model_q3)
train.train_digitclassifier(model_q3, dataset_q3)
save_weights(model_q3, "q3")
print("  Q3 done.\n")

# ============================================================
# Q4: Language ID (RNN)
# ============================================================
print("=" * 50)
print("Q4: Training Language ID (RNN)...")
model_q4 = models.LanguageIDModel()
dataset_q4 = backend.LanguageIDDataset(model_q4)
train.train_languageid(model_q4, dataset_q4)
save_weights(model_q4, "q4")
print("  Q4 done.\n")

# ============================================================
# Q5: CNN MNIST
# ============================================================
print("=" * 50)
print("Q5: Training CNN MNIST...")
model_q5 = models.DigitConvolutionalModel()
dataset_q5 = backend.DigitClassificationDataset(model_q5)
train.Train_DigitConvolution(model_q5, dataset_q5)
save_weights(model_q5, "q5_full")
print("  Q5 done.\n")

# ============================================================
# Q7: char-GPT (optional, needs input.txt)
# ============================================================
if os.path.exists("input.txt"):
    print("=" * 50)
    print("Q7: Training char-GPT (3000 iterations)...")
    import chargpt
    from gpt_model import Character_GPT

    with open("input.txt", "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    ds = chargpt.CharDataset(text)
    model_q7 = Character_GPT(10, n_embd=100, n_layer=6, vocab_size=ds.vocab_size)
    opt = torch.optim.Adam(model_q7.parameters(), lr=0.0004)
    data = torch.tensor([ds.char2index[c] for c in text], dtype=torch.long)
    n = len(data) - 10 - 1
    ar = torch.arange(10)
    model_q7.train()
    for it in range(3000):
        idx = torch.randint(0, n, (500,))
        x = data[idx[:, None] + ar]
        y = data[idx[:, None] + ar + 1]
        loss = model_q7.get_loss(x, y)
        model_q7.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 500 == 0:
            print(f"  Iter {it}: loss = {loss.item():.4f}")
    model_q7.eval()
    save_weights(model_q7, "q7")
    print("  Q7 done.\n")
else:
    print("Skipping Q7: input.txt not found.")

print("=" * 50)
print("All done! Weights saved in ui_weights/")
print("Files:", os.listdir(WEIGHT_DIR))