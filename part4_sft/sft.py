import torch
import torch.nn as nn
import torch.optim as optim
import random
import json
import math
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from nltk.translate.bleu_score import sentence_bleu

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from part3_pretraining.pretraining import SimpleTransformer, generate_text, build_vocab

# ==========================================================
# SFT DATASET CREATION
# ==========================================================

def create_sft_dataset():

    contexts = []
    responses = []
    ratings = []

    templates = [
        ("Customer wants durable jeans for hiking",
         "I recommend our TrekPro Jeans rated 4.8 out of 5 for durability and backed by a 6 month warranty."),

        ("Customer had previous bad experience",
         "I understand your frustration and I want to make this right. Let me suggest better rated options for you."),

        ("Customer asking about return policy",
         "We offer a 30 day return policy for unused items. Your recent purchase is eligible for return."),

        ("Customer wants gaming laptop",
         "Based on your budget I recommend our XGamer Pro with RTX graphics and high performance cooling.")
    ]

    for i in range(5000):

        context, response = random.choice(templates)

        contexts.append(context)
        responses.append(response)

        # First 500 labeled as high-quality
        if i < 500:
            ratings.append(4.5)
        else:
            ratings.append(random.uniform(2.5, 4.5))

    dataset = []

    for c, r, score in zip(contexts, responses, ratings):
        dataset.append({
            "context": c,
            "response": r,
            "rating": score,
            "is_good": score >= 4.0
        })

    with open("sft_data.json", "w") as f:
        json.dump(dataset, f, indent=4)

    return dataset


class SFTDataset(Dataset):

    def __init__(self, data, word2idx, max_len=256):
        self.data = [d for d in data if d["is_good"]]
        self.word2idx = word2idx
        self.max_len = max_len

    def encode(self, text):
        tokens = text.lower().split() + ["<EOS>"]
        ids = [self.word2idx.get(t, self.word2idx["<UNK>"]) for t in tokens]
        ids = ids[:self.max_len]
        padding = [self.word2idx["<PAD>"]] * (self.max_len - len(ids))
        return ids + padding

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        item = self.data[idx]
        combined = item["context"] + " <SEP> " + item["response"]

        ids = self.encode(combined)

        x = torch.tensor(ids[:-1])
        y = torch.tensor(ids[1:])

        return x, y


def train_sft(model, train_loader, val_loader, epochs=3):

    optimizer = optim.Adam(model.parameters(), lr=5e-5)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):

        model.train()
        total_train_loss = 0

        for x, y in train_loader:
            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(
                logits.view(-1, logits.size(-1)),
                y.view(-1)
            )

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0

        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                loss = criterion(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1)
                )
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        print(f"SFT Epoch {epoch+1}: Train={avg_train_loss:.4f}, Val={avg_val_loss:.4f}")

    return train_losses, val_losses

def compute_instruction_following_metrics(model, dataset, word2idx, idx2word):

    bleu_scores = []

    for item in dataset[:50]:

        prompt = item["context"]

        generated = generate_text(model, prompt, word2idx, idx2word)
        reference = item["response"].lower().split()

        score = sentence_bleu([reference], generated.split())
        bleu_scores.append(score)

    avg_bleu = sum(bleu_scores) / len(bleu_scores)

    return avg_bleu


def evaluate_sft_vs_pretrained(pretrained_model, sft_model,
                                dataset, word2idx, idx2word):

    bleu_pre = compute_instruction_following_metrics(
        pretrained_model, dataset, word2idx, idx2word
    )

    bleu_sft = compute_instruction_following_metrics(
        sft_model, dataset, word2idx, idx2word
    )

    return {
        "BLEU_pretrained": float(bleu_pre),
        "BLEU_sft": float(bleu_sft),
        "improvement": float(bleu_sft - bleu_pre)
    }


if __name__ == "__main__":

    # Load pretrained model
    # from pretraining import 

    dataset = create_sft_dataset()

    texts = [d["context"] + " " + d["response"] for d in dataset]
    # word2idx, idx2word = build_vocab(texts)

    with open("/Users/rohangaikar/ecommercepro/part3_pretraining/vocab.json") as f:
        word2idx = json.load(f)

    idx2word = {v: k for k, v in word2idx.items()}

    sft_dataset = SFTDataset(dataset, word2idx)

    train_loader = DataLoader(sft_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(sft_dataset, batch_size=32)

    model = SimpleTransformer(vocab_size=len(word2idx))
    model.load_state_dict(torch.load("/Users/rohangaikar/ecommercepro/part3_pretraining/pretrained_model.pt"))

    train_losses, val_losses = train_sft(
        model, train_loader, val_loader
    )

    torch.save(model.state_dict(), "sft_model.pt")

    metrics = evaluate_sft_vs_pretrained(
        model, model, dataset, word2idx, idx2word
    )

    with open("evaluation.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # Plot
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.savefig("sft_loss_curves.png")

    print("SFT Completed.")
