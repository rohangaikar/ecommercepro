import torch
import torch.nn as nn
import torch.optim as optim
import math
import random
import json
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from collections import Counter


# ==========================================================
# TOKENIZATION + VOCAB
# ==========================================================

def tokenize(text):
    return text.lower().split()

def build_vocab(texts, min_freq=2):
    counter = Counter()

    for text in texts:
        counter.update(tokenize(text))

    vocab = ["<PAD>", "<UNK>", "<EOS>"]
    vocab += [word for word, freq in counter.items() if freq >= min_freq]

    word2idx = {word: idx for idx, word in enumerate(vocab)}
    idx2word = {idx: word for word, idx in word2idx.items()}

    with open("vocab.json", "w") as f:
        json.dump(word2idx, f)

    return word2idx, idx2word


# ==========================================================
# DATASET
# ==========================================================

class RetailDataset(Dataset):

    def __init__(self, texts, word2idx, max_len=256):
        self.texts = texts
        self.word2idx = word2idx
        self.max_len = max_len

    def encode(self, text):
        tokens = tokenize(text) + ["<EOS>"]
        ids = [self.word2idx.get(t, self.word2idx["<UNK>"]) for t in tokens]
        ids = ids[:self.max_len]

        padding = [self.word2idx["<PAD>"]] * (self.max_len - len(ids))
        return ids + padding

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = self.encode(self.texts[idx])
        x = torch.tensor(ids[:-1])
        y = torch.tensor(ids[1:])
        return x, y


# ==========================================================
# TRANSFORMER MODEL
# ==========================================================

class SimpleTransformer(nn.Module):

    def __init__(self, vocab_size, embed_dim=128, num_heads=4, num_layers=2):
        super().__init__()

        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(256, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):

        seq_len = x.size(1)
        positions = torch.arange(0, seq_len).unsqueeze(0).to(x.device)

        x = self.embed(x) + self.pos_embed(positions)

        # Causal mask
        mask = torch.triu(
            torch.ones(seq_len, seq_len) * float('-inf'),
            diagonal=1
        ).to(x.device)

        x = self.transformer(x, mask=mask)

        logits = self.fc(x)
        return logits


# ==========================================================
# DATA PREPARATION
# ==========================================================

def prepare_pretraining_data():

    # Synthetic small dataset for demo
    texts = [
        "customer wants durable jeans for hiking",
        "i need help with return policy",
        "product arrived damaged and i want replacement",
        "recommend laptop for gaming under budget",
        "shipping delay and very disappointed"
    ] * 200  # replicate to increase size

    random.shuffle(texts)

    word2idx, idx2word = build_vocab(texts)

    n = len(texts)
    train = texts[:int(0.8*n)]
    val = texts[int(0.8*n):int(0.9*n)]
    test = texts[int(0.9*n):]

    return train, val, test, word2idx, idx2word


# ==========================================================
# TRAINING LOOP
# ==========================================================

def train_pretrained_model(model, train_loader, val_loader, epochs=5):

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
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

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")

    return train_losses, val_losses

def compute_perplexity(loss):
    return math.exp(loss)


def generate_text(model, prompt, word2idx, idx2word, max_len=20):

    model.eval()
    tokens = tokenize(prompt)
    ids = [word2idx.get(t, word2idx["<UNK>"]) for t in tokens]

    for _ in range(max_len):
        x = torch.tensor(ids).unsqueeze(0)
        logits = model(x)
        next_token = torch.argmax(logits[0, -1]).item()
        ids.append(next_token)

        if idx2word[next_token] == "<EOS>":
            break

    return " ".join([idx2word[i] for i in ids])


def save_model(model, path):
    torch.save(model.state_dict(), path)

def load_model(model, path):
    model.load_state_dict(torch.load(path))


if __name__ == "__main__":

    train_texts, val_texts, test_texts, word2idx, idx2word = prepare_pretraining_data()

    train_dataset = RetailDataset(train_texts, word2idx)
    val_dataset = RetailDataset(val_texts, word2idx)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    model = SimpleTransformer(vocab_size=len(word2idx))

    train_losses, val_losses = train_pretrained_model(
        model, train_loader, val_loader
    )

    perplexity = compute_perplexity(val_losses[-1])
    print("Validation Perplexity:", perplexity)

    save_model(model, "pretrained_model.pt")

    # Plot Loss
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.savefig("loss_curves.png")

    # Generate Sample
    sample = generate_text(
        model,
        "customer wants durable",
        word2idx,
        idx2word
    )

    print("Sample Generation:")
    print(sample)

