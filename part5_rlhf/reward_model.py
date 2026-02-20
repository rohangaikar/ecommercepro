
import torch
import torch.nn as nn
import torch.optim as optim
import random
import json
from torch.utils.data import Dataset, DataLoader

# --------------------------------------------------------
# 1️⃣ Create preference pairs
# --------------------------------------------------------

def create_preference_pairs(sft_data):

    preference_pairs = []

    good_responses = [d for d in sft_data if d["is_good"]]
    bad_responses = [d for d in sft_data if not d["is_good"]]

    for _ in range(1000):

        good = random.choice(good_responses)
        bad = random.choice(bad_responses)

        preference_pairs.append({
            "context": good["context"],
            "good_response": good["response"],
            "bad_response": bad["response"]
        })

    return preference_pairs


# --------------------------------------------------------
# 2️⃣ Reward Model
# --------------------------------------------------------

class RewardModel(nn.Module):

    def __init__(self, vocab_size, embed_dim=128):
        super().__init__()

        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        emb = self.embed(x)
        pooled = emb.mean(dim=1)
        reward = self.fc(pooled)
        return reward.squeeze()


# --------------------------------------------------------
# 3️⃣ Bradley-Terry Training
# --------------------------------------------------------

def train_reward_model(model, dataloader, epochs=10):

    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):

        total_loss = 0
        correct = 0
        total = 0

        for good_x, bad_x in dataloader:

            r_good = model(good_x)
            r_bad = model(bad_x)

            loss = -torch.log(torch.sigmoid(r_good - r_bad)).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            correct += (r_good > r_bad).sum().item()
            total += len(r_good)

        accuracy = correct / total

        print(f"Epoch {epoch+1}, Loss={total_loss:.4f}, Acc={accuracy:.4f}")

    return model
