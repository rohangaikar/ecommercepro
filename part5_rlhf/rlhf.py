import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import json
import os
from torch.utils.data import DataLoader, Dataset

from reward_model import (
    RewardModel,
    create_preference_pairs,
    train_reward_model
)

from ppo import (
    train_ppo,
    evaluate_rlhf_policy,
    plot_training
)

from part3_pretraining.pretraining import SimpleTransformer


# ======================================================
# 1️⃣ Load Vocabulary (MUST match pretrained model)
# ======================================================

with open("/Users/rohangaikar/ecommercepro/part3_pretraining/vocab.json") as f:
    word2idx = json.load(f)

vocab_size = len(word2idx)


# ======================================================
# 2️⃣ Load SFT Dataset
# ======================================================

with open("/Users/rohangaikar/ecommercepro/part4_sft/sft_data.json") as f:
    sft_data = json.load(f)


# ======================================================
# 3️⃣ Create Preference Pairs
# ======================================================

preference_pairs = create_preference_pairs(sft_data)


# ======================================================
# 4️⃣ Simple Dataset Wrapper
# ======================================================

class PreferenceDataset(Dataset):

    def __init__(self, pairs, word2idx, max_len=50):
        self.pairs = pairs
        self.word2idx = word2idx
        self.max_len = max_len

    def encode(self, text):
        tokens = text.lower().split()[:self.max_len]
        ids = [self.word2idx.get(t, self.word2idx["<UNK>"]) for t in tokens]
        padding = [self.word2idx["<PAD>"]] * (self.max_len - len(ids))
        return torch.tensor(ids + padding)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]

        good = pair["context"] + " " + pair["good_response"]
        bad = pair["context"] + " " + pair["bad_response"]

        return self.encode(good), self.encode(bad)


dataset = PreferenceDataset(preference_pairs, word2idx)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)


# ======================================================
# 5️⃣ Train Reward Model
# ======================================================

reward_model = RewardModel(vocab_size=vocab_size)

reward_model = train_reward_model(
    reward_model,
    dataloader,
    epochs=10
)

torch.save(reward_model.state_dict(), "/Users/rohangaikar/ecommercepro/part5_rlhf/reward_model.pt")

print("Reward model training complete.")


# ======================================================
# 6️⃣ Load SFT Model (π_old)
# ======================================================

policy_model = SimpleTransformer(vocab_size=vocab_size)

policy_model.load_state_dict(
    torch.load("/Users/rohangaikar/ecommercepro/part4_sft/sft_model.pt")
)

print("Loaded SFT policy model.")


# ======================================================
# 7️⃣ PPO Training
# ======================================================

policy_losses, rewards, kl = train_ppo(
    policy_model,
    reward_model,
    dataloader,
    epochs=10
)

torch.save(policy_model.state_dict(), "/Users/rohangaikar/ecommercepro/part5_rlhf/rlhf_model.pt")

print("RLHF PPO training complete.")


# ======================================================
# 8️⃣ Plot Curves
# ======================================================

plot_training(policy_losses, rewards, kl)

print("Training curves saved.")


# ======================================================
# 9️⃣ Evaluate Final Policy
# ======================================================

avg_reward = evaluate_rlhf_policy(
    policy_model,
    reward_model,
    dataloader
)

print(f"Final Average Reward: {avg_reward:.4f}")
