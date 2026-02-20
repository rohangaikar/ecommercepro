import torch
import matplotlib.pyplot as plt

def compute_advantages(rewards, values, gamma=0.99):

    advantages = []

    for r, v in zip(rewards, values):
        advantages.append(r - v)

    return torch.tensor(advantages)

def ppo_loss(old_logprobs, new_logprobs, advantages,
             epsilon=0.2, entropy=None, beta=0.01):

    ratio = torch.exp(new_logprobs - old_logprobs)

    clipped = torch.clamp(ratio, 1-epsilon, 1+epsilon)

    loss1 = ratio * advantages
    loss2 = clipped * advantages

    policy_loss = -torch.min(loss1, loss2).mean()

    if entropy is not None:
        policy_loss -= beta * entropy.mean()

    return policy_loss


def compute_kl_divergence(old_logprobs, new_logprobs):

    kl = (old_logprobs - new_logprobs).mean().abs()
    return kl.item()


def train_ppo(policy_model, reward_model,
              data_loader, epochs=10):

    optimizer = torch.optim.Adam(policy_model.parameters(), lr=1e-5)

    policy_losses = []
    rewards_history = []
    kl_history = []

    for epoch in range(epochs):

        for good_x, bad_x in data_loader:

            # Use only good samples for policy improvement
            x = good_x

            # Old policy log probs
            logits_old = policy_model(x)
            probs_old = torch.log_softmax(logits_old, dim=-1)
            old_logprobs = probs_old.mean(dim=(1,2))

            # Reward from reward model
            reward = reward_model(x)
            rewards_history.append(reward.mean().item())

            values = torch.zeros_like(reward)
            advantages = compute_advantages(reward, values)

            # New policy forward pass
            logits_new = policy_model(x)
            probs_new = torch.log_softmax(logits_new, dim=-1)
            new_logprobs = probs_new.mean(dim=(1,2))

            entropy = -(probs_new.exp() * probs_new).sum(dim=-1)

            loss = ppo_loss(
                old_logprobs,
                new_logprobs,
                advantages,
                entropy=entropy
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            kl = compute_kl_divergence(old_logprobs, new_logprobs)

            policy_losses.append(loss.item())
            kl_history.append(kl)


        print(f"PPO Epoch {epoch+1}, Loss={loss.item():.4f}, KL={kl:.4f}")

    return policy_losses, rewards_history, kl_history


def plot_training(policy_losses, rewards, kl):

    plt.figure(figsize=(10,6))

    plt.plot(policy_losses, label="Policy Loss")
    plt.plot(rewards, label="Reward")
    plt.plot(kl, label="KL Divergence")

    plt.legend()
    plt.savefig("/Users/rohangaikar/ecommercepro/part5_rlhf/training_curves.png")


def evaluate_rlhf_policy(policy_model, reward_model, data_loader):

    policy_model.eval()
    reward_model.eval()

    total_reward = 0
    count = 0

    with torch.no_grad():

        for good_x, bad_x in data_loader:

            # Evaluate only preferred samples
            x = good_x

            reward = reward_model(x)

            total_reward += reward.mean().item()
            count += 1

    return total_reward / count

