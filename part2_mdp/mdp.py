import numpy as np
import random
import json
from sklearn.linear_model import LinearRegression

# ==========================================================
# RETAIL MDP ENVIRONMENT
# ==========================================================

class RetailMDP:

    def __init__(self):

        # ---- State Components ----
        self.customer_segments = ["new", "regular", "vip"]
        self.product_categories = ["Electronics", "Clothing", "Home", "Sports"]

        # Action space size
        self.n_recommend = 50
        self.n_faq = 20
        self.n_discount = 4
        self.n_escalate = 1

        self.total_actions = (
            self.n_recommend +
            self.n_faq +
            self.n_discount +
            self.n_escalate
        )

        # Discount values
        self.discount_values = [0.05, 0.10, 0.15, 0.20]

        # Discount factor
        self.gamma = 0.99

        self.reset()

    # ======================================================
    # RESET FUNCTION
    # ======================================================

    def reset(self):

        self.state = {
            "segment": random.choice(self.customer_segments),
            "category": random.choice(self.product_categories),
            "conversation_embedding": np.random.normal(0, 1, 16),
            "satisfaction": np.random.uniform(0.3, 0.7)
        }

        self.done = False
        return self.state

    # ======================================================
    # TRANSITION DYNAMICS + REWARD
    # ======================================================

    def step(self, action):

        if self.done:
            raise Exception("Episode finished. Call reset().")

        satisfaction_gain = 0
        purchase = 0
        escalation = 0

        # -----------------------------
        # Action Logic
        # -----------------------------

        # Recommend product
        if action < 50:
            satisfaction_gain = np.random.uniform(0, 0.2)
            purchase = np.random.choice([0,1], p=[0.6, 0.4])

        # FAQ
        elif action < 70:
            satisfaction_gain = np.random.uniform(-0.05, 0.1)

        # Discount
        elif action < 74:
            discount = self.discount_values[action - 70]
            satisfaction_gain = discount
            purchase = np.random.choice([0,1], p=[0.5, 0.5])

        # Escalate
        else:
            escalation = 1
            satisfaction_gain = 0.1

        # -----------------------------
        # Update satisfaction
        # -----------------------------

        new_satisfaction = np.clip(
            self.state["satisfaction"] + satisfaction_gain,
            0, 1
        )

        # If purchase → high satisfaction
        if purchase == 1:
            new_satisfaction = 0.95
            self.done = True

        # If escalation → moderate satisfaction
        if escalation == 1:
            new_satisfaction = 0.8
            self.done = True

        # -----------------------------
        # Reward function
        # -----------------------------

        reward = (
            0.5 * satisfaction_gain +
            0.35 * purchase -
            0.15 * escalation
        )

        # Update state
        self.state["satisfaction"] = new_satisfaction
        self.state["conversation_embedding"] = np.random.normal(0,1,16)

        info = {
            "purchase": purchase,
            "escalation": escalation
        }

        return self.state, reward, self.done, info

    # ======================================================
    # FEATURE REPRESENTATION φ(s)
    # ======================================================

    def compute_state_features(self, state):

        segment_encoding = [
            1 if state["segment"] == s else 0
            for s in self.customer_segments
        ]

        category_encoding = [
            1 if state["category"] == c else 0
            for c in self.product_categories
        ]

        features = np.concatenate([
            segment_encoding,
            category_encoding,
            state["conversation_embedding"],
            [state["satisfaction"]]
        ])

        return features

# ==========================================================
# RANDOM POLICY EVALUATION
# ==========================================================

def evaluate_random_policy(env, episodes=1000):

    total_reward = 0
    total_purchases = 0
    total_escalations = 0

    all_states = []
    all_returns = []

    for _ in range(episodes):

        state = env.reset()
        episode_reward = 0
        done = False

        while not done:

            action = random.randint(0, env.total_actions - 1)

            next_state, reward, done, info = env.step(action)

            episode_reward += reward
            total_purchases += info["purchase"]
            total_escalations += info["escalation"]

        total_reward += episode_reward

        features = env.compute_state_features(state)
        all_states.append(features)
        all_returns.append(episode_reward)

    avg_reward = total_reward / episodes
    purchase_rate = total_purchases / episodes
    escalation_rate = total_escalations / episodes

    return (
        avg_reward,
        purchase_rate,
        escalation_rate,
        np.array(all_states),
        np.array(all_returns)
    )


# ==========================================================
# VALUE FUNCTION APPROXIMATION
# ==========================================================

def approximate_value_function(states, returns):

    model = LinearRegression()
    model.fit(states, returns)

    predictions = model.predict(states)

    mse = np.mean((predictions - returns)**2)

    return model, mse

# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":

    env = RetailMDP()

    avg_reward, purchase_rate, escalation_rate, states, returns = \
        evaluate_random_policy(env, episodes=1000)

    value_model, mse = approximate_value_function(states, returns)

    report = {
        "average_reward": float(avg_reward),
        "purchase_rate": float(purchase_rate),
        "escalation_rate": float(escalation_rate),
        "value_function_mse": float(mse)
    }

    with open("mdp_report.json", "w") as f:
        json.dump(report, f, indent=4)

    print("MDP report saved as mdp_report.json")

