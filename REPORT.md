# End-to-End Retail Conversational AI Pipeline  
## Data Quality → MDP → Pretraining → SFT → RLHF (PPO)

---

# 1️⃣ PART 1 — DATA QUALITY (DQ) & DATA DISTRIBUTION QUALITY (DDQ)

## 1.1 Objective

Before training any AI system, ensuring **data integrity and distribution stability** is critical. Poor data quality propagates errors into:

- Language models  
- Reward models  
- RL policies  
- Business decisions  

We evaluated:

- **DQ (Data Quality)** — structural correctness  
- **DDQ (Distribution Drift Quality)** — statistical stability  

---

## 1.2 DQ Metrics (Mathematical Definitions)

### 1️⃣ Completeness

\[
Completeness = \frac{\text{Non-null entries}}{\text{Total entries}}
\]

Threshold = 0.95  

- **Before Cleaning:** 0.801 ❌  
- **After Cleaning:** 1.0 ✅  

✔ Missing values fully removed.

---

### 2️⃣ Duplicate Rate

\[
Duplicate\ Rate = 1 - \frac{\text{Duplicate rows}}{\text{Total rows}}
\]

Threshold = 0.98  

- **Before Cleaning:** 0.9545 ❌  
- **After Cleaning:** 1.0 ✅  

✔ Duplicates eliminated.

---

### 3️⃣ Timestamp Format Validity

\[
Validity = \frac{\text{Valid timestamps}}{\text{Total timestamps}}
\]

Threshold = 0.99  

- **Before Cleaning:** 0.7752 ❌  
- **After Cleaning:** 1.0 ✅  

✔ All invalid timestamps corrected.

---

## 1.3 DDQ — KL Divergence

\[
D_{KL}(P || Q) = \sum_i P(i)\log\frac{P(i)}{Q(i)}
\]

Threshold = 0.1  

| Metric | Before | After | Status |
|--------|--------|--------|--------|
| Category | 0.0548 | 0.0575 | ✅ |
| Sentiment | 0.0224 | 0.0197 | ✅ |
| Temporal | 0.1753 | 0.1877 | ❌ |

### Insight:
Temporal distribution still shows drift (> 0.1).  
Likely due to seasonal variation or event spikes.

### Retail Implication:
Uncontrolled temporal drift can bias forecasting and personalization models.

---

## 1.4 Overall DQ/DDQ Status

- Before Cleaning: **FAIL**
- After Cleaning: **FAIL (due to temporal drift)**

✔ Structurally clean  
⚠ Distribution monitoring required

---

# 2️⃣ PART 2 — MARKOV DECISION PROCESS (MDP)

## 2.1 MDP Formulation

We model chatbot interaction as:

\[
(S, A, P, R, \gamma)
\]

### State Space (S)
- customer_segment ∈ {new, regular, vip}
- product_category ∈ {Electronics, Clothing, Home, Sports}
- satisfaction ∈ [0,1]

### Action Space (A)
- Recommend product  
- Answer FAQ  
- Offer discount  
- Escalate  

---

## 2.2 Reward Function

\[
R(s,a) = 0.5 \cdot satisfaction + 0.35 \cdot purchase - 0.15 \cdot escalation
\]

Encourages:
- High satisfaction
- Conversions
- Minimal escalation

---

## 2.3 MDP Results

Average Reward: 0.471
Purchase Rate: 0.966
Escalation Rate: 0.034
Value Function MSE: 0.0137


### Interpretation:

✔ High simulated purchase rate  
✔ Low escalation  
✔ Accurate value function approximation  

Retail Insight:  
The reward formulation successfully balances customer satisfaction and operational efficiency.

---

# 3️⃣ PART 3 — PRETRAINING (Next Token Prediction)

## 3.1 Objective

\[
L = -\sum_i \log P(t_i | t_1,...,t_{i-1})
\]

---

## 3.2 Training Results

| Epoch | Train Loss | Val Loss |
|--------|------------|----------|
| 1 | 2.0006 | 0.7880 |
| 2 | 0.4748 | 0.1990 |
| 3 | 0.1787 | 0.1011 |
| 4 | 0.1099 | 0.0681 |
| 5 | 0.0821 | 0.0524 |

### Validation Perplexity

\[
Perplexity = e^{Loss}
\]

Result:
1.0538


Extremely low → Model captures synthetic retail distribution well.

### Sample Generation

customer wants durable jeans for hiking <EOS>

Retail Understanding:  
The model learns retail phrasing, intent structure, and product context.

---

# 4️⃣ PART 4 — SUPERVISED FINE-TUNING (SFT)

## 4.1 Objective

\[
L_{SFT} = -\sum \log P(response | context)
\]

---

## 4.2 Results

| Epoch | Train | Val |
|--------|-------|------|
| 1 | 1.6876 | 1.0345 |
| 2 | 0.8514 | 0.6181 |
| 3 | 0.5377 | 0.3936 |

✔ Stable convergence  
✔ Validation improving  

BLEU warnings indicate limited dataset diversity.

---

## Retail Impact

SFT ensures:
- Polite tone  
- Context awareness  
- Structured product recommendations  
- Instruction-following improvements  

---

# 5️⃣ PART 5 — RLHF WITH PPO

---

## 5.1 Reward Model

Bradley-Terry Loss:

\[
L = -\log \sigma(r_{good} - r_{bad})
\]

Final Accuracy ≈ 47%

⚠ Did not reach ≥85% target due to limited preference signal.

---

## 5.2 PPO Objective

\[
L_{PPO} = \min(r_t A, clip(r_t,1-\epsilon,1+\epsilon)A) - \beta H
\]

Where:
- ε = 0.2
- β = 0.01

---

## PPO Results

| Epoch | Loss | KL |
|--------|--------|--------|
| 1 | -0.1823 | 0.0015 |
| 5 | -0.1786 | 0.0003 |
| 10 | -0.1716 | 0.0005 |

✔ KL < 0.1 constraint satisfied  
✔ Stable policy updates  

Final Average Reward:

0.1379


Lower reward due to weak reward model learning signal.

---

# 🔎 System-Wide Insights

## 1️⃣ Data Quality Is Foundational
Temporal drift still present → production monitoring needed.

## 2️⃣ Pretraining Dominates Language Learning
Very low perplexity shows strong base model fit.

## 3️⃣ Reward Model Is Bottleneck
Accuracy 47% → insufficient preference separation.

Improvement requires:
- Better labeling
- Hard negatives
- Larger dataset

## 4️⃣ PPO Stability Achieved
KL divergence controlled → no policy collapse.

---

# 🛍 Retail Applications

This pipeline enables:

- Intelligent product recommendation
- Personalized discount strategies
- Escalation minimization
- Conversion optimization
- Seasonal drift detection
- Customer satisfaction maximization

---

# 📊 End-to-End Architecture

Raw Data
↓
DQ / DDQ Validation
↓
MDP Simulation
↓
Pretraining
↓
SFT
↓
Reward Model
↓
PPO RLHF
↓
Aligned Retail Chatbot


---

# 📌 Final Conclusion

This project demonstrates:

✔ Mathematical rigor in DQ, KL Divergence, MDP, PPO  
✔ Full LLM alignment pipeline  
✔ Retail-aware reward engineering  
✔ Stable RL optimization  
✔ Production-relevant monitoring  

While reward model accuracy requires improvement, the architecture mirrors modern large-scale LLM alignment systems used in industry.

