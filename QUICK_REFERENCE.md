# Quick Reference Guide - RL-Enhanced I-HallA with OpenRouter

## 🚀 Quick Start (2 minutes)

### 1. Get OpenRouter API Key
```bash
# Visit https://openrouter.ai, create account, get key
export OPENROUTER_API_KEY=sk-or-...
```

### 2. Verify Installation
```bash
python verify_framework.py
```

### 3. Run RL-Enhanced Evaluation with OpenRouter
```bash
python run.py --category history --agent_name EvaluationAgent --use_rl
```

### 4. Analyze Results
```bash
python examples.py --mode analyze
```

---

## 📋 File Structure

```
I-HallA/
├── agents/
│   ├── EvaluationAgent.py      ← Main evaluation pipeline (enhanced)
│   ├── RewardManager.py         ← Reward computation engine (NEW)
│   ├── PromptPolicy.py          ← RL agent / prompt selector (NEW)
│   └── ...
├── memory/                      ← Persistent storage (NEW)
│   ├── reward_history.json
│   └── prompt_statistics.json
├── run.py                       ← Entry point (updated)
├── examples.py                  ← Usage examples (NEW)
├── requirements.txt             ← Dependencies (updated)
├── RL_FRAMEWORK_GUIDE.md        ← Full documentation (NEW)
├── IMPLEMENTATION_SUMMARY.md    ← Technical details (NEW)
├── FINAL_REPORT.md             ← Complete report (NEW)
├── .env.example                 ← Config template (NEW)
└── verify_framework.py          ← Verification script (NEW)
```

---

## 🎯 Core Components

### 1. **RewardManager** - Reward Computation
```python
from agents.RewardManager import RewardManager

rm = RewardManager()
reward = rm.calculate_reward(
    is_correct=True,
    grounding_score=0.8,
    consensus_score=0.9
)
# Returns: 1.9 (max 2.0)
```

### 2. **PromptPolicy** - RL Agent
```python
from agents.PromptPolicy import PromptPolicy

policy = PromptPolicy(epsilon=0.1)  # 10% explore, 90% exploit

# Select prompt
prompt = policy.choose_prompt(
    image_category="objects",
    question_category="counting"
)

# Update with reward
policy.update_reward(prompt, reward=1.5)

# Get best prompt
best = policy.get_best_prompt()
```

### 3. **EvaluationAgent** - Full Pipeline
```python
from agents.EvaluationAgent import EvaluationAgent

agent = EvaluationAgent(
    api_key="your-key",
    category="history",
    use_rl=True  # Enable RL
)

agent.run()
```

---

## 🔧 Command Line Examples

```bash
# Basic RL evaluation
python run.py --category history --agent_name EvaluationAgent --use_rl

# Advanced configuration
python run.py \
  --category history \
  --agent_name EvaluationAgent \
  --use_rl \
  --epsilon 0.2 \
  --model_version dalle-3 \
  --image_type normal

# Legacy mode (no RL)
python run.py --category history --agent_name EvaluationAgent
```

---

## 📊 RL Algorithm: ε-Greedy Bandit

```
Actions: 5 Prompt Strategies
├─ prompt_a: "Answer the question."
├─ prompt_b: "Describe then answer."
├─ prompt_c: "Visual evidence only."
├─ prompt_d: "Reason then answer."
└─ prompt_e: "Full analysis."

Algorithm:
├─ 90% Exploit: Use best prompt
├─ 10% Explore: Random prompt
└─ Learn: E[Reward | prompt, context]
```

---

## 💰 Reward Formula

```
reward = accuracy + grounding + consensus - hallucination - uncertainty

Components:
├─ Accuracy:        +1.0 if correct
├─ Grounding:       +0.5 × score (0-1)
├─ Consensus:       +0.5 × score (0-1)
├─ Hallucination:   -1.0 if ungrounded
└─ Uncertainty:     -0.5 for keywords

Range: [-1.0, 2.0]
```

---

## 📁 Output Files

| File | Purpose | Format |
|------|---------|--------|
| `score_*_rl-enhanced.xlsx` | Evaluation results | Excel |
| `memory/reward_history.json` | Reward tracking | JSON |
| `memory/prompt_statistics.json` | Policy learning | JSON |

---

## 🎓 Example Scripts

```bash
# Show pipeline overview
python examples.py --mode pipeline

# Test RL policy
python examples.py --mode policy

# Compute rewards
python examples.py --mode reward

# Analyze results
python examples.py --mode analyze
```

---

## ⚙️ Environment Setup

Create `.env`:
```bash
OPENAI_API_KEY=sk-...
RL_ENABLED=true
RL_EPSILON=0.1
MODEL_VERSION=dalle-3
```

Or use defaults in `run.py`.

---

## 🔍 Key Features

✅ **Multi-VQA Consensus**
- Multiple VLM models evaluate independently
- Majority voting for final answer
- Agreement score tracking

✅ **Grounded Reasoning**
- Structured responses (Description/Reasoning/Answer)
- Hallucination keyword detection
- Visual evidence validation

✅ **RL Optimization**
- Learns best prompts per context
- Persistent learning across sessions
- Context-aware statistics

✅ **Reward Tracking**
- Multi-component scoring
- Historical analysis
- Performance metrics

---

## 📚 Documentation

| Document | Purpose |
|----------|---------|
| `RL_FRAMEWORK_GUIDE.md` | Complete technical guide |
| `IMPLEMENTATION_SUMMARY.md` | Implementation details |
| `FINAL_REPORT.md` | Executive summary |
| `README.md` | Updated with RL section |
| This file | Quick reference |

---

## 🐛 Troubleshooting

### Missing Packages
```bash
pip install -r requirements.txt
```

### API Key Issues
```bash
# Set in .env or environment
export OPENAI_API_KEY=sk-...
```

### Verify Installation
```bash
python verify_framework.py
```

### Check Results
```python
import json
with open("memory/reward_history.json") as f:
    history = json.load(f)
    print(f"Samples: {len(history)}")
```

---

## 💡 Tips

1. **Start Simple**: Run with default epsilon (0.1)
2. **Monitor Learning**: Check `memory/prompt_statistics.json`
3. **Analyze Rewards**: Use `examples.py --mode analyze`
4. **Adjust Epsilon**: Increase for more exploration
5. **Save Checkpoints**: Results auto-save to Excel

---

## 🔄 Next Steps

1. ✅ Run verification: `python verify_framework.py`
2. ✅ Try basic example: `python examples.py --mode pipeline`
3. ✅ Run evaluation: `python run.py --category history --agent_name EvaluationAgent --use_rl`
4. ✅ Analyze: `python examples.py --mode analyze`
5. ✅ Read docs: `RL_FRAMEWORK_GUIDE.md`

---

## 📞 Support

- **Technical Guide**: See `RL_FRAMEWORK_GUIDE.md`
- **Examples**: See `examples.py`
- **Implementation**: See `IMPLEMENTATION_SUMMARY.md`
- **Full Report**: See `FINAL_REPORT.md`

---

**Framework Version**: 1.0  
**Status**: ✅ Production Ready  
**Last Updated**: 2025-06-16
