#!/usr/bin/env python3
#############################################################
# Example Script: Using the RL-Enhanced I-HallA Framework  #
#############################################################

"""
This script demonstrates how to use the enhanced evaluation agent
with RL-based prompt optimization and multi-VQA consensus.

Usage:
    python examples.py --mode basic
    python examples.py --mode advanced
    python examples.py --mode analyze
"""

import argparse
import json
from agents.EvaluationAgent import EvaluationAgent
from agents.PromptPolicy import PromptPolicy
from agents.RewardManager import RewardManager


def example_basic():
    """Basic usage: Run evaluation with RL enabled."""
    print("=" * 60)
    print("Example 1: Basic RL-Enhanced Evaluation")
    print("=" * 60)
    
    # Initialize agent with RL enabled
    agent = EvaluationAgent(
        api_key="your-openai-api-key",
        category="example_category",
        use_rl=True  # Enable RL
    )
    
    # Run evaluation pipeline
    agent.run()
    
    print("\nResults saved to:")
    print("- Excel: score_example_category_dalle-3_normal-rl-enhanced.xlsx")
    print("- Reward history: memory/reward_history.json")
    print("- Policy stats: memory/prompt_statistics.json")


def example_prompt_policy():
    """Example: Interact with PromptPolicy directly."""
    print("=" * 60)
    print("Example 2: Direct PromptPolicy Usage")
    print("=" * 60)
    
    # Create policy
    policy = PromptPolicy(epsilon=0.1)
    
    # Example 1: Choose a prompt (explore/exploit)
    print("\n[Selecting prompts with ε-Greedy]")
    for i in range(10):
        prompt = policy.choose_prompt(
            image_category="objects",
            question_category="counting"
        )
        print(f"  Step {i+1}: Selected {prompt}")
    
    # Example 2: Update rewards
    print("\n[Updating policy with rewards]")
    policy.update_reward("prompt_a", 1.5, "objects", "counting")
    policy.update_reward("prompt_b", 0.8, "objects", "counting")
    policy.update_reward("prompt_a", 1.3, "objects", "counting")
    policy.update_reward("prompt_c", 2.0, "objects", "counting")
    
    # Example 3: Get best prompt
    print("\n[Getting best prompt]")
    best = policy.get_best_prompt()
    print(f"  Best prompt overall: {best}")
    
    # Example 4: View statistics
    print("\n[Prompt Performance Statistics]")
    stats = policy.get_prompt_stats()
    for prompt, metrics in stats.items():
        print(f"  {prompt}:")
        print(f"    - Avg Reward: {metrics['avg_reward']}")
        print(f"    - Count: {metrics['count']}")
        print(f"    - Min: {metrics['min_reward']}, Max: {metrics['max_reward']}")
    
    # Save statistics
    policy.save_statistics()
    print("\n  Statistics saved to memory/prompt_statistics.json")


def example_reward_manager():
    """Example: Calculate rewards using RewardManager."""
    print("=" * 60)
    print("Example 3: Reward Computation")
    print("=" * 60)
    
    manager = RewardManager()
    
    # Example 1: Compute single reward
    print("\n[Computing rewards for different scenarios]")
    
    # Scenario 1: Correct with good grounding and consensus
    reward1 = manager.calculate_reward(
        is_correct=True,
        grounding_score=0.8,
        consensus_score=0.9,
        description="The image shows a red car with black wheels.",
        reasoning="Based on the visual evidence, this is clearly a vehicle."
    )
    print(f"  Scenario 1 (correct, high quality): {reward1}")
    
    # Scenario 2: Correct but uncertain
    reward2 = manager.calculate_reward(
        is_correct=True,
        grounding_score=0.3,
        consensus_score=0.5,
        description="The image is unclear, hard to see details.",
        reasoning="This might be a car, but I'm uncertain."
    )
    print(f"  Scenario 2 (correct, uncertain): {reward2}")
    
    # Scenario 3: Incorrect prediction
    reward3 = manager.calculate_reward(
        is_correct=False,
        grounding_score=0.5,
        consensus_score=0.6,
        description="I cannot see the object clearly.",
        reasoning="Based on what I can see, this is answer C."
    )
    print(f"  Scenario 3 (incorrect): {reward3}")
    
    # Example 2: Consensus scores
    print("\n[Computing consensus scores]")
    answers = ["B", "B", "C"]  # 2/3 agree on B
    consensus, majority = manager.consensus_score(answers)
    print(f"  Answers: {answers}")
    print(f"  Consensus score: {consensus}")
    print(f"  Majority answer: {majority}")
    
    # Example 3: Grounding scores
    print("\n[Computing grounding scores]")
    grounding = manager.grounding_score(
        description="The image clearly shows a blue bicycle with two wheels.",
        reasoning="The bicycle is visible, so the answer is A.",
        answer="A"
    )
    print(f"  Grounding score: {grounding}")


def example_full_pipeline():
    """Example: Full evaluation pipeline breakdown."""
    print("=" * 60)
    print("Example 4: Full Pipeline Breakdown")
    print("=" * 60)
    
    print("""
    The complete RL-enhanced evaluation pipeline:
    
    1. PROMPT SELECTION (RL Agent)
       - ε-Greedy action selection
       - Context: (image_category, question_category)
       - Actions: 5 prompt strategies
    
    2. MULTI-VQA EVALUATION
       - Query multiple VLM models
       - Each model receives: image, question, prompt
       - Parse: Description/Reasoning/Answer
    
    3. GROUNDING VERIFICATION
       - Check visual evidence quality
       - Detect hallucination keywords
       - Compute grounding_score (0-1)
    
    4. CONSENSUS VERIFICATION
       - Compute majority vote
       - Calculate agreement ratio
       - Compute consensus_score (0-1)
    
    5. REWARD CALCULATION
       reward = accuracy + 0.5*grounding + 0.5*consensus
                - hallucination_penalty - uncertainty_penalty
       Range: [-1.0, 2.0]
    
    6. POLICY UPDATE
       - Store reward for selected prompt
       - Update context-specific statistics
       - Compute moving averages
    
    7. HISTORY LOGGING
       - Log to memory/reward_history.json
       - Log to memory/prompt_statistics.json
    
    8. NEXT SAMPLE
       - Repeat for all images/questions
    """)


def example_openrouter():
    """Example: Using different OpenRouter models."""
    print("=" * 60)
    print("Example 6: Using OpenRouter Models")
    print("=" * 60)
    
    print("""
    OpenRouter provides access to multiple VLM models:
    
    Recommended for I-HallA:
    ├─ openai/gpt-4o-mini          Fast, accurate
    ├─ qwen/qwen-2.5-vl            Strong vision
    ├─ meta-llama/llama-2-7b-chat  Fast, open-source
    ├─ anthropic/claude-3-5-sonnet Reasoning-focused
    └─ openai/gpt-4-turbo          High accuracy
    
    Cost Comparison (per 1M tokens):
    ├─ LLaMA-2 7B:         ~$0.07  (Cheapest)
    ├─ GPT-4o Mini:        ~$0.15
    ├─ Qwen-2.5 VL:        ~$0.20
    ├─ GPT-4o:             ~$2.50
    └─ Claude 3.5 Sonnet:  ~$3.00
    
    Example: Using custom models
    """)
    
    print("\n[Using OpenRouter Models]")
    from agents.EvaluationAgent import EvaluationAgent
    
    # Create agent with OpenRouter
    agent = EvaluationAgent(
        api_key="your-openrouter-key",
        category="example_category",
        use_rl=True,
        use_openrouter=True
    )
    
    # Set custom models
    print("\n  Fast models (budget-friendly):")
    print("    agent.vlm_models = ['meta-llama/llama-2-7b-chat', 'openai/gpt-4o-mini']")
    
    print("\n  Balanced models (recommended):")
    print("    agent.vlm_models = ['openai/gpt-4o-mini', 'qwen/qwen-2.5-vl']")
    
    print("\n  High accuracy models:")
    print("    agent.vlm_models = ['openai/gpt-4-turbo', 'anthropic/claude-3-5-sonnet']")
    
    print("""
    Command line usage:
    
    # Default models
    python run.py --category history --agent_name EvaluationAgent --use_rl
    
    # Custom models
    python run.py \\
      --category history \\
      --agent_name EvaluationAgent \\
      --use_rl \\
      --models "openai/gpt-4o-mini,qwen/qwen-2.5-vl"
    
    # Budget mode
    python run.py \\
      --category history \\
      --agent_name EvaluationAgent \\
      --use_rl \\
      --models "meta-llama/llama-2-7b-chat,openai/gpt-4o-mini"
    
    For more details: See OPENROUTER_GUIDE.md
    """)


def example_model_selection():
    """Example: Selecting optimal models for your use case."""
    print("=" * 60)
    print("Example 7: Model Selection Guide")
    print("=" * 60)
    
    print("""
    Choosing the right models depends on your priorities:
    
    FOR MAXIMUM ACCURACY:
    ├─ Models: GPT-4o, Claude 3.5 Sonnet
    ├─ Cost: Higher ($2-3 per 1M tokens)
    ├─ Speed: Medium (slower)
    ├─ Use case: Critical evaluations
    └─ Config: --models "openai/gpt-4-turbo,anthropic/claude-3-5-sonnet"
    
    FOR SPEED (Budget-Friendly):
    ├─ Models: LLaMA-2 7B, GPT-4o Mini
    ├─ Cost: Lower ($0.07-0.15 per 1M tokens)
    ├─ Speed: Very fast
    ├─ Use case: High-volume evaluation
    └─ Config: --models "meta-llama/llama-2-7b-chat,openai/gpt-4o-mini"
    
    FOR BALANCED PERFORMANCE (Recommended):
    ├─ Models: GPT-4o Mini, Qwen-2.5 VL
    ├─ Cost: Medium ($0.15-0.20 per 1M tokens)
    ├─ Speed: Fast
    ├─ Use case: Most applications
    └─ Config: --models "openai/gpt-4o-mini,qwen/qwen-2.5-vl"
    
    FOR OPEN-SOURCE ONLY:
    ├─ Models: LLaMA-2 7B, Qwen-2.5 VL
    ├─ Cost: Low ($0.07-0.20 per 1M tokens)
    ├─ Speed: Fast
    ├─ Use case: Privacy-conscious, offline-capable
    └─ Config: --models "meta-llama/llama-2-7b-chat,qwen/qwen-2.5-vl"
    
    RL-Based Model Selection:
    The RL agent learns which models work best for each context:
    
    Context: history + counting
    ├─ LLaMA-2:    0.71 avg reward
    ├─ GPT-4o Mini: 0.85 avg reward
    └─ Qwen VL:    0.92 avg reward ✓ Best for this context
    
    Context: science + reasoning
    ├─ LLaMA-2:    0.88 avg reward
    ├─ GPT-4o Mini: 0.81 avg reward
    └─ GPT-4o:     0.94 avg reward ✓ Best for this context
    
    The RL agent will automatically learn these patterns!
    """)



    """Example: Analyze previous results."""
    print("=" * 60)
    print("Example 5: Analyzing Results")
    print("=" * 60)
    
    try:
        # Load reward history
        with open("memory/reward_history.json", 'r') as f:
            history = json.load(f)
        
        print(f"\nLoaded {len(history)} reward entries")
        
        if history:
            # Compute statistics
            rewards = [h["reward"] for h in history]
            grounding_scores = [h["grounding_score"] for h in history]
            consensus_scores = [h["consensus_score"] for h in history]
            
            print(f"\nReward Statistics:")
            print(f"  Mean: {sum(rewards)/len(rewards):.4f}")
            print(f"  Min: {min(rewards):.4f}")
            print(f"  Max: {max(rewards):.4f}")
            
            print(f"\nGrounding Score Statistics:")
            print(f"  Mean: {sum(grounding_scores)/len(grounding_scores):.4f}")
            
            print(f"\nConsensus Score Statistics:")
            print(f"  Mean: {sum(consensus_scores)/len(consensus_scores):.4f}")
            
            # Prompt performance
            prompt_rewards = {}
            for entry in history:
                prompt = entry["prompt"]
                if prompt not in prompt_rewards:
                    prompt_rewards[prompt] = []
                prompt_rewards[prompt].append(entry["reward"])
            
            print(f"\nPrompt Performance:")
            for prompt, rewards in prompt_rewards.items():
                avg = sum(rewards) / len(rewards)
                print(f"  {prompt}: avg={avg:.4f}, count={len(rewards)}")
    
    except FileNotFoundError:
        print("\nNo reward history found. Run evaluation first.")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Examples of using the RL-Enhanced I-HallA Framework with OpenRouter"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["basic", "policy", "reward", "pipeline", "analyze", "openrouter", "models"],
        default="pipeline",
        help="Example mode to run"
    )
    
    args = parser.parse_args()
    
    if args.mode == "basic":
        example_basic()
    elif args.mode == "policy":
        example_prompt_policy()
    elif args.mode == "reward":
        example_reward_manager()
    elif args.mode == "pipeline":
        example_full_pipeline()
    elif args.mode == "analyze":
        example_analyze_results()
    elif args.mode == "openrouter":
        example_openrouter()
    elif args.mode == "models":
        example_model_selection()


if __name__ == "__main__":
    main()
