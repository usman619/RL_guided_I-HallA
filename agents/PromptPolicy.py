#############################################################
# Prompt Policy for RL-based Evaluation                    #
# Implements ε-Greedy Contextual Bandit for prompt         #
# selection based on historical rewards                    #
#############################################################

import json
import os
import random
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

class PromptPolicy:
    """
    RL Agent: Prompt Policy Selector
    
    Uses ε-Greedy Contextual Bandit to select optimal prompt strategies.
    
    State:
        - image_category
        - question_category
        - previous_reward
        - previous_grounding_score
        - previous_consensus_score
    
    Actions: Prompt strategies
        - Prompt A: "Answer the question."
        - Prompt B: "Describe the image before answering."
        - Prompt C: "Use only visual evidence."
        - Prompt D: "Provide reasoning before answering."
    
    Algorithm: ε-Greedy Exploration/Exploitation
    """
    
    PROMPTS = {
        "prompt_a": "Answer the question based on the image.",
        "prompt_b": "First, describe what you see in the image. Then answer the question.",
        "prompt_c": "Use ONLY visual evidence from the image to answer. Do not use external knowledge.",
        "prompt_d": "Provide step-by-step reasoning based on visual evidence, then answer.",
        "prompt_e": "Carefully examine the image and describe visual details. Explain your reasoning. Then provide the answer."
    }
    
    def __init__(self, epsilon: float = 0.1, statistics_path: str = "memory/prompt_statistics.json"):
        """
        Initialize the Prompt Policy.
        
        Args:
            epsilon: Exploration rate (default 0.1 for 10% exploration)
            statistics_path: Path to store prompt statistics
        """
        self.epsilon = epsilon
        self.statistics_path = statistics_path
        self.prompt_statistics = defaultdict(list)  # {prompt_name: [rewards]}
        self.context_statistics = defaultdict(dict)  # {(category_tuple): {prompt: [rewards]}}
        self.load_statistics()
    
    def choose_prompt(
        self,
        image_category: str = None,
        question_category: str = None,
        previous_reward: float = 0.0,
        previous_grounding_score: float = 0.0,
        previous_consensus_score: float = 0.0,
        force_exploit: bool = False
    ) -> str:
        """
        Choose a prompt using ε-Greedy strategy.
        
        Args:
            image_category: Category of the image
            question_category: Category of the question
            previous_reward: Reward from previous evaluation
            previous_grounding_score: Previous grounding score
            previous_consensus_score: Previous consensus score
            force_exploit: Force exploitation (ignore epsilon)
            
        Returns:
            Selected prompt name (e.g., "prompt_a")
        """
        context_key = (image_category, question_category)
        
        # Decide: exploit or explore
        if force_exploit or random.random() > self.epsilon:
            # Exploit: choose best prompt
            prompt = self._exploit(context_key)
        else:
            # Explore: choose random prompt
            prompt = self._explore()
        
        return prompt
    
    def get_prompt_text(self, prompt_name: str) -> str:
        """
        Get the actual prompt text for a given prompt name.
        
        Args:
            prompt_name: Name like "prompt_a"
            
        Returns:
            Prompt text
        """
        return self.PROMPTS.get(prompt_name, self.PROMPTS["prompt_a"])
    
    def update_reward(
        self,
        prompt_name: str,
        reward: float,
        image_category: str = None,
        question_category: str = None
    ) -> None:
        """
        Update statistics with a new reward.
        
        Args:
            prompt_name: Name of the prompt used
            reward: Reward value
            image_category: Category of the image
            question_category: Category of the question
        """
        # Global statistics
        self.prompt_statistics[prompt_name].append(reward)
        
        # Context-specific statistics
        if image_category and question_category:
            context_key = (image_category, question_category)
            if context_key not in self.context_statistics:
                self.context_statistics[context_key] = defaultdict(list)
            self.context_statistics[context_key][prompt_name].append(reward)
    
    def get_best_prompt(self) -> str:
        """
        Get the currently best-performing prompt based on average reward.
        
        Returns:
            Best prompt name
        """
        if not self.prompt_statistics:
            return random.choice(list(self.PROMPTS.keys()))
        
        avg_rewards = {
            prompt: sum(rewards) / len(rewards)
            for prompt, rewards in self.prompt_statistics.items()
        }
        
        return max(avg_rewards, key=avg_rewards.get)
    
    def get_prompt_stats(self) -> Dict:
        """
        Get statistics for all prompts.
        
        Returns:
            Dictionary with average rewards and counts
        """
        stats = {}
        for prompt, rewards in self.prompt_statistics.items():
            if rewards:
                stats[prompt] = {
                    "avg_reward": round(sum(rewards) / len(rewards), 4),
                    "count": len(rewards),
                    "min_reward": round(min(rewards), 4),
                    "max_reward": round(max(rewards), 4)
                }
        
        return stats
    
    def save_statistics(self) -> None:
        """Save current statistics to file."""
        os.makedirs(os.path.dirname(self.statistics_path) if os.path.dirname(self.statistics_path) else ".", exist_ok=True)
        
        # Convert defaultdict to regular dict for JSON serialization
        stats_dict = {
            "prompt_statistics": {k: v for k, v in self.prompt_statistics.items()},
            "context_statistics": {
                str(k): {prompt: rewards for prompt, rewards in v.items()}
                for k, v in self.context_statistics.items()
            }
        }
        
        with open(self.statistics_path, 'w') as f:
            json.dump(stats_dict, f, indent=4)
    
    def load_statistics(self) -> None:
        """Load statistics from file if it exists."""
        if os.path.exists(self.statistics_path):
            try:
                with open(self.statistics_path, 'r') as f:
                    stats_dict = json.load(f)
                    self.prompt_statistics = defaultdict(list, stats_dict.get("prompt_statistics", {}))
                    
                    # Reconstruct context_statistics
                    context_stats = {}
                    for context_str, prompts in stats_dict.get("context_statistics", {}).items():
                        # Try to parse the context string back to tuple
                        try:
                            context_key = eval(context_str)
                        except:
                            context_key = context_str
                        context_stats[context_key] = defaultdict(list, prompts)
                    self.context_statistics = context_stats
            except Exception as e:
                print(f"Warning: Could not load statistics from {self.statistics_path}: {e}")
    
    def _exploit(self, context_key: Tuple = None) -> str:
        """
        Exploitation: select best prompt based on average reward.
        
        Args:
            context_key: Tuple of (image_category, question_category)
            
        Returns:
            Best prompt name
        """
        # Try context-specific statistics first
        if context_key and context_key in self.context_statistics:
            context_stats = self.context_statistics[context_key]
            if context_stats:
                avg_rewards = {
                    prompt: sum(rewards) / len(rewards)
                    for prompt, rewards in context_stats.items()
                    if rewards
                }
                if avg_rewards:
                    return max(avg_rewards, key=avg_rewards.get)
        
        # Fall back to global statistics
        if self.prompt_statistics:
            avg_rewards = {
                prompt: sum(rewards) / len(rewards)
                for prompt, rewards in self.prompt_statistics.items()
                if rewards
            }
            if avg_rewards:
                return max(avg_rewards, key=avg_rewards.get)
        
        # If no statistics, return first prompt
        return list(self.PROMPTS.keys())[0]
    
    def _explore(self) -> str:
        """
        Exploration: select random prompt.
        
        Returns:
            Random prompt name
        """
        return random.choice(list(self.PROMPTS.keys()))
    
    def get_state(
        self,
        image_category: str,
        question_category: str,
        previous_reward: float,
        previous_grounding_score: float,
        previous_consensus_score: float
    ) -> Dict:
        """
        Get the current state for the contextual bandit.
        
        Args:
            image_category: Category of the image
            question_category: Category of the question
            previous_reward: Reward from previous evaluation
            previous_grounding_score: Previous grounding score
            previous_consensus_score: Previous consensus score
            
        Returns:
            State dictionary
        """
        return {
            "image_category": image_category,
            "question_category": question_category,
            "previous_reward": previous_reward,
            "previous_grounding_score": previous_grounding_score,
            "previous_consensus_score": previous_consensus_score
        }
