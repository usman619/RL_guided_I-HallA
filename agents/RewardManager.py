#############################################################
# Reward Manager for RL-based Evaluation                   #
# Computes rewards based on accuracy, grounding, and       #
# consensus across multiple VLM models                     #
#############################################################

import re
import os
import json
from typing import Dict, List, Tuple

class RewardManager:
    """
    Manages reward computation for the RL agent.
    
    Reward components:
    - Accuracy Reward: +1 for correct answer
    - Grounding Reward: +0.5 for grounded description/reasoning
    - Consensus Reward: +0.5 for multi-VQA agreement
    - Hallucination Penalty: -1 for grounding failures
    - Uncertainty Penalty: -0.5 for uncertain statements
    """
    
    def __init__(self, model_version="default", image_type="normal"):
        
        # 1. Create dynamic directory
        self.base_dir = f"memory/{model_version}/{image_type}"
        os.makedirs(self.base_dir, exist_ok=True)
        
        # 2. Set dynamic paths
        self.history_path = os.path.join(self.base_dir, "reward_history.json")
        
        # 3. Initialize the keyword lists
        self.uncertainty_keywords = [
            "cannot see", "can't see", "not visible", "not shown",
            "unclear", "uncertain", "blurry", "not clear",
            "hard to see", "difficult to see", "indistinct"
        ]
        
        self.hallucination_keywords = [
            "cannot see", "can't see", "not visible", "not shown",
            "unclear", "uncertain", "blurry", "not clear"
        ]
        
    def save_history_entry(self, entry: dict):
        """Appends entry to the dynamically mapped history file."""
        history = []
        if os.path.exists(self.history_path):
            try:
                with open(self.history_path, 'r') as f:
                    history = json.load(f)
            except json.JSONDecodeError:
                pass
                
        history.append(entry)
        with open(self.history_path, 'w') as f:
            json.dump(history, f, indent=4)
    
    def calculate_reward(
        self,
        is_correct: bool,
        grounding_score: float,
        consensus_score: float,
        description: str = "",
        reasoning: str = ""
    ) -> float:
        """
        Calculate total reward for a single evaluation.
        
        Args:
            is_correct: Whether the answer is correct
            grounding_score: Score between 0-1 for grounding quality
            consensus_score: Score between 0-1 for multi-VQA agreement
            description: Visual description from VLM
            reasoning: Reasoning from VLM
            
        Returns:
            Total reward value
        """
        reward = 0.0
        
        # Accuracy Reward
        if is_correct:
            reward += 1.0
        
        # Grounding Reward (max +0.5)
        reward += grounding_score * 0.5
        
        # Consensus Reward (max +0.5)
        reward += consensus_score * 0.5
        
        # Penalties
        # Hallucination Penalty
        if not self._verify_grounding(description, reasoning):
            reward -= 1.0
        
        # Uncertainty Penalty
        uncertainty_penalty = self._calculate_uncertainty_penalty(description, reasoning)
        reward -= uncertainty_penalty
        
        return reward
    
    def grounding_score(
        self,
        description: str,
        reasoning: str,
        answer: str
    ) -> float:
        """
        Compute grounding score based on visual evidence quality.
        
        Checks if:
        - Description contains visual details
        - Reasoning references the description
        - Answer is grounded in visual evidence
        
        Args:
            description: Visual description
            reasoning: Reasoning process
            answer: Final answer
            
        Returns:
            Score between 0-1
        """
        score = 1.0
        
        # Check for missing details
        if not description or len(description.strip()) < 20:
            score -= 0.3
        
        # Check for weak visual evidence
        if self._has_weak_evidence(description):
            score -= 0.2
        
        # Check for uncertainty in reasoning
        if self._has_uncertainty(reasoning):
            score -= 0.2
        
        # Check for consistency between description, reasoning, and answer
        if not self._is_consistent(description, reasoning, answer):
            score -= 0.2
        
        return max(0.0, score)
    
    def consensus_score(self, answers: List[str], weights: Dict[str, float] = None) -> Tuple[float, str]:
        """
        Compute consensus score across multiple VLM models.
        
        Args:
            answers: List of answers from different models
            weights: Optional weights for each model (not used for now)
            
        Returns:
            Tuple of (consensus_score, majority_answer)
        """
        if not answers:
            return 0.0, ""
        
        # Count answer frequencies
        answer_counts = {}
        for answer in answers:
            clean_answer = answer.strip().upper()
            if clean_answer:
                answer_counts[clean_answer] = answer_counts.get(clean_answer, 0) + 1
        
        if not answer_counts:
            return 0.0, ""
        
        # Get majority answer
        majority_answer = max(answer_counts, key=answer_counts.get)
        majority_count = answer_counts[majority_answer]
        
        # Compute consensus score (agreement ratio)
        agreement_ratio = majority_count / len(answers)
        
        return agreement_ratio, majority_answer
    
    def agreement_score(self, answers: List[str]) -> float:
        """
        Calculate agreement score among multiple models.
        
        Args:
            answers: List of answers from different models
            
        Returns:
            Score between 0-1
        """
        if not answers or len(answers) < 2:
            return 1.0 if answers else 0.0
        
        # Count matches with first answer
        first_answer = answers[0].strip().upper()
        matches = sum(1 for ans in answers if ans.strip().upper() == first_answer)
        
        return matches / len(answers)
    
    def _verify_grounding(self, description: str, reasoning: str) -> bool:
        """
        Verify if the description and reasoning are grounded in visual evidence.
        
        Returns True if grounding is adequate, False otherwise.
        """
        if not description or len(description.strip()) < 10:
            return False
        
        if self._has_strong_uncertainty(reasoning):
            return False
        
        return True
    
    def _has_weak_evidence(self, description: str) -> bool:
        """Check if description has weak visual evidence."""
        weak_indicators = ["might", "could", "perhaps", "possibly", "seems like"]
        description_lower = description.lower()
        return any(indicator in description_lower for indicator in weak_indicators)
    
    def _has_uncertainty(self, text: str) -> bool:
        """Check if text contains uncertainty markers."""
        return any(keyword in text.lower() for keyword in self.uncertainty_keywords)
    
    def _has_strong_uncertainty(self, text: str) -> bool:
        """Check if text contains strong uncertainty (hallucination keywords)."""
        return any(keyword in text.lower() for keyword in self.hallucination_keywords)
    
    def _is_consistent(self, description: str, reasoning: str, answer: str) -> bool:
        """Check if reasoning and answer are consistent with description."""
        # Extract key nouns/entities from description
        description_lower = description.lower()
        reasoning_lower = reasoning.lower()
        
        # Simple heuristic: check if reasoning references description
        # (In production, use NLP similarity measures)
        return len(reasoning_lower) > 5  # Basic check
    
    def _calculate_uncertainty_penalty(self, description: str, reasoning: str) -> float:
        """
        Calculate penalty based on uncertainty markers found.
        
        Returns:
            Penalty value (0 to 0.5)
        """
        penalty = 0.0
        combined_text = (description + " " + reasoning).lower()
        
        for keyword in self.uncertainty_keywords:
            if keyword in combined_text:
                penalty += 0.1
        
        return min(0.5, penalty)  # Cap at 0.5
    
    def log_reward_history(self, prompt: str, reward: float, grounding_score: float, consensus_score: float) -> Dict:
        """
        Create a log entry for reward history.
        
        Args:
            prompt: Prompt strategy used
            reward: Computed reward value
            grounding_score: Grounding score
            consensus_score: Consensus score
            
        Returns:
            Dictionary containing all information
        """
        return {
            "prompt": prompt,
            "reward": round(reward, 4),
            "grounding_score": round(grounding_score, 4),
            "consensus_score": round(consensus_score, 4)
        }
