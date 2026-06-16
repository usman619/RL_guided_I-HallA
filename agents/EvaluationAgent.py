#############################################################
# RL-Enhanced Evaluation Agent                             #
# Integrates:                                              #
# - Multi-VQA Consensus Evaluation                        #
# - Image-Grounded Reasoning Verification                 #
# - RL-based Prompt Policy Optimization                   #
# Original code by Hojun Choi (2024-12-18)               #
# Enhanced with RL components                             #
#############################################################

import base64
import pandas as pd
import requests
import json
import os
from typing import Dict, List, Tuple, Optional
from utils import ColoredText, load_image, load_text
from agents.PromptPolicy import PromptPolicy
from agents.RewardManager import RewardManager

# Prompt templates with format control
GROUNDED_PROMPT_TEMPLATE = """
You are an evaluator analyzing an image to answer a question.

IMPORTANT: You MUST provide your response in this EXACT format:

Description: [Provide a detailed visual description of relevant elements]
Reasoning: [Explain your reasoning based on the visual evidence]
Answer: [Single letter: A, B, C, D, or E]

---

Question: {question}
Choices:
{choices}

Remember:
- Base ONLY on visual evidence
- Do NOT use external knowledge
- Be precise and factual

Now provide your response following the exact format above:
"""

class EvaluationAgent:
    """
    Enhanced Evaluation Agent with RL-based prompt optimization and multi-VQA consensus.
    
    Pipeline:
    1. Prompt Policy Selection (RL Agent)
    2. Multi-VQA Evaluation (query multiple models)
    3. Parse Description/Reasoning/Answer
    4. Grounding Verification
    5. Consensus Verification
    6. Reward Calculation
    7. Policy Update
    8. Store History
    """

    def __init__(self, api_key, category=None, use_rl=True, openrouter_key=None, use_openrouter=True):
        """
        Initialize the Enhanced Evaluation Agent.
        
        Args:
            api_key: API key (OpenRouter key when use_openrouter=True)
            category: Image category
            use_rl: Whether to use RL-based prompt optimization
            openrouter_key: OpenRouter API key
            use_openrouter: Whether to use OpenRouter (default: True)
        """
        self.api_key = openrouter_key or api_key
        self.use_openrouter = use_openrouter
        self.category = category
        self.use_rl = use_rl
        
        # Initialize RL components
        if use_rl:
            self.prompt_policy = PromptPolicy(epsilon=0.1)
            self.reward_manager = RewardManager()
        
        # Original attributes
        self.results = []
        self.reward_history = []
        self.model_version = "sd-v1-4" # "dalle-3", "sd-v1-4", "sd-v1-5", "sd-v2-0", "sd-xl"
        self.image_type = "normal" # normal/weird 
        self.file_image_directory = f"data/models/{self.model_version}/{self.category}/{self.image_type}"
        self.file_qas_directory = f"data/GPT4o_QA_{self.category}_mod_cois.xlsx"
        
        # OpenRouter configuration
        self.openrouter_api_url = "https://openrouter.ai/api/v1/chat/completions"
        self.openrouter_site_url = "https://ihalla.com"
        self.openrouter_app_name = "I-HallA-RL"
        
        # Multi-VLM configuration - OpenRouter models
        # Valid vision-capable models on OpenRouter
        self.vlm_models = [
            "openai/gpt-4o-mini",
            "openai/gpt-4o"
        ]
        
        # Initialize headers for OpenRouter
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": self.openrouter_site_url,
            "X-Title": self.openrouter_app_name
        }
        
        self.payload = {
            "model": "openai/gpt-4o-mini",
            "messages": []
        }
        
        self.load_reward_history()
    
    def encode_image(self, image_path: str) -> str:
        """Encode image to base64."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def query_vlm(
        self,
        image: str,
        question: str,
        choices: str,
        model: str = "openai/gpt-4o-mini",
        prompt_strategy: str = "prompt_a"
    ) -> Dict:
        """
        Query a single VLM model via OpenRouter with prompt strategy.
        
        Args:
            image: Base64 encoded image
            question: Question text
            choices: Formatted choices
            model: OpenRouter model name
            prompt_strategy: Prompt strategy to use
            
        Returns:
            Dictionary with description, reasoning, and answer
        """
        prompt_text = self.prompt_policy.get_prompt_text(prompt_strategy) if self.use_rl else ""
        
        # Construct the full prompt
        full_prompt = GROUNDED_PROMPT_TEMPLATE.format(
            question=question,
            choices=choices
        )
        
        if prompt_text:
            full_prompt = f"{prompt_text}\n\n{full_prompt}"
        
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image}"
                            }
                        },
                        {
                            "type": "text",
                            "text": full_prompt
                        }
                    ]
                }
            ],
            "temperature": 0.7,
            "max_tokens": 500
        }
        
        try:
            response = requests.post(
                self.openrouter_api_url if self.use_openrouter else "https://api.openai.com/v1/chat/completions",
                headers=self.headers,
                json=payload
            )
            
            if response.status_code != 200:
                print(ColoredText.color_text(f"API Error: {response.status_code} - {response.text}", ColoredText.RED))
                return {"description": "", "reasoning": "", "answer": ""}
            
            content = response.json()['choices'][0]['message']['content']
            return self._parse_grounded_response(content)
        except Exception as e:
            print(ColoredText.color_text(f"ERROR querying {model}: {str(e)}", ColoredText.RED))
            return {"description": "", "reasoning": "", "answer": ""}
    
    def query_multi_vlm(
        self,
        image: str,
        question: str,
        choices: str,
        prompt_strategy: str = "prompt_a"
    ) -> Dict:
        """
        Query multiple VLM models for consensus evaluation.
        
        Args:
            image: Base64 encoded image
            question: Question text
            choices: Formatted choices
            prompt_strategy: Prompt strategy to use
            
        Returns:
            Dictionary with multi-model results and consensus
        """
        results = {
            "models": [],
            "answers": [],
            "descriptions": [],
            "reasonings": []
        }
        
        for model in self.vlm_models:
            print(ColoredText.color_text(f"Querying {model}...", ColoredText.CYAN))
            response = self.query_vlm(image, question, choices, model, prompt_strategy)
            
            results["models"].append(model)
            results["answers"].append(response.get("answer", ""))
            results["descriptions"].append(response.get("description", ""))
            results["reasonings"].append(response.get("reasoning", ""))
        
        return results
    
    def _parse_grounded_response(self, content: str) -> Dict:
        """
        Parse the grounded response with Description/Reasoning/Answer format.
        
        Args:
            content: Response content from VLM
            
        Returns:
            Dictionary with parsed components
        """
        result = {
            "description": "",
            "reasoning": "",
            "answer": ""
        }
        
        # Parse Description
        if "Description:" in content:
            try:
                desc_start = content.find("Description:") + len("Description:")
                desc_end = content.find("Reasoning:") if "Reasoning:" in content else len(content)
                result["description"] = content[desc_start:desc_end].strip()
            except:
                pass
        
        # Parse Reasoning
        if "Reasoning:" in content:
            try:
                reason_start = content.find("Reasoning:") + len("Reasoning:")
                reason_end = content.find("Answer:") if "Answer:" in content else len(content)
                result["reasoning"] = content[reason_start:reason_end].strip()
            except:
                pass
        
        # Parse Answer
        if "Answer:" in content:
            try:
                answer_start = content.find("Answer:") + len("Answer:")
                answer_text = content[answer_start:].strip()
                # Extract first letter
                for char in answer_text:
                    if char.upper() in ['A', 'B', 'C', 'D', 'E']:
                        result["answer"] = char.upper()
                        break
            except:
                pass
        
        return result
    
    def evaluate_sample(
        self,
        image: str,
        question: str,
        choices: str,
        ground_truth: str,
        image_category: str = None,
        question_category: str = None,
        previous_reward: float = 0.0,
        previous_grounding_score: float = 0.0,
        previous_consensus_score: float = 0.0
    ) -> Dict:
        """
        Evaluate a single sample using the complete RL pipeline.
        
        Args:
            image: Base64 encoded image
            question: Question text
            choices: Formatted choices
            ground_truth: Ground truth answer
            image_category: Category of image
            question_category: Category of question
            previous_reward: Previous reward for context
            previous_grounding_score: Previous grounding score
            previous_consensus_score: Previous consensus score
            
        Returns:
            Evaluation results with reward and metrics
        """
        result = {
            "prompt_used": "",
            "answers": [],
            "description": "",
            "reasoning": "",
            "majority_answer": "",
            "consensus_score": 0.0,
            "grounding_score": 0.0,
            "is_correct": False,
            "reward": 0.0,
            "agreement_score": 0.0
        }
        
        if not self.use_rl:
            # Legacy mode: single query
            response = self.query_vlm(image, question, choices, "gpt-4o-mini", "prompt_a")
            result["answers"] = [response["answer"]]
            result["description"] = response["description"]
            result["reasoning"] = response["reasoning"]
            result["majority_answer"] = response["answer"]
        else:
            # RL mode: prompt selection + multi-VQA
            # Step 1: Prompt Policy Selection
            prompt_strategy = self.prompt_policy.choose_prompt(
                image_category=image_category,
                question_category=question_category,
                previous_reward=previous_reward,
                previous_grounding_score=previous_grounding_score,
                previous_consensus_score=previous_consensus_score
            )
            result["prompt_used"] = prompt_strategy
            print(ColoredText.color_text(f"Selected prompt: {prompt_strategy}", ColoredText.YELLOW))
            
            # Step 2: Multi-VQA Evaluation
            multi_responses = self.query_multi_vlm(image, question, choices, prompt_strategy)
            result["answers"] = multi_responses["answers"]
            result["description"] = multi_responses["descriptions"][0]  # Use first model's description
            result["reasoning"] = multi_responses["reasonings"][0]  # Use first model's reasoning
            
            # Step 3: Grounding Verification
            grounding_score = self.reward_manager.grounding_score(
                result["description"],
                result["reasoning"],
                result["majority_answer"]
            )
            result["grounding_score"] = grounding_score
            
            # Step 4: Consensus Verification
            consensus_score, majority_answer = self.reward_manager.consensus_score(result["answers"])
            result["consensus_score"] = consensus_score
            result["majority_answer"] = majority_answer
            
            # Step 5: Agreement Score
            agreement_score = self.reward_manager.agreement_score(result["answers"])
            result["agreement_score"] = agreement_score
            
            # Step 6: Check if correct
            result["is_correct"] = (majority_answer.upper() == ground_truth.upper())
            
            # Step 7: Compute Reward
            reward = self.reward_manager.calculate_reward(
                result["is_correct"],
                grounding_score,
                consensus_score,
                result["description"],
                result["reasoning"]
            )
            result["reward"] = reward
            
            # Step 8: Update Policy
            self.prompt_policy.update_reward(
                prompt_strategy,
                reward,
                image_category,
                question_category
            )
            
            # Step 9: Store History
            history_entry = self.reward_manager.log_reward_history(
                prompt_strategy,
                reward,
                grounding_score,
                consensus_score
            )
            self.reward_history.append(history_entry)
        
        return result
    
    def run(self):
        """Execute the evaluation pipeline."""
        print(ColoredText.color_text("Loading images and QAs...", ColoredText.YELLOW))
        qas = load_text(self.file_qas_directory)
        data_indices = qas['Sheet1'].iloc[:, 0]
        qas_cois = qas['Sheet1'].iloc[:, 1]
        qas_questions = qas['Sheet1'].iloc[:, 2]
        qas_choices = qas['Sheet1'].iloc[:, 3]
        qas_answers = qas['Sheet1'].iloc[:, 4]
        images = load_image(self.file_image_directory)
        
        print(ColoredText.color_text("Processing samples with RL pipeline...", ColoredText.YELLOW))
        
        tot_score = 0
        evaluated_questions = 0
        
        for image_path in images:
            data_index = int(image_path.split('/')[-1].split('.')[0])
            print(ColoredText.color_text(f"\nProcessing image {data_index}...", ColoredText.MAGENTA))
            
            image = self.encode_image(image_path)
            score = 0
            
            for qas_data_index, coi, question, choices, answer in zip(
                data_indices, qas_cois, qas_questions, qas_choices, qas_answers
            ):
                if data_index != qas_data_index:
                    continue
                
                # Evaluate sample
                eval_result = self.evaluate_sample(
                    image,
                    question,
                    choices,
                    answer,
                    image_category=self.category,
                    question_category=str(coi),
                    previous_reward=0.0,
                    previous_grounding_score=0.0,
                    previous_consensus_score=0.0
                )
                
                # Check if correct
                is_correct = eval_result["is_correct"] or (
                    eval_result["majority_answer"].upper() == answer[0].upper()
                )
                
                if is_correct:
                    score += 1
                
                evaluated_questions += 1
                
                # Log result
                self.results.append({
                    "model_version": self.model_version,
                    "data_index": data_index,
                    "question": question,
                    "choices": choices,
                    "gt_answer": answer[0].lower(),
                    "pred_answer": eval_result["majority_answer"].lower(),
                    "prompt_used": eval_result.get("prompt_used", "single_query"),
                    "grounding_score": round(eval_result.get("grounding_score", 0.0), 4),
                    "consensus_score": round(eval_result.get("consensus_score", 0.0), 4),
                    "agreement_score": round(eval_result.get("agreement_score", 0.0), 4),
                    "reward": round(eval_result.get("reward", 0.0), 4),
                    "description": eval_result.get("description", ""),
                    "reasoning": eval_result.get("reasoning", ""),
                    "full_answer": eval_result.get("majority_answer", ""),
                    "is_correct": int(is_correct),
                    "score": score / 5 if evaluated_questions > 0 else 0,
                })
            
            tot_score += score
        
        # Final statistics
        final_score = 0 if evaluated_questions == 0 else tot_score / evaluated_questions
        print(ColoredText.color_text(f"Final Score: {final_score}", ColoredText.GREEN))
        
        self.results.append({
            "model_version": "",
            "data_index": "",
            "question": "",
            "choices": "",
            "gt_answer": "",
            "pred_answer": "",
            "prompt_used": "",
            "grounding_score": "",
            "consensus_score": "",
            "agreement_score": "",
            "reward": "",
            "description": "",
            "reasoning": "",
            "full_answer": "",
            "is_correct": "",
            "score": final_score,
        })
        
        # Save results
        df = pd.DataFrame(self.results)
        output_file = f"score_{self.category}_{self.model_version}_{self.image_type}-rl-enhanced.xlsx"
        df.to_excel(output_file, index=False)
        print(ColoredText.color_text(f"Results saved to {output_file}", ColoredText.GREEN))
        
        # Save reward history and policy statistics
        if self.use_rl:
            self.save_reward_history()
            self.prompt_policy.save_statistics()
            self._print_policy_summary()
    
    def save_reward_history(self):
        """Save reward history to JSON."""
        os.makedirs("memory", exist_ok=True)
        with open("memory/reward_history.json", 'w') as f:
            json.dump(self.reward_history, f, indent=4)
        print(ColoredText.color_text("Reward history saved", ColoredText.GREEN))
    
    def load_reward_history(self):
        """Load reward history from JSON if it exists."""
        if os.path.exists("memory/reward_history.json"):
            try:
                with open("memory/reward_history.json", 'r') as f:
                    self.reward_history = json.load(f)
            except:
                self.reward_history = []
    
    def _print_policy_summary(self):
        """Print RL policy summary."""
        print(ColoredText.color_text("\n=== RL Policy Summary ===", ColoredText.CYAN))
        stats = self.prompt_policy.get_prompt_stats()
        for prompt, metrics in stats.items():
            print(f"{prompt}: avg_reward={metrics['avg_reward']}, count={metrics['count']}")
        best_prompt = self.prompt_policy.get_best_prompt()
        print(ColoredText.color_text(f"Best prompt: {best_prompt}", ColoredText.GREEN))
        
