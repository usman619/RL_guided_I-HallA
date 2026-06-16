#############################################################
# Enhanced Framework Runner with RL Support                #
# Original code by Hojun Choi (2024-12-18)                #
# Enhanced with RL components                             #
#############################################################

import importlib
import argparse
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

AGENTS = [
    "ImageAgent",
    "CaptionAgent",
    "CatAgent",
    "QAAgent",
    "EvaluationAgent",
    "InstructionAgent",
    "CoIAgent"
]

# Get API keys from environment or constants
YOUR_API_KEY = os.getenv("OPENAI_API_KEY", "[API Key]")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", None)


def import_agent(agent_name):
    """Import agent class dynamically."""
    try:
        module = importlib.import_module(f"agents.{agent_name}")
        return getattr(module, agent_name)
    except (ModuleNotFoundError, AttributeError) as e:
        print(f"Error importing {agent_name}: {e}")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a specific agent with a given category."
    )
    parser.add_argument(
        "--category",
        type=str,
        required=True,
        help="The category to be processed by the agent."
    )
    parser.add_argument(
        "--agent_name",
        type=str,
        required=True,
        help="The name of the agent to use.",
        choices=AGENTS
    )
    parser.add_argument(
        "--use_rl",
        action="store_true",
        default=False,
        help="Enable RL-based prompt optimization (for EvaluationAgent)"
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.1,
        help="Exploration rate for RL (default: 0.1)"
    )
    parser.add_argument(
        "--model_version",
        type=str,
        default="dalle-3",
        help="Model version to use (default: dalle-3)"
    )
    parser.add_argument(
        "--image_type",
        type=str,
        default="normal",
        choices=["normal", "weird"],
        help="Image type to process (default: normal)"
    )
    
    args = parser.parse_args()

    agent_class = import_agent(args.agent_name)

    if agent_class is not None:
        # Special handling for EvaluationAgent with RL
        if args.agent_name == "EvaluationAgent":
            agent_instance = agent_class(
                api_key=YOUR_API_KEY,
                category=args.category,
                use_rl=args.use_rl,
                openrouter_key=OPENROUTER_API_KEY
            )
            
            # Set additional parameters if provided
            if hasattr(agent_instance, 'model_version'):
                agent_instance.model_version = args.model_version
            if hasattr(agent_instance, 'image_type'):
                agent_instance.image_type = args.image_type
                
            # Set epsilon if RL is enabled
            if args.use_rl and hasattr(agent_instance, 'prompt_policy'):
                agent_instance.prompt_policy.epsilon = args.epsilon
        else:
            # Standard agent instantiation
            agent_instance = agent_class(YOUR_API_KEY, args.category)

        agent_instance.run()
    else:
        print(f"{args.agent_name} could not be imported or instantiated.")

