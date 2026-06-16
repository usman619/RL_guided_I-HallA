#!/usr/bin/env python3
"""
Verification script for RL-Enhanced I-HallA Framework
Checks all components are properly installed and configured
"""

import os
import sys
import json
from pathlib import Path

def check_file_exists(path: str, description: str) -> bool:
    """Check if a file exists and print status."""
    exists = os.path.exists(path)
    status = "✓" if exists else "✗"
    print(f"  {status} {description}: {path}")
    return exists

def check_directory_exists(path: str, description: str) -> bool:
    """Check if a directory exists and print status."""
    exists = os.path.isdir(path)
    status = "✓" if exists else "✗"
    print(f"  {status} {description}: {path}")
    return exists

def check_imports():
    """Check if required packages can be imported."""
    print("\n[Checking Python Imports]")
    
    packages = {
        'pandas': 'pandas',
        'requests': 'requests',
        'PIL': 'Pillow',
        'transformers': 'transformers',
        'matplotlib': 'matplotlib',
        'openpyxl': 'openpyxl',
        'dotenv': 'python-dotenv',
    }
    
    missing = []
    for import_name, package_name in packages.items():
        try:
            __import__(import_name)
            print(f"  ✓ {package_name}")
        except ImportError:
            print(f"  ✗ {package_name} - MISSING")
            missing.append(package_name)
    
    return len(missing) == 0, missing

def check_module_imports():
    """Check if RL framework modules can be imported."""
    print("\n[Checking RL Framework Modules]")
    
    modules = {
        'agents.RewardManager': 'RewardManager',
        'agents.PromptPolicy': 'PromptPolicy',
        'agents.EvaluationAgent': 'EvaluationAgent (Enhanced)',
    }
    
    all_ok = True
    for module_name, description in modules.items():
        try:
            parts = module_name.split('.')
            module = __import__(module_name, fromlist=[parts[-1]])
            print(f"  ✓ {description}")
        except Exception as e:
            print(f"  ✗ {description} - ERROR: {str(e)}")
            all_ok = False
    
    return all_ok

def verify_framework():
    """Main verification function."""
    print("=" * 60)
    print("RL-Enhanced I-HallA Framework - Verification Check")
    print("=" * 60)
    
    results = {
        "files_ok": True,
        "imports_ok": False,
        "modules_ok": False,
        "config_ok": True,
        "all_ok": False
    }
    
    # Check core files
    print("\n[Checking Core Files]")
    files_to_check = [
        ("agents/RewardManager.py", "RewardManager"),
        ("agents/PromptPolicy.py", "PromptPolicy"),
        ("agents/EvaluationAgent.py", "EvaluationAgent (Enhanced)"),
        ("run.py", "Enhanced run script"),
        ("requirements.txt", "Dependencies"),
        ("README.md", "Updated README"),
        ("RL_FRAMEWORK_GUIDE.md", "RL Framework Guide"),
        ("examples.py", "Example scripts"),
        (".env.example", "Environment config template"),
        ("IMPLEMENTATION_SUMMARY.md", "Implementation summary"),
    ]
    
    for file_path, description in files_to_check:
        if not check_file_exists(file_path, description):
            results["files_ok"] = False
    
    # Check directories
    print("\n[Checking Directories]")
    dirs_to_check = [
        ("memory", "Memory storage directory"),
    ]
    
    for dir_path, description in dirs_to_check:
        if not check_directory_exists(dir_path, description):
            results["files_ok"] = False
    
    # Check memory files
    print("\n[Checking Memory Files]")
    memory_files = [
        ("memory/reward_history.json", "Reward history"),
    ]
    
    for file_path, description in memory_files:
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r') as f:
                    json.load(f)
                print(f"  ✓ {description}: {file_path} (valid JSON)")
            except Exception as e:
                print(f"  ✗ {description}: {file_path} (invalid JSON: {str(e)})")
                results["files_ok"] = False
        else:
            print(f"  ✓ {description}: {file_path} (will be created on first run)")
    
    # Check Python imports
    imports_ok, missing = check_imports()
    results["imports_ok"] = imports_ok
    
    if not imports_ok:
        print(f"\n⚠ Missing packages: {', '.join(missing)}")
        print("  Install with: pip install -r requirements.txt")
    
    # Check RL modules
    print("\n[Checking RL Framework Modules]")
    results["modules_ok"] = check_module_imports()
    
    # Check configuration
    print("\n[Checking Configuration]")
    if os.path.exists(".env"):
        print("  ✓ .env file found")
        try:
            from dotenv import load_dotenv
            load_dotenv()
            api_key = os.getenv("OPENROUTER_API_KEY")
            if api_key:
                print("  ✓ OPENROUTER_API_KEY configured")
            else:
                print("  ⚠ OPENROUTER_API_KEY not set in .env")
        except:
            pass
    else:
        print("  ℹ .env file not found (required for OpenRouter)")
        print("    Create .env with: OPENROUTER_API_KEY=sk-or-...")
    
    # Check OpenRouter API key in environment
    import os as os_check
    if os_check.getenv("OPENROUTER_API_KEY"):
        print("  ✓ OPENROUTER_API_KEY found in environment")
    else:
        print("  ⚠ OPENROUTER_API_KEY not in environment")
        print("    Set with: export OPENROUTER_API_KEY=sk-or-...")
    
    # Overall status
    results["all_ok"] = results["files_ok"] and results["imports_ok"] and results["modules_ok"]
    
    # Print summary
    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)
    print(f"Files: {'✓ OK' if results['files_ok'] else '✗ MISSING FILES'}")
    print(f"Imports: {'✓ OK' if results['imports_ok'] else '✗ MISSING PACKAGES'}")
    print(f"Modules: {'✓ OK' if results['modules_ok'] else '✗ MODULE ERRORS'}")
    print(f"Config: {'✓ OK' if results['config_ok'] else '✗ CONFIG ISSUES'}")
    print("=" * 60)
    
    if results["all_ok"]:
        print("\n✓ Framework is ready to use!\n")
        print("Quick start:")
        print("  python run.py --category history --agent_name EvaluationAgent --use_rl\n")
        print("For more information:")
        print("  - See RL_FRAMEWORK_GUIDE.md for comprehensive guide")
        print("  - Run 'python examples.py --mode pipeline' for pipeline overview")
        print("  - Run 'python examples.py --help' for more examples")
        return 0
    else:
        print("\n✗ Framework verification failed. Please fix issues above.\n")
        if not results["imports_ok"]:
            print("Install missing packages:")
            print("  pip install -r requirements.txt\n")
        return 1

if __name__ == "__main__":
    exit_code = verify_framework()
    sys.exit(exit_code)
