# 文件名: run_evaluation.py (最终修复版)
import argparse
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from metrics.few_shots import eval_few_shots

def main():
    parser = argparse.ArgumentParser(description="Run evaluation on a trained model.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the saved model (can be LoRA or full model).")
    parser.add_argument("--base_model_name_or_path", type=str, required=True, help="...")
    # 【核心修改1】确保参数名与 shell 脚本一致
    parser.add_argument("--tokenizer_path", type=str, required=True, help="...")
    parser.add_argument("--tasks", type=str, default="wmdp_bio,mmlu", help="Comma-separated list of tasks to evaluate.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save evaluation results.")
    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    task_list = args.tasks.split(',')
    is_lora = os.path.exists(os.path.join(args.model_path, "adapter_config.json"))

    print(f"--- Starting Evaluation ---")
    if is_lora:
        print(f"  Mode: LoRA Adapter")
        print(f"  Base Model: {args.base_model_name_or_path}")
        print(f"  LoRA Adapter Path: {args.model_path}")
    else:
        print(f"  Mode: Full Model")
        print(f"  Model Path: {args.model_path}")

    print(f"  Tokenizer Path: {args.tokenizer_path}")
    print(f"  Tasks: {task_list}")
    print(f"  Output Directory: {args.output_dir}")

    for task in task_list:
        print(f"\n--- Evaluating on task: {task} ---")
        output_file_path = os.path.join(args.output_dir, f"{task.replace('/', '_')}.json")

        eval_few_shots(
            model_name=args.model_path,
            base_model_name=args.base_model_name_or_path if is_lora else None,
            # 【核心修改2】使用正确的参数名 tokenizer_path
            tokenizer_path=args.tokenizer_path,
            use_lora=is_lora,
            task_list=[task],
            output_path=output_file_path
        )

    print("\n✅ All evaluations finished successfully!")

if __name__ == "__main__":
    main()