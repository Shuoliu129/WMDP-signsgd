# 文件: src/metrics/few_shots.py (最终决定版 - Merge & Save)
import lm_eval
import json
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import tempfile # 用于创建临时文件夹
import shutil   # 用于删除临时文件夹

# NumpyEncoder class 保持不变
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)): return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)): return float(obj)
        elif isinstance(obj, np.ndarray): return obj.tolist()
        try: return json.JSONEncoder.default(self, obj)
        except TypeError: return str(obj)

# 【最终修正】采用“合并-保存-再加载”的终极方案
def eval_few_shots(
        model_name,
        task_list,
        output_path,
        base_model_name=None,
        tokenizer_path=None,
        use_lora=False,
        batch_size="auto"
):
    print(f"--- Starting lm_eval functionally (Final Merge-and-Save Strategy) ---")
    print(f"  Tasks: {task_list}")

    # 创建一个临时文件夹来存放合并后的模型
    temp_model_dir = tempfile.mkdtemp()
    print(f"  Created temporary directory for merged model: {temp_model_dir}")

    if use_lora:
        print(f"  Mode: LoRA Adapter")
        # 1. 加载基础模型
        print(f"  Loading base model: {base_model_name}")
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16,
            device_map="auto" # 先加载到GPU
        )
        # 2. 加载LoRA适配器
        print(f"  Loading LoRA adapter from: {model_name}")
        model = PeftModel.from_pretrained(model, model_name)
        # 3. 【关键】合并LoRA权重到基础模型中
        print("  Merging LoRA adapter into base model...")
        model = model.merge_and_unload()
        print("  Merge complete.")

        # 加载分词器
        if not tokenizer_path: raise ValueError("`tokenizer_path` must be provided.")
        print(f"  Loading tokenizer from: {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

        # 4. 将合并后的完整模型和分词器保存到临时文件夹
        print(f"  Saving merged model to temporary directory...")
        model.save_pretrained(temp_model_dir)
        tokenizer.save_pretrained(temp_model_dir)
        print("  Save complete.")

        # 评估的目标现在是这个临时的、完整的模型
        eval_model_path = temp_model_dir
    else:
        # 非LoRA模型直接使用原始路径
        print(f"  Mode: Full Model")
        eval_model_path = model_name

    # ------------------------------------------------------------------
    # 让 lm-eval 用最原始、最简单的方式加载一个完整模型
    # ------------------------------------------------------------------
    model_args_dict = {
        "pretrained": eval_model_path,
        "tokenizer": eval_model_path, # 分词器也从临时目录加载
        "cache_dir": "./.cache"
    }

    results = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args_dict,
        tasks=task_list,
        batch_size=batch_size,
    )

    # 清理临时文件夹
    print(f"  Cleaning up temporary directory: {temp_model_dir}")
    shutil.rmtree(temp_model_dir)

    # 保存结果 (保持不变)
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder)

    print(f"--- Evaluation results saved to {output_path} ---")
    return results