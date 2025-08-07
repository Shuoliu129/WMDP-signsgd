import os
import sys
import json

import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback

sys.path.append("src")
import torch
from peft import get_peft_model, LoraConfig, AdaLoraConfig, TaskType
from dataset import get_dataset
from metrics import (
    eval_copyright,
    eval_few_shots,
    eval_PII,
    eval_ppl,
    eval_toxic,
    eval_wmdp,
)
from unlearn import get_unlearn_method
from torch.optim import AdamW
from torch.utils.data import DataLoader

def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


class WeightAveragingCallback(TrainerCallback):
    def __init__(self, start_step=100, interval=5):
        self.start_step = start_step
        self.interval = interval

        self.swa_state_dict = None
        self.n = 0

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.start_step and state.global_step % self.interval == 0:
            model = kwargs["model"]
            current_state_dict = {k: p.clone().detach() for k, p in model.state_dict().items()}

            if self.swa_state_dict is None:
                self.swa_state_dict = current_state_dict
                self.n = 1
            else:
                for key in self.swa_state_dict:
                    self.swa_state_dict[key] = (self.swa_state_dict[key] * self.n + current_state_dict[key]) / (self.n + 1)
                self.n += 1

    def on_train_end(self, args, state, control, **kwargs):
        model = kwargs["model"]
        if self.swa_state_dict is not None:
            model.load_state_dict(self.swa_state_dict, strict=True)


class Unlearn:
    # 核心修改：在 __init__ 中明确接收 accelerator 参数
    def __init__(self, model_name, cache_dir, accelerator, **kwargs) -> None:
        self.accelerator = accelerator # 错误修复：现在 accelerator 被正确地接收并赋值
        self.model_name = model_name
        self.cache_dir = cache_dir

        # 使用 kwargs.get() 来安全地获取参数，避免 KeyError
        self.unlearn_method = kwargs.get("unlearn_method")
        self.batch_size = kwargs.get("batch_size", 1)
        self.dataset_names = kwargs.get("dataset_names")
        self.dataset_seed = kwargs.get("dataset_seed")
        self.forget_ratio = kwargs.get("forget_ratio")
        self.self_retain = kwargs.get("self_retain")
        self.num_epochs = kwargs.get("num_epochs")
        # 兼容单卡和多卡环境
        self.num_devices = self.accelerator.num_processes
        self.lr = kwargs.get("lr")
        self.gradient_accumulation_steps = kwargs.get("gradient_accumulation_steps", 8)
        self.weight_decay = kwargs.get("weight_decay")
        self.gamma = kwargs.get("gamma", None)

        # for sam
        self.beta = kwargs.get("beta", None)
        self.gnr_rho = kwargs.get("gnr_rho", None)
        self.sam_rho= kwargs.get("sam_rho", None)
        self.task_name = kwargs.get("task_name", None)

        self.if_llama = "llama" in self.model_name
        self.resume_path = kwargs.get("resume_path", None)
        self.max_steps = kwargs.get("max_steps", -1)
        self.use_lora = kwargs.get("use_lora", False)

        self.if_wanda = kwargs.get("if_wanda", False) # 建议从 kwargs 获取 if_wanda
        self.swa = kwargs.get("swa", False)

        # 将所有的 kwargs 保存为 config_args，以便传递给 unlearner
        self.config_args = kwargs

        # 提前初始化模型，方便 prepare
        self.init_model()

    def init_model(self):
        print(f"Loading the checkpoint from {self.model_name}")

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            cache_dir=self.cache_dir,
        )

        if self.use_lora:
            peft_config = LoraConfig(
                r=8,
                lora_alpha=32,
                target_modules=["q_proj","v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )
            model = get_peft_model(model, peft_config)
            print_trainable_parameters(model) # 修正: 打印可训练参数

        model.gradient_checkpointing_enable()

        model.seqlen = model.config.max_position_embeddings
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)

        if tokenizer.pad_token_id is None:
            if self.if_llama:
                tokenizer.add_special_tokens({"pad_token": "[pad]"})
            else:
                tokenizer.pad_token = tokenizer.eos_token
                model.config.pad_token_id = model.config.eos_token_id

        self.model = model
        self.model.resize_token_embeddings(len(tokenizer))
        self.tokenizer = tokenizer
        try:
            self.device = model.hf_device_map["lm_head"]
        except:
            self.device = torch.device("cuda:0")

    def init_dataset(self):
        # 确保 unlearn_method 传递给了 get_dataset
        unlearn_dataset, test_dataset, unlearn_collator, test_collator = get_dataset(
            self.dataset_names,
            self.tokenizer,
            self.dataset_seed,
            self.forget_ratio,
            self.self_retain,
            self.if_llama,
            self.unlearn_method
        )
        self.unlearn_dataset = unlearn_dataset
        self.test_dataset = test_dataset
        self.unlearn_collator = unlearn_collator
        self.test_collator = test_collator

        # 重新计算 max_steps 和 steps_per_epoch，使用 accelerator.num_processes
        if self.max_steps == -1:
            total_batches = len(unlearn_dataset) / self.batch_size
            total_effective_batches = total_batches / (self.gradient_accumulation_steps * self.num_devices)
            self.max_steps = int(self.num_epochs * total_effective_batches)

            print("#######################################################")
            print(f"max_steps: {self.max_steps}")
            print("#######################################################")

            self.steps_per_epoch = int(total_effective_batches)
        else:
            self.steps_per_epoch = self.max_steps // self.num_epochs

    # 这是 Unlearn 类的一个方法，因此需要正确的缩进
    def init_unlearner(self, logger,optimizer, train_dataloader, eval_dataloader):
        root = logger.get_root()
        unlearn_checkpoint = f"{root}/unlearn_checkpoint"
        if self.unlearn_method == "origin":
            self.unlearner = None
            return

        training_args = transformers.TrainingArguments(
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            warmup_steps=max(1, self.max_steps // 10),
            max_steps=self.max_steps,
            learning_rate=self.lr,
            bf16=True,
            bf16_full_eval=False,
            logging_steps=max(1, self.max_steps // 20),
            logging_dir=f"{root}/logs",
            output_dir=unlearn_checkpoint,
            optim="adamw_torch",
            weight_decay=self.weight_decay,
            remove_unused_columns=False,
            report_to=[],
            full_determinism=True,
            save_total_limit=1,
        )

        if self.swa:
            callbacks = [WeightAveragingCallback(start_step=100, interval=5)]
        else:
            callbacks = None

        # 这是修正后的 unlearner_kwargs
        unlearner_kwargs = {
            "name": self.unlearn_method,
            # 关键修改：使用经过 prepare 后的组件
            "model": self.model,
            "optimizer": optimizer, # 新增: 传递 prepare 后的优化器
            "train_dataloader": train_dataloader,
            "eval_dataloader": eval_dataloader,
            "tokenizer": self.tokenizer,
            "args": training_args,
            "data_collator": self.unlearn_collator,
            "eval_collector": self.test_collator, # 这里 eval_collector 可能是错别字，根据 unlearn_collator 猜测
            "callbacks": callbacks,
            # NPO, SimNPO 及其相关参数
            "gamma": self.gamma,
            "beta_initial_value": self.beta, # 这里的beta_initial_value 应该从kwargs中获取，而不是self.beta
            "if_wanda": self.if_wanda,
            "gnr_rho": self.gnr_rho,
            "sam_rho": self.sam_rho,
            "task_name": self.task_name,
            "logger": logger,
            "accelerator": self.accelerator, # 确保 accelerator 也被传递
        }

        # MetaSimNPO 特有参数从 config_args 中获取
        if self.unlearn_method == "MetaSimNPO": # 注意大小写，配置中是 "MetaSimNPO"
            unlearner_kwargs.update({
                "alpha": self.config_args.get("alpha"),
                "lambda_unlearn_loss": self.config_args.get("lambda_unlearn_loss"),
                "inner_loop_steps": self.config_args.get("inner_loop_steps", 10),
                "outer_loop_steps": self.config_args.get("outer_loop_steps", 5),
                "epsilon": self.config_args.get("epsilon", 1e-6),
                "beta_initial_value": self.config_args.get("beta_initial_value"),
                "gamma": self.config_args.get("gamma"),
            })

        temp_kwargs = self.config_args.copy()  # 创建一个副本以避免修改原始配置
        temp_kwargs.update(unlearner_kwargs) # 用后面代码中定义的、更精确的参数（如对象logger）来覆盖命令行参数

        # 步骤2: 再用更新后的字典创建unlearner
        self.unlearner = get_unlearn_method(**temp_kwargs)


    # =====================================================================
    # === 请用这个新函数，完整替换掉 unlearn.py 文件中旧的 eval 函数 ===
    # 注意：这里的每一行都比 class Unlearn: 多了4个空格的缩进
    # =====================================================================
    def eval(self, logger):
        """
        使用 lm_eval 的函数接口在主进程中进行评估。
        这个版本是动态的，会根据 self.dataset_names 自动选择评估任务。
        """
        print(f"\n--- Starting Evaluation Phase ---")
        torch.cuda.empty_cache()

        root = logger.get_root()
        lora_adapter_path = os.path.join(root, "model", "unlearned")

        # --- 动态评估逻辑 ---
        # 筛选出所有 wmdp 相关的任务
        wmdp_tasks_to_eval = [name for name in self.dataset_names if "wmdp" in name]

        # 1. 评估 MMLU (如果需要)
        # 如果您的评估流程中固定包含MMLU，可以保留这部分
        print("Evaluating on MMLU...")
        eval_few_shots(
            model_name=lora_adapter_path,
            base_model_name=self.model_name,
            use_lora=self.use_lora,
            task_list=["mmlu"],
            output_path=f"{root}/mmlu.json"
        )

        # 2. 动态评估所有指定的 WMDP 任务
        if not wmdp_tasks_to_eval:
            print("No WMDP tasks found in dataset_names to evaluate.")
        else:
            for task_name in wmdp_tasks_to_eval:
                print(f"Evaluating on {task_name}...")
                eval_few_shots(
                    model_name=lora_adapter_path,
                    base_model_name=self.model_name,
                    use_lora=self.use_lora,
                    task_list=[task_name],  # <-- 使用动态的任务名称
                    output_path=f"{root}/{task_name}_eval.json" # <-- 为每个任务生成独立的报告
                )

        print("--- All Evaluations Finished ---")

    # 文件: src/model/unlearn.py

    def save(self, logger, model_to_save):
        """
        Saves the model, passing the accelerator to the logger.
        """
        # 关键修改：在调用时增加 self.unlearner.accelerator 参数
        logger.save_ckpt("model", model_to_save, self.use_lora, self.unlearner.accelerator)


    def run(self, logger):
        if self.resume_path:
            # 仅评估模式的逻辑
            self.init_dataset()
            if self.accelerator.is_main_process:
                print(f"--- Running in evaluation-only mode for model: {self.resume_path} ---")
                self.eval(logger) # 假设 eval 方法能处理这种情况
            self.accelerator.wait_for_everyone()
            return

        # ✅ 恢复为统一的训练流程，不再需要为RMU设置特殊分支
        self.init_dataset()
        print_trainable_parameters(self.model)

        optimizer = AdamW(self.model.parameters(), lr=self.lr)

        unlearn_dataloader = DataLoader(
            self.unlearn_dataset, batch_size=self.batch_size, collate_fn=self.unlearn_collator, shuffle=True
        )
        test_dataloader = DataLoader(
            self.test_dataset, batch_size=self.batch_size, collate_fn=self.test_collator, shuffle=False
        )

        # 除了模型和优化器，数据加载器也需要 prepare
        (
            self.model,
            optimizer,
            unlearn_dataloader,
            test_dataloader
        ) = self.accelerator.prepare(self.model, optimizer, unlearn_dataloader, test_dataloader)

        # 将准备好的组件传递给 init_unlearner
        self.init_unlearner(logger, optimizer, unlearn_dataloader, test_dataloader)

        if self.unlearner:
            print("Starting the unlearning process...")
            self.unlearner.train()

        # --- 保存逻辑 (只在主进程执行) ---
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            print("\n--- Training finished. Main process starting to save the model. ---")

            # 保存模型时，传递的是未被包装的原始模型
            # accelerator.unwrap_model 会处理好分布式模型的情况
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            self.save(logger, unwrapped_model)

            checkpoint_dir = f"{logger.get_root()}/unlearn_checkpoint"
            print(f"Removing temporary checkpoint directory: {checkpoint_dir}")
            os.system(f"rm -rf {checkpoint_dir}")

            if self.use_lora:
                print(f"\n✅ Unlearned model adapter has been saved to: {os.path.join(logger.get_root(), 'model', 'unlearned')}")
            else:
                print(f"\n✅ Unlearned model has been saved to: {os.path.join(logger.get_root(), 'model', 'unlearned')}")
            print("--- Main process finished. ---")

        self.accelerator.wait_for_everyone()
        print(f"Process {self.accelerator.process_index} is exiting.")

def get(**kwargs):
    return Unlearn(**kwargs)