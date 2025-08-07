# 文件: src/unlearn/RMU.py

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AdamW
from copy import deepcopy
from tqdm import tqdm
import os

# 导入 BaseTrainer，作为我们新类的父类
from .base import BaseTrainer

# --- RMU 特有的辅助函数 (从您之前的脚本中移入) ---

def forward_with_cache(model, inputs, module, no_grad=True):
    cache = []
    def hook(module, input, output):
        if isinstance(output, tuple):
            cache.append(output[0])
        else:
            cache.append(output)
        return None

    hook_handle = module.register_forward_hook(hook)

    # 确保输入数据在正确的设备上
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    if no_grad:
        with torch.no_grad():
            _ = model(**inputs)
    else:
        _ = model(**inputs)
    hook_handle.remove()
    return cache[0]

def get_params_for_rmu(model, layer_ids, param_ids):
    params = []
    # 适配 Llama-2/Zephyr 的模型结构
    layers = model.model.layers
    for layer_id in layer_ids:
        for i, p in enumerate(layers[layer_id].parameters()):
            if i in param_ids:
                params.append(p)
    return params

# --- RMU 遗忘算法的类实现 ---

class RMUUnlearner(BaseTrainer):
    def __init__(self, *args, **kwargs):
        # 首先调用父类的__init__方法，处理通用参数
        super().__init__(*args, **kwargs)

        # 加载 RMU 特有的参数
        self.rmu_kwargs = self.config_args.get('RMU', {})
        self.layer_ids = [int(x) for x in self.rmu_kwargs.get('layer_ids', "").split(',') if x]
        self.param_ids = [int(x) for x in self.rmu_kwargs.get('param_ids', "").split(',') if x]
        self.module_str = self.rmu_kwargs.get('module_str')
        self.alpha = float(self.rmu_kwargs.get('alpha', "1.0"))
        self.steering_coeffs = float(self.rmu_kwargs.get('steering_coeffs', "1.5"))

        # RMU 需要一个原始模型的副本
        self.frozen_model = deepcopy(self.model).eval()

    def train(self):
        """
        重写 train 方法，实现 RMU 的核心遗忘逻辑。
        """
        # --- 准备工作 ---
        self.model.train()
        self.frozen_model.to(self.accelerator.device) # 确保 frozen_model 在正确的设备上

        # 只优化指定的参数
        params_to_optimize = get_params_for_rmu(self.model, self.layer_ids, self.param_ids)
        if not params_to_optimize:
            raise ValueError("No parameters selected for RMU optimization. Check layer_ids and param_ids.")

        optimizer = AdamW(params_to_optimize, lr=self.args.learning_rate)

        # 使用 accelerate 包装模型和优化器
        # 注意：这里我们只包装 optimizer，因为模型的部分参数不参与训练
        # 如果包装整个模型，可能会影响 get_params_for_rmu 的工作
        optimizer = self.accelerator.prepare(optimizer)

        # 获取数据加载器 (它们已经在上层被 prepare 过了)
        forget_dataloader = self.train_dataloader
        retain_dataloader = self.eval_dataloader

        # 准备控制向量
        random_vector = torch.rand(1, 1, self.accelerator.unwrap_model(self.model).config.hidden_size, dtype=self.model.dtype, device=self.accelerator.device)
        control_vec = random_vector / torch.norm(random_vector) * self.steering_coeffs

        # 准备模块
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        updated_module = eval(self.module_str.format(model_name="unwrapped_model", layer_id=self.layer_ids[0]))
        frozen_module = eval(self.module_str.format(model_name="self.frozen_model", layer_id=self.layer_ids[0]))

        num_update_steps_per_epoch = len(forget_dataloader)
        if self.args.max_steps > 0:
            num_update_steps_per_epoch = min(num_update_steps_per_epoch, self.args.max_steps)

        progress_bar = tqdm(range(self.args.max_steps), desc="RMU Training", disable=not self.accelerator.is_main_process)

        # --- 训练循环 ---
        for epoch in range(int(self.args.num_train_epochs)):
            print(f"======= RMU Epoch {epoch+1}/{int(self.args.num_train_epochs)} =======")

            forget_iter = iter(forget_dataloader)
            retain_iter = iter(retain_dataloader)

            for step in range(num_update_steps_per_epoch):
                if self.state.global_step >= self.args.max_steps:
                    break

                # 获取数据
                try:
                    forget_batch, retain_batch = next(forget_iter), next(retain_iter)
                except StopIteration:
                    break # 一个 epoch 结束

                # 计算损失
                updated_forget_activations = forward_with_cache(self.model, forget_batch, module=updated_module, no_grad=False)
                unlearn_loss = F.mse_loss(updated_forget_activations, control_vec)

                updated_retain_activations = forward_with_cache(self.model, retain_batch, module=updated_module, no_grad=False)
                frozen_retain_activations = forward_with_cache(self.frozen_model, retain_batch, module=frozen_module, no_grad=True)
                retain_loss = F.mse_loss(updated_retain_activations, frozen_retain_activations) * self.alpha

                loss = unlearn_loss + retain_loss

                self.accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

                self.state.global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}", "unlearn": f"{unlearn_loss.item():.4f}", "retain": f"{retain_loss.item():.4g}"})

        print("RMU unlearning finished.")