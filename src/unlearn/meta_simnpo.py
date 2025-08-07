# src/unlearn/meta_simnpo.py
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from tqdm import tqdm
import torch.optim as optim
import logging
import os

# 导入 BaseTrainer
from .base import BaseTrainer
from accelerate import Accelerator
logger = logging.getLogger(__name__)

class MetaSimNPOUnlearner(BaseTrainer):
    """
    实现了您描述的 Meta-SimNPO 遗忘算法，继承自 BaseTrainer。
    核心思想：通过双层优化，交替迭代更新模型参数 θ* 和元参数 β。
    内循环：在给定 β 的情况下，使用 SGD 优化 θ 以最小化遗忘和保留损失。
    外循环：根据内循环得到的 θ*，利用 β 的闭式近似解更新 β。
    """
    # ------------------- __init__ 方法 (最终修正版) -------------------
    def __init__(self,
                 model=None,
                 tokenizer=None,
                 train_dataloader=None,
                 eval_dataloader=None,
                 optimizer=None,
                 accelerator=None,
                 args=None,
                 data_collator=None,
                 compute_metrics=None,
                 alpha: float = None,
                 beta_initial_value: float = None,
                 gamma: float = None,
                 lambda_unlearn_loss: float = None,
                 inner_loop_steps: int = None,
                 outer_loop_steps: int = None,
                 lr_inner: float = 1e-5,
                 epsilon: float = 1e-8,
                 logger=None,
                 train_dataset=None,  # 接收 train_dataset 以传递给父类
                 eval_dataset=None,   # 接收 eval_dataset 以传递给父类
                 lr_outer: float = None,
                 beta_reg_alpha: float = None,
                 final_train_steps: int = None,
                 lr_final_sgd: float = None,
                 **kwargs):

        # 1. 核心对象检查
        if accelerator is None:
            raise ValueError("FATAL: Accelerator object was not passed to MetaSimNPOUnlearner.")
        if optimizer is None:
            raise ValueError("FATAL: Optimizer object was not passed to MetaSimNPOUnlearner.")
        if train_dataloader is None or eval_dataloader is None:
            raise ValueError("FATAL: Dataloaders were not passed to MetaSimNPOUnlearner.")

        # 2. 只将父类 `transformers.Trainer` 认识的参数传递给 super().__init__()
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            optimizer=optimizer,
            compute_metrics=compute_metrics
        )

        # 3. 为我们自己的类设置所有必需的属性
        self.accelerator = accelerator
        self.optimizer = optimizer
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.alpha_meta = alpha
        self.lambda_unlearn_loss = lambda_unlearn_loss
        self.inner_loop_steps = inner_loop_steps
        self.outer_loop_steps = outer_loop_steps
        self.lr_inner = lr_inner
        self.gamma_simnpo = gamma
        self.epsilon = epsilon
        self.logger = logger or logging.getLogger(__name__)
        self.lr_outer = lr_outer
        self.beta_reg_alpha = beta_reg_alpha
        self.final_train_steps = final_train_steps
        self.lr_final_sgd = lr_final_sgd

        # 初始化 beta 参数
        if beta_initial_value is None:
            self.logger.warning("beta_initial_value is None, using default 1.0.")
            beta_initial_value = 1.0

        # 1. 先创建“车钥匙” self.beta_param
        device = self.accelerator.device
        self.beta_param = torch.nn.Parameter(
            torch.tensor(float(beta_initial_value), dtype=torch.float32, device=device)
        )
        self.logger.log({"message": f"MetaSimNPOUnlearner initialized with beta_initial_value: {self.beta_param.item():.4f}"})

        # 2. 再用已经存在的“车钥匙” self.beta_param 去启动“引擎” self.beta_optimizer
        self.beta_optimizer = optim.Adam([self.beta_param], lr=self.lr_outer)
        self.logger.log({"message": f"Initialized beta optimizer with lr: {self.lr_outer}"})



    def unlearn_method(self):
        """
        Main unlearning method. This serves as the entry point for the unlearning process.
        It calls the custom train loop implemented in this class.
        """
        self.train()
        # You can add logic here to save the final model or perform final evaluations
        logger.info("Unlearning process finished via unlearn_method.")


    def calculate_beta_gradient(self, model, forget_batch):
        """
        计算 beta 的精确梯度（当前支持 scalar beta，未来可扩展为 vector beta）
        ∇_β M = (2/β^2) * log(σ(s)) + (2ρ / (β|y|)) * (1 - σ(s)) + α * β
        """
        beta_val = self.beta_param  # scalar tensor with requires_grad = True

        model.eval()
        input_ids = forget_batch['input_ids']
        labels = forget_batch['labels']
        attention_mask = forget_batch['attention_mask']

        # 前向计算 logits
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        # 计算 log prob
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        valid_token_mask = (shift_labels != -100)

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
        masked_log_probs = token_log_probs.masked_fill(~valid_token_mask, 0.0)

        rho = masked_log_probs.sum(dim=1)  # batch_size
        y_lengths = valid_token_mask.sum(dim=1).float()
        y_lengths = torch.where(y_lengths == 0, torch.tensor(1.0, device=y_lengths.device), y_lengths)

        # --- Compute s and sigmoid(s) ---
        s = - (beta_val.view(-1) / (y_lengths + self.epsilon)) * rho - self.gamma_simnpo
        sigma = torch.sigmoid(s)
        log_sigma = F.logsigmoid(s)

        # Compute gradients
        grad_1 = (2 / (beta_val.pow(2) + self.epsilon)) * log_sigma
        grad_2 = (2 * rho / (beta_val * y_lengths + self.epsilon)) * (1 - sigma)
        grad_3 = self.beta_reg_alpha * beta_val

        total_grad = grad_1 + grad_2
        total_grad_mean = total_grad.mean() + grad_3  # 平均梯度 + 正则项

        return total_grad  # 返回 scalar 梯度张量


    def calculate_simnpo_loss(self, model, forget_batch, beta_val, gamma_val):
        """
        计算单一样本或批次的 SimNPO 遗忘损失 (L_SimNPO)。
        L_SimNPO = - (2/β) * log(sigmoid(- (β/|y|) * log_pi_theta(y|x) - γ))

        Args:
            model: 当前的模型 (θ)。
            forget_batch: 包含 input_ids, attention_mask, labels 的批次数据。
            beta_val: 当前的 β 值。
            gamma_val: 当前的 γ 值。

        Returns:
            torch.Tensor: 当前批次的平均 SimNPO 损失。
        """
        #print(f"DEBUG: Keys in forget_batch: {forget_batch.keys()}")
        # print(f"DEBUG: Full forget_batch: {forget_batch}") # 这会打印整个批次，可能很多


        input_ids = forget_batch['input_ids']
        attention_mask = forget_batch['attention_mask']
        labels = forget_batch['labels'] # 假设 labels 是目标序列 y


        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        log_probs = F.log_softmax(shift_logits, dim=-1)

        # Create a mask for valid tokens (not -100)
        valid_token_mask = (shift_labels != -100)

        # To get per-sample log_pi_theta(y|x) (rho_i), we sum the log probabilities of the actual sequence tokens.
        # This requires matching the original batch structure for y_lengths calculation.
        per_token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1) # (batch_size, seq_len-1)

        # Mask out padding tokens
        masked_log_probs = per_token_log_probs.masked_fill(~valid_token_mask, 0.0) # Set log_prob of padding to 0

        # Sum per-token log probs to get per-sample log_pi_theta(y|x)
        rho_per_sample = masked_log_probs.sum(dim=1) # (batch_size,) -- This is your ρ_i

        # y_lengths is already per-sample
        y_lengths = (shift_labels != -100).sum(dim=1).float()
        y_lengths = torch.where(y_lengths == 0, torch.tensor(1.0, device=y_lengths.device), y_lengths) # Avoid division by zero

        # 计算 s_i = - (β/|y|) * ρ_i - γ
        # y_lengths + self.epsilon for numerical stability
        s_i = -(beta_val / (y_lengths + self.epsilon)) * rho_per_sample - gamma_val

        # 计算 log(sigmoid(s_i))
        log_sigma_s_i = F.logsigmoid(s_i)

        # 计算 L_SimNPO = - (2/β) * log(σ(s_i))
        # 确保 β 的分母不是零，并处理其符号（尽管通常 β 假定为正）
        beta_denom = beta_val + self.epsilon # if beta_val < 0 else beta_val + self.epsilon # β通常是正的，简化处理
        simnpo_loss_per_sample = - (2 / (beta_denom)) * log_sigma_s_i

        return simnpo_loss_per_sample.mean() # 返回批次平均损失

    def calculate_retain_loss(self, model, batch):

        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']

        # ==== START OF DEBUG (确保这些行没有被注释掉，并且你的 logger 能够打印 info 级别) ====
        # if self.logger:
        #     self.logger.log({
        #         #"level": "DEBUG",
        #         #"message": f"DEBUG (retain_loss before model): input_ids shape: {input_ids.shape}",
        #         #"shape_info": str(input_ids.shape),
        #         "source": "MetaSimNPOUnlearner.calculate_retain_loss"
        #     })
        #     self.logger.log({
        #         "level": "DEBUG",
        #         "message": f"DEBUG (retain_loss before model): labels shape: {labels.shape}",
        #         "shape_info": str(labels.shape),
        #         "source": "MetaSimNPOUnlearner.calculate_retain_loss"
        #     })

            # # 这里原本是 "Full forget_batch content."，但函数是 calculate_retain_loss，所以应该改为 retain_batch
            # self.logger.log({
            #     "level": "DEBUG",
            #     "message": "DEBUG: Full retain_batch content.",
            #     "batch_keys": list(batch.keys()), # 使用传入的 batch 参数
            #     "input_ids_preview": str(batch["input_ids"][:1, :50]),
            #     "labels_preview": str(batch["labels"][:batch["labels"].numel()]) if batch["labels"].dim() > 0 else str(batch["labels"]), # 打印所有元素，或者如果是一维就直接打印
            #     "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            # })
            #
            # # 打印第一个样本的 input_ids 和 labels
            # self.logger.log({
            #     "level": "INFO", # 这里用 INFO
            #     "message": f"DEBUG (retain_loss before model): input_ids sample (first 20 of first batch): {input_ids[0, :20]}",
            #     "input_ids_sample": input_ids[0, :20].tolist(), # 转换为列表，方便 JSON 序列化
            #     "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            # })
            # self.logger.log({
            #     "level": "INFO", # 这里用 INFO
            #     "message": f"DEBUG (retain_loss before model): labels sample (first 20 of first batch): {labels.flatten()[:20]}",
            #     "labels_sample": labels.flatten()[:20].tolist() if labels.numel() > 0 else [],
            #     "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            # })
            #
            # # 检查 labels 中有多少个非 -100 的有效值
            # num_non_negative_100_labels = (labels != -100).sum().item()
            # self.logger.log({
            #     "level": "INFO", # 这里用 INFO
            #     "message": f"DEBUG (retain_loss before model): Number of non--100 labels: {num_non_negative_100_labels}",
            #     "count": num_non_negative_100_labels,
            #     "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            # })
            #
            # if num_non_negative_100_labels == 0:
            #     self.logger.log({
            #         "level": "WARNING",
            #         "message": "WARNING (calculate_retain_loss): All labels in the current retain batch are -100. This will result in a loss of 0 or an error. Attempting to use input_ids as labels for this batch.",
            #         "source": "MetaSimNPOUnlearner.calculate_retain_loss",
            #         "action": "labels_replaced_with_input_ids"
            #     })
            #     labels = input_ids.clone()
            #     self.logger.log({
            #         "level": "INFO", # 这里用 INFO
            #         "message": f"DEBUG (retain_loss after fix): new labels shape: {labels.shape}",
            #         "new_labels_shape": str(labels.shape),
            #         "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            #     })
            #     self.logger.log({
            #         "level": "INFO", # 这里用 INFO
            #         # 修改 message 字段，使用 .flatten() 安全地获取前20个元素
            #         "message": f"DEBUG (retain_loss after fix): new labels sample (first 20 of first batch): {labels.flatten()[:20]}",
            #         # 修改 new_labels_sample 字段，使用 .flatten() 安全地获取前20个元素，并转换为列表
            #         "new_labels_sample": labels.flatten()[:20].tolist() if labels.numel() > 0 else [],
            #         "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            #     })
            #     num_non_negative_100_labels_after_fix = (labels != -100).sum().item()
            #     self.logger.log({
            #         "level": "INFO", # 这里用 INFO
            #         "message": f"DEBUG (retain_loss after fix): Number of non--100 labels (after fix): {num_non_negative_100_labels_after_fix}",
            #         "count_after_fix": num_non_negative_100_labels_after_fix,
            #         "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            #     })
            #
            #     if num_non_negative_100_labels_after_fix == 0:
            #         self.logger.log({
            #             "level": "ERROR",
            #             "message": "CRITICAL ERROR: Even after replacing labels with input_ids, there are no effective labels (all are -100 or padding). Check your data preparation!",
            #             "source": "MetaSimNPOUnlearner.calculate_retain_loss",
            #             "status": "critical_error_no_effective_labels"
            #         })
            #         return torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        # ==== END OF DEBUG ====
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        import logging

        if outputs.loss is None:
            # if self.logger:
            #     self.logger.log({
            #         "level": "ERROR",
            #         "message": "ERROR: Model returned None for loss in calculate_retain_loss. This might indicate an issue with how labels are passed or processed internally.",
            #         "source": "MetaSimNPOUnlearner.calculate_retain_loss",
            #         "status": "model_loss_is_None"
            #     })
            # else:
            #     print("ERROR: Model returned None for loss in calculate_retain_loss. This might indicate an issue with how labels are passed or processed internally.")
            return torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        loss = outputs.loss

        if torch.isnan(loss) or torch.isinf(loss):
            # if self.logger:
            #     self.logger.log({
            #         "level": "WARNING",
            #         "message": f"WARNING (calculate_retain_loss): Final loss is NaN or Inf. Current loss: {loss.item()}. Returning 0.0.",
            #         "source": "MetaSimNPOUnlearner.calculate_retain_loss",
            #         "current_loss_value": loss.item()
            #     })
            # else:
            #     print(f"WARNING (calculate_retain_loss): Final loss is NaN or Inf. Current loss: {loss.item()}. Returning 0.0.")
            return torch.tensor(0.0, device=loss.device, requires_grad=True)

        return loss


    # 请用这个完整函数替换掉 meta_simnpo.py 中的旧 train 函数
    def train(self, *args, **kwargs):
        # 【记录点 1】在函数开始时，初始化 history 字典
        history = {"inner_loss": [], "beta": []}

        # =============================================================
        # === 阶段一: 交替优化，寻找最优 beta (beta_opt) ============
        # =============================================================
        self.logger.log({"message": "--- Starting Phase 1: Searching for optimal beta ---"})

        forget_dataloader, retain_dataloader = self.train_dataloader, self.eval_dataloader
        forget_iter_inner, retain_iter_inner = iter(forget_dataloader), iter(retain_dataloader)
        forget_iter_outer = iter(forget_dataloader)

        initial_model_state_dict = { name: param.cpu().clone() for name, param in self.model.named_parameters() if param.requires_grad }
        progress_bar = tqdm(range(self.outer_loop_steps), desc="Phase 1: Beta Search", disable=not self.accelerator.is_main_process)

        last_inner_loss = torch.tensor(0.0) # 用于记录

        for outer_iter in progress_bar:
            self.accelerator.unwrap_model(self.model).load_state_dict(initial_model_state_dict, strict=False)
            self.model.train()

            # --- Inner Loop: 使用 SignSGD 优化 theta ---
            for inner_step in range(self.inner_loop_steps):
                try:
                    nested_batch = next(forget_iter_inner)
                    forget_tensors = nested_batch['forget']
                    forget_batch = {'input_ids': forget_tensors[0], 'attention_mask': forget_tensors[1], 'labels': forget_tensors[0].clone()}
                    retain_batch = next(retain_iter_inner)
                    if 'labels' not in retain_batch: retain_batch['labels'] = retain_batch['input_ids'].clone()
                except StopIteration:
                    forget_iter_inner, retain_iter_inner = iter(forget_dataloader), iter(retain_dataloader)
                    continue

                inner_loss = self.calculate_simnpo_loss(self.model, forget_batch, self.beta_param, self.gamma_simnpo) + \
                             self.lambda_unlearn_loss * self.calculate_retain_loss(self.model, retain_batch)

                self.accelerator.backward(inner_loss)
                with torch.no_grad():
                    for param in self.model.parameters():
                        if param.requires_grad and param.grad is not None:
                            param.add_(-self.lr_inner * torch.sign(param.grad))
                self.optimizer.zero_grad()
                last_inner_loss = inner_loss.detach() # 记录最后一次的inner_loss

            # --- Outer Loop: 使用精确梯度更新 beta ---
            theta_star_state_dict = { name: param.cpu().clone() for name, param in self.model.named_parameters() if param.requires_grad }
            self.accelerator.unwrap_model(self.model).load_state_dict(theta_star_state_dict, strict=False)
            self.model.eval()

            try:
                nested_forget_outer = next(forget_iter_outer)
                forget_batch_outer_tensors = nested_forget_outer['forget']
                forget_batch_outer = {'input_ids': forget_batch_outer_tensors[0], 'attention_mask': forget_batch_outer_tensors[1], 'labels': forget_batch_outer_tensors[0].clone()}
            except StopIteration:
                forget_iter_outer = iter(forget_dataloader)
                continue

            self.beta_optimizer.zero_grad()
            beta_grad = self.calculate_beta_gradient(self.model, forget_batch_outer)
            self.beta_param.grad = beta_grad.squeeze()
            self.beta_optimizer.step()

            if self.accelerator.is_main_process:
                progress_bar.set_postfix({"beta": f"{self.beta_param.item():.4f}", "loss": f"{last_inner_loss.item():.4f}"})

            # 【记录点 2】在外循环的末尾，记录 beta 和 loss 的值
            history["beta"].append(self.beta_param.item())
            history["inner_loss"].append(last_inner_loss.item())

        beta_opt = self.beta_param
        self.logger.log({"message": f"--- Phase 1 Finished. Optimal beta found: {beta_opt.item()} ---"})

        # =======================================================================
        # === 阶段二: 使用最优 beta_opt, 并用 SGD 进行最终的遗忘训练 =========
        # =======================================================================
        self.logger.log({"message": "--- Starting Phase 2: Final unlearning with optimal beta and SGD ---"})

        self.accelerator.unwrap_model(self.model).load_state_dict(initial_model_state_dict, strict=False)
        self.model.train()

        final_optimizer = optim.SGD(self.model.parameters(), lr=self.lr_final_sgd)
        final_optimizer = self.accelerator.prepare(final_optimizer)

        final_progress_bar = tqdm(range(self.final_train_steps), desc="Phase 2: Final MU (SGD)", disable=not self.accelerator.is_main_process)
        forget_iter_final, retain_iter_final = iter(forget_dataloader), iter(retain_dataloader)

        last_loss = torch.tensor(0.0)
        for j in final_progress_bar:
            try:
                nested_batch_final = next(forget_iter_final)
                forget_batch_final_tensors = nested_batch_final['forget']
                forget_batch_final = {'input_ids': forget_batch_final_tensors[0], 'attention_mask': forget_batch_final_tensors[1], 'labels': forget_batch_final_tensors[0].clone()}
                retain_batch_final = next(retain_iter_final)
                if 'labels' not in retain_batch_final: retain_batch_final['labels'] = retain_batch_final['input_ids'].clone()
            except StopIteration:
                forget_iter_final, retain_iter_final = iter(forget_dataloader), iter(retain_dataloader)
                continue

            final_loss = self.calculate_simnpo_loss(self.model, forget_batch_final, beta_opt, self.gamma_simnpo) + \
                         self.lambda_unlearn_loss * self.calculate_retain_loss(self.model, retain_batch_final)

            self.accelerator.backward(final_loss)
            final_optimizer.step()
            final_optimizer.zero_grad()

            last_loss = final_loss.detach()
            final_progress_bar.set_postfix({"loss": f"{last_loss.item():.4f}"})

        self.logger.log({"message": "--- Phase 2 Finished. Final model is ready. ---"})

        # 【记录点 3】在函数返回前，保存 history 字典到文件
        if self.accelerator.is_main_process:
            # 确保 json 和 os 已导入
            import json
            import os
            main_output_dir = self.logger.get_root()
            history_file_path = os.path.join(main_output_dir, "training_history.json")

            with open(history_file_path, "w") as f:
                json.dump(history, f, indent=4)
            self.logger.log({"message": f"--- Training history saved to {history_file_path} ---"})

        self.accelerator.wait_for_everyone()

        return {"loss": last_loss.item()}