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
                 train_dataset=None,  
                 eval_dataset=None,   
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


        if beta_initial_value is None:
            self.logger.warning("beta_initial_value is None, using default 1.0.")
            beta_initial_value = 1.0


        device = self.accelerator.device
        self.beta_param = torch.nn.Parameter(
            torch.tensor(float(beta_initial_value), dtype=torch.float32, device=device)
        )
        self.logger.log({"message": f"MetaSimNPOUnlearner initialized with beta_initial_value: {self.beta_param.item():.4f}"})


        self.beta_optimizer = optim.Adam([self.beta_param], lr=self.lr_outer)
        self.logger.log({"message": f"Initialized beta optimizer with lr: {self.lr_outer}"})



    def unlearn_method(self):
        """
        Main unlearning method. This serves as the entry point for the unlearning process.
        It calls the custom train loop implemented in this class.
        """
        self.train()

        logger.info("Unlearning process finished via unlearn_method.")


    def calculate_beta_gradient(self, model, forget_batch):
        """
        ∇_β M = (2/β^2) * log(σ(s)) + (2ρ / (β|y|)) * (1 - σ(s)) + α * β
        """
        beta_val = self.beta_param  # scalar tensor with requires_grad = True

        model.eval()
        input_ids = forget_batch['input_ids']
        labels = forget_batch['labels']
        attention_mask = forget_batch['attention_mask']

        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

    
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
        total_grad_mean = total_grad.mean() + grad_3  

        return total_grad  


    def calculate_simnpo_loss(self, model, forget_batch, beta_val, gamma_val):
        """
        L_SimNPO = - (2/β) * log(sigmoid(- (β/|y|) * log_pi_theta(y|x) - γ))
        """
        #print(f"DEBUG: Keys in forget_batch: {forget_batch.keys()}")
        # print(f"DEBUG: Full forget_batch: {forget_batch}") # 这会打印整个批次，可能很多


        input_ids = forget_batch['input_ids']
        attention_mask = forget_batch['attention_mask']
        labels = forget_batch['labels'] 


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


        # y_lengths + self.epsilon for numerical stability
        s_i = -(beta_val / (y_lengths + self.epsilon)) * rho_per_sample - gamma_val


        log_sigma_s_i = F.logsigmoid(s_i)

        beta_denom = beta_val + self.epsilon # if beta_val < 0 else beta_val + self.epsilon 
        simnpo_loss_per_sample = - (2 / (beta_denom)) * log_sigma_s_i

        return simnpo_loss_per_sample.mean() 

    def calculate_retain_loss(self, model, batch):

        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']

        # ==== START OF DEBUG 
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

         
            # self.logger.log({
            #     "level": "DEBUG",
            #     "message": "DEBUG: Full retain_batch content.",
            #     "batch_keys": list(batch.keys()), 
            #     "input_ids_preview": str(batch["input_ids"][:1, :50]),
            #     "labels_preview": str(batch["labels"][:batch["labels"].numel()]) if batch["labels"].dim() > 0 else str(batch["labels"]), 
            #     "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            # })
            #
       
            # self.logger.log({
            #     "level": "INFO",
            #     "message": f"DEBUG (retain_loss before model): input_ids sample (first 20 of first batch): {input_ids[0, :20]}",
            #     "input_ids_sample": input_ids[0, :20].tolist(), 
            #     "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            # })
            # self.logger.log({
            #     "level": "INFO",
            #     "message": f"DEBUG (retain_loss before model): labels sample (first 20 of first batch): {labels.flatten()[:20]}",
            #     "labels_sample": labels.flatten()[:20].tolist() if labels.numel() > 0 else [],
            #     "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            # })
            #

            # num_non_negative_100_labels = (labels != -100).sum().item()
            # self.logger.log({
            #     "level": "INFO", 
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
            #         "level": "INFO", 
            #         "message": f"DEBUG (retain_loss after fix): new labels shape: {labels.shape}",
            #         "new_labels_shape": str(labels.shape),
            #         "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            #     })
            #     self.logger.log({
            #         "level": "INFO", 
            #       
            #         "message": f"DEBUG (retain_loss after fix): new labels sample (first 20 of first batch): {labels.flatten()[:20]}",
            #       
            #         "new_labels_sample": labels.flatten()[:20].tolist() if labels.numel() > 0 else [],
            #         "source": "MetaSimNPOUnlearner.calculate_retain_loss"
            #     })
            #     num_non_negative_100_labels_after_fix = (labels != -100).sum().item()
            #     self.logger.log({
            #         "level": "INFO", 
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


    def train(self, *args, **kwargs):

        history = {"inner_loss": [], "beta": []}

        # =============================================================
        # === Phase 1: Alternating optimization to find the optimal beta (beta_opt) ============
        # =============================================================
        self.logger.log({"message": "--- Starting Phase 1: Searching for optimal beta ---"})

        forget_dataloader, retain_dataloader = self.train_dataloader, self.eval_dataloader
        forget_iter_inner, retain_iter_inner = iter(forget_dataloader), iter(retain_dataloader)
        forget_iter_outer = iter(forget_dataloader)

        initial_model_state_dict = { name: param.cpu().clone() for name, param in self.model.named_parameters() if param.requires_grad }
        progress_bar = tqdm(range(self.outer_loop_steps), desc="Phase 1: Beta Search", disable=not self.accelerator.is_main_process)

        last_inner_loss = torch.tensor(0.0) 

        for outer_iter in progress_bar:
            self.accelerator.unwrap_model(self.model).load_state_dict(initial_model_state_dict, strict=False)
            self.model.train()

            # --- Inner Loop: Optimize theta using SignSGD ---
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
                last_inner_loss = inner_loss.detach() 

            # --- Outer Loop: Update beta using exact gradients ---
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

            # 【Record point 2】At the end of the outer loop, record the values of beta and loss
            history["beta"].append(self.beta_param.item())
            history["inner_loss"].append(last_inner_loss.item())

        beta_opt = self.beta_param
        self.logger.log({"message": f"--- Phase 1 Finished. Optimal beta found: {beta_opt.item()} ---"})

        # =======================================================================
        # === Stage 2: Use optimal beta_opt and perform final forget training with SGD =========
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

        # 【Note 3】Save the history dictionary to a file before the function returns
        if self.accelerator.is_main_process:
            
            import json
            import os
            main_output_dir = self.logger.get_root()
            history_file_path = os.path.join(main_output_dir, "training_history.json")

            with open(history_file_path, "w") as f:
                json.dump(history, f, indent=4)
            self.logger.log({"message": f"--- Training history saved to {history_file_path} ---"})

        self.accelerator.wait_for_everyone()

        return {"loss": last_loss.item()}
