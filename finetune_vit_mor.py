# finetune_vit_mor.py - Comprehensive Fine-tuning Script for ViT-MoR
# Following the existing codebase structure and integrating with MoRVisionTrainer

import os
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from paths import SAVE_DIR, PROJECT_ROOT, HF_CACHE_DIR; os.environ["HF_HOME"] = HF_CACHE_DIR

import string
import warnings
import random
from pathlib import Path
from typing import Dict, Optional, Tuple
from sklearn.metrics import accuracy_score

import hydra
import torch
import torch.nn as nn
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from copy import deepcopy
from transformers import TrainingArguments, Trainer
from accelerate import Accelerator

# Core imports following pretrain.py structure
from model.util import load_model_from_config
from util.config import preprocess_config
from util.vision_trainer import MoRVisionTrainer
from util.callback import FixedStoppingCallback, EvalCallback, PeftSaveCallback, DatasetSaveCallback, ScalingLawsSaveCallback
from util.misc import print_trainable_parameters, get_latest_checkpoint_path, print_rank_zero, get_launcher_type

# Vision-specific imports
from vision_dataset.load_dataset import load_vision_dataset_from_config
from model.mor_model.modeling_vit import MoRViTForImageClassification

# Fine-tuning specific imports
from vision_dataset.finetune_dataset import load_finetune_dataset_from_config

print_rank_zero()


class MoRViTFineTuner:
    """
    Comprehensive fine-tuning manager for ViT-MoR models
    Handles loading pretrained checkpoints and fine-tuning on downstream tasks
    """
    
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.model = None
        self.train_dataset = None
        self.eval_dataset = None
        self.trainer = None
        
    def load_pretrained_checkpoint(self) -> nn.Module:
        """
        Load pretrained ViT-MoR checkpoint following eval_fewshot.py methodology
        """
        print("="*60)
        print("LOADING PRETRAINED ViT-MoR CHECKPOINT FOR FINE-TUNING")
        print("="*60)
        
        checkpoint_path = self.cfg.pretrained_checkpoint_path
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        print(f"Loading from checkpoint: {checkpoint_path}")
        
        # Load model from config first (following pretrain.py structure)
        model = load_model_from_config(self.cfg)
        
        # Apply MoR transformations if enabled (following pretrain.py)
        if "mor" in self.cfg and self.cfg.mor.get("enable"):
            if self.cfg.mor.type == "expert":
                model.transform_layer_to_mor_expert(self.cfg)
            elif self.cfg.mor.type == "token":
                model.transform_layer_to_mor_token(self.cfg)
            else:
                raise ValueError(f"Unknown MoR type {self.cfg.mor.type}.")
        
        # Load checkpoint weights
        try:
            # Try pytorch_model.bin first
            state_dict_path = os.path.join(checkpoint_path, "pytorch_model.bin")
            if os.path.exists(state_dict_path):
                print(f"Loading state dict from: {state_dict_path}")
                state_dict = torch.load(state_dict_path, map_location='cpu')
            else:
                # Try safetensors format
                from safetensors.torch import load_file
                state_dict_path = os.path.join(checkpoint_path, "model.safetensors")
                print(f"Loading state dict from: {state_dict_path}")
                state_dict = load_file(state_dict_path)
            
            # Handle potential key mismatches for fine-tuning
            model_state_dict = model.state_dict()
            
            # Filter out classifier head if num_labels changed
            if self.cfg.num_labels != state_dict.get('classifier.weight', torch.empty(0)).shape[0]:
                print(f"Classifier head mismatch: {self.cfg.num_labels} vs {state_dict.get('classifier.weight', torch.empty(0)).shape[0]}")
                print("Removing classifier weights from checkpoint for fine-tuning")
                state_dict = {k: v for k, v in state_dict.items() 
                             if not k.startswith('classifier.')}
            
            # Load weights with strict=False to allow classifier mismatch
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            
            print(f"Checkpoint loaded:")
            print(f"  Missing keys: {len(missing_keys)}")
            print(f"  Unexpected keys: {len(unexpected_keys)}")
            
            if missing_keys:
                print(f"  Missing keys (first 5): {missing_keys[:5]}")
            if unexpected_keys:
                print(f"  Unexpected keys (first 5): {unexpected_keys[:5]}")
                
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            raise
        
        print("✅ Pretrained checkpoint loaded successfully!")
        return model
    
    def freeze_backbone_layers(self, model: nn.Module, freeze_strategy: str = "partial"):
        """
        Freeze backbone layers based on strategy
        """
        print(f"Applying freezing strategy: {freeze_strategy}")
        
        if freeze_strategy == "none":
            # Don't freeze anything
            for param in model.parameters():
                param.requires_grad = True
            print("  No layers frozen - full fine-tuning")
            
        elif freeze_strategy == "embeddings":
            # Freeze only patch embeddings
            for name, param in model.named_parameters():
                if "embeddings" in name:
                    param.requires_grad = False
            print("  Patch embeddings frozen")
            
        elif freeze_strategy == "partial":
            # Freeze first few layers, keep later layers trainable
            freeze_layers = self.cfg.finetune.get("freeze_layers", 6)
            for name, param in model.named_parameters():
                if "encoder.layer" in name:
                    layer_num = int(name.split("encoder.layer.")[1].split(".")[0])
                    if layer_num < freeze_layers:
                        param.requires_grad = False
            print(f"  First {freeze_layers} encoder layers frozen")
            
        elif freeze_strategy == "backbone":
            # Freeze everything except classifier
            for name, param in model.named_parameters():
                if not name.startswith("classifier"):
                    param.requires_grad = False
            print("  Entire backbone frozen, only classifier trainable")
            
        elif freeze_strategy == "mor_only":
            # Freeze backbone, only train MoR components
            for name, param in model.named_parameters():
                if any(mor_component in name for mor_component in 
                      ["mor_router", "mlp_router", "router_bias"]):
                    param.requires_grad = True
                elif not name.startswith("classifier"):
                    param.requires_grad = False
            print("  Only MoR routers and classifier trainable")
        
        else:
            raise ValueError(f"Unknown freeze strategy: {freeze_strategy}")
    
    def setup_fine_tuning(self):
        """
        Setup complete fine-tuning pipeline
        """
        print("="*60)
        print("SETTING UP ViT-MoR FINE-TUNING PIPELINE")
        print("="*60)
        
        # 1. Load datasets
        print("📁 Loading fine-tuning datasets...")
        self.train_dataset, self.eval_dataset = load_finetune_dataset_from_config(self.cfg)
        
        # 2. Load pretrained model
        print("🏗️ Loading pretrained model...")
        self.model = self.load_pretrained_checkpoint()
        
        # 3. Apply freezing strategy
        if hasattr(self.cfg, 'finetune') and self.cfg.finetune.get('freeze_strategy'):
            self.freeze_backbone_layers(self.model, self.cfg.finetune.freeze_strategy)
        
        # 4. Print trainable parameters
        print_trainable_parameters(self.model)
        
        # 5. Setup training arguments
        self.setup_training_arguments()
        
        # 6. Setup trainer
        self.setup_trainer()
        
    def setup_training_arguments(self):
        """
        Setup training arguments for fine-tuning
        """
        launcher_type = get_launcher_type()
        
        # Configure reporting
        report_to = []
        if self.cfg.wandb:
            report_to.append("wandb")
        if self.cfg.tensorboard:
            report_to.append("tensorboard")
        
        # Create output directory
        output_dir = os.path.join(SAVE_DIR, "finetune", self.cfg.output_dir)
        
        self.train_args = TrainingArguments(
            # Learning rate and optimization
            lr_scheduler_type=self.cfg.get("lr_scheduler_type", "cosine_with_min_lr"),
            lr_scheduler_kwargs=dict(self.cfg.get("lr_scheduler_kwargs", {"min_lr_rate": 0.1})),
            learning_rate=self.cfg.learning_rate,
            adam_beta1=self.cfg.adam_beta1,
            adam_beta2=self.cfg.adam_beta2,
            weight_decay=self.cfg.weight_decay,
            
            # Batch size and training
            per_device_train_batch_size=self.cfg.per_device_train_batch_size,
            per_device_eval_batch_size=self.cfg.get("per_device_eval_batch_size", self.cfg.per_device_train_batch_size),
            gradient_accumulation_steps=self.cfg.gradient_accumulation_steps,
            
            # Training schedule
            num_train_epochs=self.cfg.get("num_train_epochs", None),
            max_steps=self.cfg.get("num_train_steps", None),
            warmup_steps=self.cfg.num_warmup_steps,
            
            # Saving and logging
            output_dir=output_dir,
            logging_steps=self.cfg.logging_steps,
            save_steps=self.cfg.save_steps,
            save_total_limit=self.cfg.save_total_limit,
            save_safetensors=True if launcher_type == "accelerate" else False,
            
            # Evaluation
            eval_strategy="steps" if self.eval_dataset is not None else "no",
            eval_steps=self.cfg.get("eval_steps", self.cfg.save_steps),
            
            # Model saving strategy
            load_best_model_at_end=self.cfg.get("load_best_model_at_end", True),
            metric_for_best_model=self.cfg.get("metric_for_best_model", "eval_accuracy"),
            greater_is_better=self.cfg.get("greater_is_better", True),
            
            # Hardware settings
            gradient_checkpointing=self.cfg.gradient_checkpointing,
            max_grad_norm=self.cfg.max_grad_norm,
            dataloader_num_workers=self.cfg.dataloader_num_workers,
            bf16=self.cfg.precision == "bf16",
            fp16=self.cfg.precision == "fp16",
            
            # Miscellaneous
            overwrite_output_dir=True,
            report_to=report_to,
            run_name=self.cfg.get("wandb_run_name", f"finetune_{self.cfg.name}"),
            logging_dir=self.cfg.get("tensorboard_dir"),
            deepspeed=self.cfg.deepspeed if launcher_type == "deepspeed" else None,
            log_on_each_node=False,
            
            # Fine-tuning specific
            seed=self.cfg.get("seed", 42),
        )
        
        print(f"Training arguments configured:")
        print(f"  Output dir: {output_dir}")
        print(f"  Learning rate: {self.cfg.learning_rate}")
        print(f"  Batch size: {self.cfg.per_device_train_batch_size}")
        if self.cfg.get("num_train_epochs"):
            print(f"  Epochs: {self.cfg.num_train_epochs}")
        if self.cfg.get("num_train_steps"):
            print(f"  Steps: {self.cfg.num_train_steps}")

    
    
    def setup_trainer(self):
        """
        Setup MoRVisionTrainer for fine-tuning
        """
        # Setup callbacks following pretrain.py structure
        callbacks = []
        fixed_save_steps = self.cfg.fixed_save_steps if ("fixed_save_steps" in self.cfg and self.cfg.fixed_save_steps) else None
        
        # Stopping callback
        if self.cfg.get("stop_steps") is not None:
            callbacks.append(FixedStoppingCallback(self.cfg.stop_steps))
        
        # Save callbacks
        if self.cfg.relaxation.get("enable") and self.cfg.relaxation.method in ["lora", "dora", "adaption_prompt"]:
            callbacks.append(PeftSaveCallback(self.cfg.save_steps, fixed_save_steps=fixed_save_steps))
        
        if fixed_save_steps is not None:
            callbacks.append(ScalingLawsSaveCallback(fixed_save_steps))
        
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = logits.argmax(axis=1)
            return {"eval_accuracy": accuracy_score(labels, preds)}
        
        # Create trainer
        self.trainer = MoRVisionTrainer(
            model=self.model,
            args=self.train_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            cfg=self.cfg,
        )
        
        # Model compilation if enabled
        if self.cfg.get("model_compilation", {}).get("enable", False):
            print("🔧 Compiling model...")
            compile_mode = self.cfg.model_compilation.get("mode", "default")
            compile_dynamic = self.cfg.model_compilation.get("dynamic", False)
            self.model = torch.compile(self.model, mode=compile_mode, dynamic=compile_dynamic)
        
        print("✅ Trainer setup completed!")
    
    def run_fine_tuning(self):
        """
        Execute fine-tuning process
        """
        print("="*60)
        print("STARTING ViT-MoR FINE-TUNING")
        print("="*60)
        
        if self.trainer is None:
            raise RuntimeError("Trainer not setup. Call setup_fine_tuning() first.")
        
        # Start training
        train_result = self.trainer.train(
            resume_from_checkpoint=self.cfg.get("resume_from_checkpoint", None)
        )
        
        # Log and save results
        metrics = train_result.metrics
        self.trainer.log_metrics("finetune", metrics)
        self.trainer.save_metrics("finetune", metrics)
        self.trainer.save_state()
        self.trainer.save_model()
        
        # Handle relaxation models
        if self.cfg.relaxation.get("enable"):
            self.trainer.model.base_model.model.save_pretrained(
                self.train_args.output_dir, safe_serialization=False
            )
        
        print("✅ Fine-tuning completed successfully!")
        
        # Run final evaluation if eval dataset exists
        if self.eval_dataset is not None:
            print("\n🔍 Running final evaluation...")
            eval_result = self.trainer.evaluate()
            print(f"Final evaluation results: {eval_result}")
        
        return train_result


def setup_wandb(cfg: DictConfig):
    """Setup W&B logging following pretrain.py structure"""
    if cfg.wandb and cfg.get("wandb_run_id") is None:
        characters = string.ascii_letters + string.digits
        wandb_run_id = "".join(random.choices(characters, k=8))
        raise KeyError(f"wandb_run_id is not set. Please set wandb_run_id as {wandb_run_id} in the config file and run again.")
    
    if cfg.get("wandb"):
        os.environ["WANDB_ENTITY"] = cfg.wandb_entity
        os.environ["WANDB_PROJECT"] = cfg.wandb_project
        if cfg.get("wandb_watch") is not None:
            os.environ["WANDB_WATCH"] = cfg.get("wandb_watch")
        os.environ["WANDB_RESUME"] = "allow"
        os.environ["WANDB_RUN_ID"] = cfg.wandb_run_id
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if "WANDB_MODE" not in os.environ:
            os.environ["WANDB_MODE"] = cfg.get("WANDB_MODE", "online")
        if os.environ["WANDB_MODE"] == "offline":
            os.environ["WANDB_DIR"] = PROJECT_ROOT
            os.environ["WANDB_SAVE_CODE"] = "false"
            os.environ["WANDB_LOG_MODEL"] = "false"


@hydra.main(config_path="conf/finetune", config_name="cifar10_vit_mor_finetune")
def main(cfg: DictConfig):
    """
    Main fine-tuning function following pretrain.py structure
    """
    # Preprocess config
    cfg = preprocess_config(cfg)
    
    # Setup W&B
    setup_wandb(cfg)
    
    # Validate configuration
    if cfg.model != "vit_mor":
        raise ValueError(f"This script is for ViT-MoR fine-tuning. Got model: {cfg.model}")
    
    if not hasattr(cfg, 'pretrained_checkpoint_path'):
        raise ValueError("pretrained_checkpoint_path must be specified for fine-tuning")
    
    print(f"🚀 Starting ViT-MoR Fine-tuning")
    print(f"Dataset: {cfg.dataset}")
    print(f"Pretrained checkpoint: {cfg.pretrained_checkpoint_path}")
    print(f"Output directory: {cfg.output_dir}")
    
    # Initialize fine-tuner
    fine_tuner = MoRViTFineTuner(cfg)
    
    # Setup and run fine-tuning
    fine_tuner.setup_fine_tuning()
    train_result = fine_tuner.run_fine_tuning()
    
    print("🎉 Fine-tuning pipeline completed successfully!")


if __name__ == "__main__":
    main()