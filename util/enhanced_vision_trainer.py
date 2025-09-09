# Modified MoRVisionTrainer with integrated validation

import torch
from typing import Dict, Optional, Any, List, Union
from torch.utils.data import DataLoader
from transformers.trainer_utils import EvalPrediction, PredictionOutput
from util.trainer_pt import MoRTrainer
from omegaconf import DictConfig
import os

class MoRVisionTrainerWithValidation(MoRTrainer):
    """Enhanced Vision-specific trainer for MoR-ViT with integrated validation"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
    def get_dtype_from_precision(self, precision_str):
        """Convert precision string to torch dtype"""
        precision_map = {
            'fp32': torch.float32,
            'float32': torch.float32,
            'fp16': torch.float16,
            'float16': torch.float16,
            'half': torch.float16,
            'bf16': torch.bfloat16,
            'bfloat16': torch.bfloat16,
        }
        return precision_map.get(precision_str.lower(), torch.float32)
    
    def ensure_dtype_consistency(self, model, target_dtype):
        """Ensure all model parameters have the same dtype"""
        return model.to(dtype=target_dtype)
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Determine batch size
        if num_items_in_batch is None:
            num_items_in_batch = inputs["pixel_values"].size(0)

        # Forward pass
        outputs = model(
            pixel_values=inputs["pixel_values"],
            num_items_in_batch=num_items_in_batch,
            labels=inputs["labels"]
        )

        # Main classification loss
        loss = outputs.loss if outputs.loss is not None else torch.tensor(0.0, device=outputs.logits.device)

        # Routing losses (fill zeros if None)
        sl = outputs.sampling_loss if outputs.sampling_loss is not None else torch.tensor(0.0, device=loss.device)
        sa = outputs.sampling_acc if outputs.sampling_acc is not None else torch.tensor(0.0, device=loss.device)
        sta = outputs.sampling_topk_acc if outputs.sampling_topk_acc is not None else torch.tensor(0.0, device=loss.device)
        uni = outputs.uniformity if outputs.uniformity is not None else torch.tensor(0.0, device=loss.device)
        dead= outputs.dead_token_seq if outputs.dead_token_seq is not None else torch.tensor(0.0, device=loss.device)
        bl = outputs.balancing_loss if outputs.balancing_loss is not None else torch.tensor(0.0, device=loss.device)
        br = outputs.balancing_ratio if outputs.balancing_ratio is not None else torch.tensor(0.0, device=loss.device)
        rz = outputs.router_z_loss if outputs.router_z_loss is not None else torch.tensor(0.0, device=loss.device)

        # Combine main loss with weighted routing losses
        if self.cfg.mor.get('enable'):
            if self.cfg.mor.type == "expert": #using balancing loss instead of sampling loss
                loss = loss + self.cfg.mor.expert.coeff * sl + (self.cfg.mor.z_coeff * rz if self.cfg.mor.z_loss else 0)
            else:
                loss = loss + self.cfg.mor.token.coeff * bl + (self.cfg.mor.z_coeff * rz if self.cfg.mor.z_loss else 0)

        # Return the full tuple for Trainer
        out = (loss, sl, sa, sta, uni, dead, bl, br, rz)
        return (out, outputs) if return_outputs else out
    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """
        Enhanced prediction step for vision tasks with proper dtype handling
        """
        # Ensure we have the right input format
        if "pixel_values" not in inputs:
            raise ValueError("Vision trainer expects 'pixel_values' in inputs")
        
        # Get target dtype from config
        target_dtype = self.get_dtype_from_precision(self.cfg.get('precision', 'fp32'))
        
        # Ensure model has correct dtype
        model = self.ensure_dtype_consistency(model, target_dtype)
        
        # Convert inputs to correct dtype
        inputs = self._prepare_inputs(inputs)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=target_dtype)
        
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
    
    def evaluate(
        self,
        eval_dataset: Optional[torch.utils.data.Dataset] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
        max_eval_samples: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Enhanced evaluation method for MoR-ViT with comprehensive metrics
        """
        
        # Use provided dataset or default
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        
        if eval_dataset is None:
            self._memory_tracker.start()
            return {}
        
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        start_time = time.time()
        
        eval_loop = self.prediction_loop if self.args.use_legacy_prediction_loop else self.evaluation_loop
        output = eval_loop(
            eval_dataloader,
            description="Evaluation",
            prediction_loss_only=True if self.compute_metrics is None else None,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        
        # Run our enhanced validation
        detailed_metrics = self.validate_mor_vit_model(
            model=self.model,
            val_dataset=eval_dataset,
            cfg=self.cfg,
            device=self.args.device,
            batch_size=getattr(self.args, 'per_device_eval_batch_size', 32),
            max_eval_samples=max_eval_samples,
        )
        
        # Merge metrics
        output.metrics.update(detailed_metrics)
        
        total_batch_size = self.args.eval_batch_size * self.args.world_size
        if f"{metric_key_prefix}_jit_compilation_time" in output.metrics:
            start_time += output.metrics[f"{metric_key_prefix}_jit_compilation_time"]
        output.metrics.update(
            speed_metrics(
                metric_key_prefix,
                start_time,
                num_samples=output.num_samples,
                num_steps=math.ceil(output.num_samples / total_batch_size),
            )
        )
        
        self.log(output.metrics)
        
        if DebugOption.TPU_METRICS_DEBUG in self.args.debug:
            # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
            xm.master_print(met.metrics_report())
        
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, output.metrics)
        self._memory_tracker.stop_and_update_metrics(output.metrics)
        
        return output.metrics
    
    def validate_mor_vit_model(
        self, 
        model, 
        val_dataset, 
        cfg, 
        device='cuda',
        batch_size=32,
        max_eval_samples=None,
    ):
        """
        Comprehensive validation function for MoR-ViT model integrated into trainer
        """
        
        # Convert dict to DictConfig if needed
        if isinstance(cfg, dict):
            cfg = DictConfig(cfg)
        
        # Determine target dtype from config
        target_dtype = self.get_dtype_from_precision(cfg.get('precision', 'fp32'))
        
        # Set up data loader
        try:
            # Limit dataset size if specified
            eval_dataset = val_dataset
            if max_eval_samples is not None and len(val_dataset) > max_eval_samples:
                indices = torch.randperm(len(val_dataset))[:max_eval_samples]
                eval_dataset = torch.utils.data.Subset(val_dataset, indices)
            
            val_loader = DataLoader(
                eval_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=min(4, os.cpu_count() // 2),
                pin_memory=True,
                drop_last=False
            )
        except Exception as e:
            print(f"Warning: DataLoader creation failed with error: {e}")
            val_loader = DataLoader(
                eval_dataset,
                batch_size=batch_size // 2,
                shuffle=False,
                num_workers=0,
                drop_last=False
            )
        
        # Ensure model is in correct state
        model = self.ensure_dtype_consistency(model, target_dtype)
        model.eval()
        device = torch.device(device if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # Enable mixed precision if using bfloat16/float16
        use_autocast = target_dtype in [torch.float16, torch.bfloat16]
        autocast_dtype = target_dtype if use_autocast else torch.float32
        
        # Validation metrics
        correct = 0
        total = 0
        total_loss = 0.0
        num_batches = 0
        
        # MoR-specific metrics
        total_sampling_loss = 0.0
        total_sampling_acc = 0.0
        total_sampling_topk_acc = 0.0
        total_router_z_loss = 0.0
        total_balancing_loss = 0.0
        
        mor_batches = 0  # Count batches with MoR metrics
        
        print(f"Starting validation on {len(eval_dataset)} samples...")
        
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                try:
                    # Handle different batch formats
                    if isinstance(batch, dict):
                        if 'pixel_values' in batch:
                            inputs = batch['pixel_values']
                            labels = batch.get('labels', batch.get('label'))
                        elif 'image' in batch:
                            inputs = batch['image']
                            labels = batch.get('labels', batch.get('label'))
                        else:
                            inputs = list(batch.values())[0]
                            labels = list(batch.values())[1]
                    else:
                        inputs, labels = batch
                    
                    # Handle RGBA images
                    if inputs.shape[1] == 4:
                        inputs = inputs[:, :3, :, :]
                    
                    # Validate input format
                    if inputs.dim() != 4:
                        print(f"Warning: Skipping batch {i} due to unexpected input shape {inputs.shape}")
                        continue
                    
                    # Move to device with correct dtype
                    inputs = inputs.to(device=device, dtype=target_dtype)
                    labels = labels.to(device=device, dtype=torch.long)
                    
                    # Forward pass with autocast if needed
                    if use_autocast and device.type == 'cuda':
                        with torch.autocast(device_type='cuda', dtype=autocast_dtype):
                            outputs = model(pixel_values=inputs, labels=labels)
                    else:
                        outputs = model(pixel_values=inputs, labels=labels)
                    
                    # Calculate accuracy
                    logits = outputs.logits.float()
                    preds = torch.argmax(logits, dim=-1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
                    
                    # Calculate loss
                    if outputs.loss is not None:
                        total_loss += outputs.loss.float().item()
                        num_batches += 1
                    
                    # Collect MoR-specific metrics
                    if hasattr(outputs, 'sampling_loss') and outputs.sampling_loss is not None:
                        total_sampling_loss += outputs.sampling_loss.float().item()
                        mor_batches += 1
                        
                    if hasattr(outputs, 'sampling_acc') and outputs.sampling_acc is not None:
                        total_sampling_acc += outputs.sampling_acc.float().item()
                        
                    if hasattr(outputs, 'sampling_topk_acc') and outputs.sampling_topk_acc is not None:
                        total_sampling_topk_acc += outputs.sampling_topk_acc.float().item()
                        
                    if hasattr(outputs, 'router_z_loss') and outputs.router_z_loss is not None:
                        total_router_z_loss += outputs.router_z_loss.float().item()
                        
                    if hasattr(outputs, 'balancing_loss') and outputs.balancing_loss is not None:
                        total_balancing_loss += outputs.balancing_loss.float().item()
                    
                    # Progress logging every 100 batches to avoid spam
                    if i % 100 == 0 and i > 0:
                        current_acc = correct / total if total > 0 else 0
                        print(f"Validation batch {i}/{len(val_loader)}: "
                              f"Accuracy: {current_acc*100:.2f}%, "
                              f"Processed: {total} samples")
                        
                    if  i + 1 >= 50:
                        break   
                    
                except Exception as e:
                    print(f"Error processing batch {i}: {e}")
                    continue
        
        # Calculate final metrics
        metrics = {}
        
        if total > 0:
            metrics['eval_accuracy'] = correct / total
            metrics['eval_samples'] = total
            metrics['eval_correct'] = correct
            
            if num_batches > 0:
                metrics['eval_loss'] = total_loss / num_batches
            
            # MoR-specific metrics
            if mor_batches > 0:
                metrics['eval_sampling_loss'] = total_sampling_loss / mor_batches
                metrics['eval_sampling_acc'] = total_sampling_acc / mor_batches
                metrics['eval_sampling_topk_acc'] = total_sampling_topk_acc / mor_batches
                metrics['eval_router_z_loss'] = total_router_z_loss / mor_batches
                metrics['eval_balancing_loss'] = total_balancing_loss / mor_batches
            
            print(f"\n=== VALIDATION RESULTS ===")
            print(f"Accuracy: {metrics['eval_accuracy']*100:.2f}%")
            print(f"Loss: {metrics.get('eval_loss', 'N/A'):.4f}")
            print(f"Samples: {metrics['eval_samples']}")
            
            if mor_batches > 0:
                print(f"Sampling Loss: {metrics.get('eval_sampling_loss', 0):.4f}")
                print(f"Sampling Acc: {metrics.get('eval_sampling_acc', 0):.4f}")
                print(f"Router Z Loss: {metrics.get('eval_router_z_loss', 0):.4f}")
        
        else:
            print("Warning: No samples were successfully processed")
            metrics['eval_accuracy'] = 0.0
            metrics['eval_samples'] = 0
        
        return metrics

# Add required imports
import time
import math
from transformers.debug_utils import DebugOption
from transformers.trainer_utils import speed_metrics

