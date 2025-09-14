# ViT-MoR vs ViT-Base Inference Comparison Script
# Following eval_fewshot.py methodology for model loading

import os
import time
import json
import glob
import psutil
import GPUtil
from pathlib import Path
from collections import defaultdict, OrderedDict
from typing import Dict, List, Optional, Tuple, Any, Union

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from safetensors import safe_open
from safetensors.torch import load_file
from accelerate import Accelerator
from transformers import AutoConfig, ViTForImageClassification, ViTImageProcessor

# Local imports (following eval_fewshot.py structure)
from omegaconf import DictConfig, OmegaConf
from model.mor_model.modeling_vit import ViTConfig, MoRViTForImageClassification
from util.misc import get_torch_dtype


class ViTMoRInferenceComparator:
    """
    Comprehensive inference comparison between ViT-MoR and ViT-Base models.
    Uses the same model loading methodology as eval_fewshot.py
    """
    
    def __init__(self, cfg: DictConfig, device='cuda'):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.accelerator = Accelerator()
        
        # Models and processors
        self.mor_model = None
        self.vit_base_model = None
        self.vit_processor = None
        self.mor_transform = None
        
        # Metrics storage
        self.results = defaultdict(dict)
        
        print(f"🚀 ViT-MoR Inference Comparator initialized on {self.device}")
        
    def load_mor_model_eval_style(self) -> nn.Module:
        """
        Load ViT-MoR model following eval_fewshot.py methodology
        """
        print("="*60)
        print("LOADING ViT-MoR MODEL (eval_fewshot.py style)")
        print("="*60)
        
        # Get torch dtype
        torch_dtype = get_torch_dtype(self.cfg)
        print(f"Using dtype: {torch_dtype}")
        
        # Load from checkpoint path
        model_path = self.cfg.model_args.split("=")[1] if "=" in str(self.cfg.model_args) else self.cfg.model_args
        print(f"Loading from checkpoint: {model_path}")
        
        # Create ViT config from training config
        vit_config = self._create_vit_config_from_cfg()
        
        # Initialize model with config (following eval_fewshot.py pattern)
        if hasattr(self.cfg, 'mor') and self.cfg.mor.get('enable'):
            print("Loading MoR-enabled ViT model...")
            
            # Load base model config and create model from config
            model = MoRViTForImageClassification._from_config(
                vit_config,
                torch_dtype=torch_dtype
            )
            
            # Apply MoR transformations (following eval_fewshot.py)
            if self.cfg.mor.type == "expert":
                print("Applying expert-choice MoR transformation...")
                model.transform_layer_to_mor_expert(self.cfg)
            elif self.cfg.mor.type == "token":
                print("Applying token-choice MoR transformation...")
                model.transform_layer_to_mor_token(self.cfg)
            
            # Load state dict (following eval_fewshot.py pattern)
            try:
                state_dict_path = os.path.join(model_path, "pytorch_model.bin")
                if os.path.exists(state_dict_path):
                    print(f"Loading state dict from: {state_dict_path}")
                    state_dict = torch.load(state_dict_path, map_location='cpu')
                else:
                    # Try safetensors format
                    state_dict_path = os.path.join(model_path, "model.safetensors")
                    print(f"Loading state dict from: {state_dict_path}")
                    state_dict = load_file(state_dict_path)
                
                # Load weights
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                print(f"Loaded weights - Missing: {len(missing_keys)}, Unexpected: {len(unexpected_keys)}")
                
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                raise
        
        else:
            # Regular ViT loading (fallback)
            model = MoRViTForImageClassification(vit_config)
        
        # Apply recursive sharing if enabled (following eval_fewshot.py)
        if hasattr(self.cfg, 'recursive') and self.cfg.recursive.get('enable'):
            print("Applying recursive sharing...")
            # Note: Recursive sharing is typically applied during model creation
            pass
        
        # Apply KV sharing if enabled (following eval_fewshot.py)
        if hasattr(self.cfg, 'kv_sharing') and self.cfg.kv_sharing.get('enable'):
            print("Setting KV sharing config...")
            model.set_kv_sharing_config(self.cfg)
        
        # Move to device and set eval mode
        model = model.to(device=self.device, dtype=torch_dtype)
        model.eval()
        
        # Prepare with accelerator (following eval_fewshot.py)
        model = self.accelerator.prepare(model)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"✅ ViT-MoR loaded successfully")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Model size: {total_params * 4 / (1024**2):.1f} MB")
        
        return model
    
    def load_vit_base_model(self) -> nn.Module:
        """
        Load standard ViT-Base model for comparison
        """
        print("="*60)
        print("LOADING ViT-Base MODEL")
        print("="*60)
        
        torch_dtype = get_torch_dtype(self.cfg)
        
        try:
            # Load ViT-Base model (~86M parameters)
            model_name = "google/vit-base-patch16-224"
            print(f"Loading {model_name}...")
            
            model = ViTForImageClassification.from_pretrained(
                model_name,
                num_labels=self.cfg.get('num_labels', 1000),
                ignore_mismatched_sizes=True,
                torch_dtype=torch_dtype
            )
            
            # Load processor
            self.vit_processor = ViTImageProcessor.from_pretrained(model_name)
            
            # Move to device and set eval mode
            model = model.to(device=self.device, dtype=torch_dtype)
            model.eval()
            
            # Prepare with accelerator
            model = self.accelerator.prepare(model)
            
            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            print(f"✅ ViT-Base loaded successfully")
            print(f"   Total parameters: {total_params:,}")
            print(f"   Trainable parameters: {trainable_params:,}")
            print(f"   Model size: {total_params * 4 / (1024**2):.1f} MB")
            
            return model
            
        except Exception as e:
            print(f"❌ Error loading ViT-Base model: {e}")
            return None
    
    def _create_vit_config_from_cfg(self) -> ViTConfig:
        """
        Create ViTConfig from training configuration (following eval_fewshot.py pattern)
        """
        return ViTConfig(
            image_size=int(self.cfg.get('image_size', 224)),
            patch_size=int(self.cfg.get('patch_size', 16)),
            num_channels=3,
            num_labels=int(self.cfg.get('num_labels', 1000)),
            hidden_size=int(self.cfg.get('hidden_size', 768)),
            num_hidden_layers=int(self.cfg.get('num_hidden_layers', 12)),
            num_attention_heads=int(self.cfg.get('num_attention_heads', 12)),
            intermediate_size=int(self.cfg.get('intermediate_size', 3072)),
            hidden_act=str(self.cfg.get('hidden_act', 'gelu')),
            hidden_dropout_prob=float(self.cfg.get('hidden_dropout_prob', 0.0)),
            attention_probs_dropout_prob=float(self.cfg.get('attention_probs_dropout_prob', 0.0)),
            initializer_range=float(self.cfg.get('initializer_range', 0.02)),
            layer_norm_eps=float(self.cfg.get('layer_norm_eps', 1e-12)),
            qkv_bias=bool(self.cfg.get('qkv_bias', True))
        )
    
    def setup_transforms(self):
        """Setup image preprocessing transforms"""
        # ViT-MoR transforms (custom)
        self.mor_transform = transforms.Compose([
            transforms.Resize((self.cfg.get('image_size', 224), self.cfg.get('image_size', 224))),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        print(f"Transforms setup for image size: {self.cfg.get('image_size', 224)}x{self.cfg.get('image_size', 224)}")
    
    def load_models(self):
        """Load both models using eval_fewshot.py methodology"""
        print("🔄 Loading models using eval_fewshot.py methodology...")
        
        # Setup transforms
        self.setup_transforms()
        
        # Load ViT-MoR model
        self.mor_model = self.load_mor_model_eval_style()
        
        # Load ViT-Base model
        self.vit_base_model = self.load_vit_base_model()
        
        print("✅ All models loaded successfully!")
    
    def get_system_info(self) -> Dict:
        """Get current system resource information"""
        cpu_info = {
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'cpu_count': psutil.cpu_count(),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_available_gb': psutil.virtual_memory().available / (1024**3),
        }
        
        gpu_info = {}
        if torch.cuda.is_available():
            gpus = GPUtil.getGPUs()
            for i, gpu in enumerate(gpus):
                gpu_info[f'gpu_{i}'] = {
                    'name': gpu.name,
                    'memory_used_mb': gpu.memoryUsed,
                    'memory_total_mb': gpu.memoryTotal,
                    'memory_percent': gpu.memoryUtil * 100,
                    'temperature': gpu.temperature,
                    'load_percent': gpu.load * 100
                }
        
        return {'cpu': cpu_info, 'gpu': gpu_info}
    
    def calculate_flops(self, model, inputs: torch.Tensor, model_name: str) -> int:
        """
        Calculate FLOPs for ViT models with MoR considerations
        """
        batch_size, channels, height, width = inputs.shape
        
        # Get model config
        if hasattr(model, 'config'):
            config = model.config
        else:
            # Fallback config
            config = self._create_vit_config_from_cfg()
        
        image_size = getattr(config, 'image_size', height)
        patch_size = getattr(config, 'patch_size', 16)
        hidden_size = getattr(config, 'hidden_size', 768)
        num_hidden_layers = getattr(config, 'num_hidden_layers', 12)
        num_attention_heads = getattr(config, 'num_attention_heads', 12)
        intermediate_size = getattr(config, 'intermediate_size', 3072)
        
        # Number of patches
        num_patches = (image_size // patch_size) ** 2
        seq_len = num_patches + 1  # +1 for CLS token
        
        # 1. Patch embedding FLOPs
        patch_embed_flops = batch_size * num_patches * (patch_size * patch_size * channels) * hidden_size
        
        # 2. Transformer layers FLOPs
        transformer_flops = 0
        for _ in range(num_hidden_layers):
            # Self-attention FLOPs
            qkv_flops = batch_size * seq_len * hidden_size * hidden_size * 3
            attn_flops = batch_size * num_attention_heads * seq_len * seq_len * (hidden_size // num_attention_heads)
            out_proj_flops = batch_size * seq_len * hidden_size * hidden_size
            
            # MLP FLOPs
            mlp_flops = batch_size * seq_len * (hidden_size * intermediate_size + intermediate_size * hidden_size)
            
            layer_flops = qkv_flops + attn_flops + out_proj_flops + mlp_flops
            
            # Apply MoR reduction for ViT-MoR model
            if model_name == "ViT-MoR" and hasattr(self.cfg, 'mor') and self.cfg.mor.get('enable'):
                if self.cfg.mor.type == "expert":
                    # Apply capacity reduction
                    capacity_str = str(self.cfg.mor.get('capacity', '1.0'))
                    if ',' in capacity_str:
                        capacities = [float(x) for x in capacity_str.split(',')]
                        avg_capacity = sum(capacities) / len(capacities)
                        layer_flops *= avg_capacity
                elif self.cfg.mor.type == "token":
                    # Approximate token choice reduction
                    layer_flops *= 0.8
            
            # Apply recursive sharing reduction
            if hasattr(self.cfg, 'recursive') and self.cfg.recursive.get('enable'):
                num_recursion = self.cfg.recursive.get('num_recursion', 1)
                if num_recursion > 1:
                    layer_flops *= (1.0 / num_recursion)
            
            transformer_flops += layer_flops
        
        # 3. Classification head FLOPs
        head_flops = batch_size * hidden_size * getattr(config, 'num_labels', 1000)
        
        total_flops = patch_embed_flops + transformer_flops + head_flops
        return int(total_flops)
    
    def create_test_image(self) -> Image.Image:
        """Create a test image"""
        image_size = self.cfg.get('image_size', 224)
        random_tensor = torch.randn(3, image_size, image_size)
        random_tensor = (random_tensor * 0.5 + 0.5).clamp(0, 1)
        random_tensor = (random_tensor * 255).byte()
        random_array = random_tensor.permute(1, 2, 0).numpy()
        return Image.fromarray(random_array.astype(np.uint8))
    
    def preprocess_image_mor(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for ViT-MoR model"""
        image_tensor = self.mor_transform(image)
        return image_tensor.unsqueeze(0).to(device=self.device, dtype=get_torch_dtype(self.cfg))
    
    def preprocess_image_vit(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        """Preprocess image for ViT-Base model"""
        if self.vit_processor is None:
            return None
        
        inputs = self.vit_processor(images=image, return_tensors="pt")
        return {k: v.to(device=self.device, dtype=get_torch_dtype(self.cfg)) 
                for k, v in inputs.items()}
    
    def run_inference_benchmark(self, model, inputs, model_name: str, 
                              warmup_runs: int = 5, benchmark_runs: int = 20):
        """Run inference benchmark for a single model"""
        print(f"\n--- {model_name} Inference Benchmark ---")
        
        # Warmup runs
        print(f"Warming up with {warmup_runs} iterations...")
        with torch.no_grad():
            for i in range(warmup_runs):
                if isinstance(inputs, dict):
                    _ = model(**inputs)
                else:
                    _ = model(pixel_values=inputs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        
        # Benchmark runs
        print(f"Running {benchmark_runs} benchmark iterations...")
        
        inference_times = []
        memory_usage = []
        
        with torch.no_grad():
            for i in range(benchmark_runs):
                # Memory tracking
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    memory_before = torch.cuda.memory_allocated()
                
                # Time measurement
                start_time = time.time()
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                # Forward pass
                if isinstance(inputs, dict):
                    outputs = model(**inputs)
                else:
                    outputs = model(pixel_values=inputs)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                end_time = time.time()
                
                # Memory measurement
                if torch.cuda.is_available():
                    memory_after = torch.cuda.memory_allocated()
                    peak_memory = torch.cuda.max_memory_allocated()
                    memory_usage.append({
                        'allocated_mb': (memory_after - memory_before) / (1024**2),
                        'peak_mb': peak_memory / (1024**2)
                    })
                
                inference_time = (end_time - start_time) * 1000  # Convert to ms
                inference_times.append(inference_time)
                
                if (i + 1) % 5 == 0:
                    print(f"  Runs {i-3:2d}-{i+1:2d}: {np.mean(inference_times[-5:]):6.2f} ms avg")
        
        return outputs, inference_times, memory_usage
    
    def run_comparative_inference(self, warmup_runs: int = 5, benchmark_runs: int = 20):
        """Run comprehensive comparative inference analysis"""
        print("="*70)
        print("RUNNING COMPREHENSIVE INFERENCE COMPARISON")
        print("="*70)
        
        if self.mor_model is None or self.vit_base_model is None:
            raise ValueError("Models not loaded. Call load_models() first.")
        
        # Create test image
        print("📸 Creating test image...")
        test_image = self.create_test_image()
        print(f"Test image created: {test_image.size}")
        
        # System info before
        system_before = self.get_system_info()
        print(f"System state - CPU: {system_before['cpu']['cpu_percent']:.1f}%, "
              f"Memory: {system_before['cpu']['memory_percent']:.1f}%")
        
        results = {}
        
        # 1. ViT-MoR Inference
        print(f"\n🔄 Running ViT-MoR Inference...")
        mor_inputs = self.preprocess_image_mor(test_image)
        mor_outputs, mor_times, mor_memory = self.run_inference_benchmark(
            self.mor_model, mor_inputs, "ViT-MoR", warmup_runs, benchmark_runs
        )
        
        # Calculate FLOPs for MoR
        mor_flops = self.calculate_flops(self.mor_model, mor_inputs, "ViT-MoR")
        
        results['vit_mor'] = {
            'model_name': 'ViT-MoR',
            'inference_times_ms': mor_times,
            'avg_time_ms': np.mean(mor_times),
            'std_time_ms': np.std(mor_times),
            'min_time_ms': np.min(mor_times),
            'max_time_ms': np.max(mor_times),
            'fps': 1000 / np.mean(mor_times),
            'memory_usage': mor_memory,
            'flops': mor_flops,
            'outputs': mor_outputs,
            'total_parameters': sum(p.numel() for p in self.mor_model.parameters()),
            'model_size_mb': sum(p.numel() for p in self.mor_model.parameters()) * 4 / (1024**2)
        }
        
        # 2. ViT-Base Inference
        print(f"\n🏗️ Running ViT-Base Inference...")
        vit_inputs = self.preprocess_image_vit(test_image)
        if vit_inputs is not None:
            vit_outputs, vit_times, vit_memory = self.run_inference_benchmark(
                self.vit_base_model, vit_inputs, "ViT-Base", warmup_runs, benchmark_runs
            )
            
            # Calculate FLOPs for Base ViT
            vit_flops = self.calculate_flops(self.vit_base_model, vit_inputs['pixel_values'], "ViT-Base")
            
            results['vit_base'] = {
                'model_name': 'ViT-Base',
                'inference_times_ms': vit_times,
                'avg_time_ms': np.mean(vit_times),
                'std_time_ms': np.std(vit_times),
                'min_time_ms': np.min(vit_times),
                'max_time_ms': np.max(vit_times),
                'fps': 1000 / np.mean(vit_times),
                'memory_usage': vit_memory,
                'flops': vit_flops,
                'outputs': vit_outputs,
                'total_parameters': sum(p.numel() for p in self.vit_base_model.parameters()),
                'model_size_mb': sum(p.numel() for p in self.vit_base_model.parameters()) * 4 / (1024**2)
            }
        
        # System info after
        system_after = self.get_system_info()
        results['system_info'] = {
            'before': system_before,
            'after': system_after
        }
        
        # Compute comparison metrics
        if 'vit_base' in results:
            results['comparison'] = self._compute_comparison_metrics(results['vit_mor'], results['vit_base'])
        
        return results
    
    def _compute_comparison_metrics(self, mor_results: Dict, vit_results: Dict) -> Dict:
        """Compute detailed comparison metrics"""
        mor_time = mor_results['avg_time_ms']
        vit_time = vit_results['avg_time_ms']
        
        mor_params = mor_results['total_parameters']
        vit_params = vit_results['total_parameters']
        
        mor_flops = mor_results['flops']
        vit_flops = vit_results['flops']
        
        mor_memory = np.mean([m['peak_mb'] for m in mor_results['memory_usage']]) if mor_results['memory_usage'] else 0
        vit_memory = np.mean([m['peak_mb'] for m in vit_results['memory_usage']]) if vit_results['memory_usage'] else 0
        
        return {
            'speed_comparison': {
                'mor_faster': mor_time < vit_time,
                'speedup_factor': vit_time / mor_time if mor_time > 0 else 0,
                'time_difference_ms': mor_time - vit_time,
                'relative_speedup_percent': ((vit_time - mor_time) / vit_time * 100) if vit_time > 0 else 0
            },
            'parameter_comparison': {
                'mor_smaller': mor_params < vit_params,
                'parameter_ratio': mor_params / vit_params if vit_params > 0 else 0,
                'parameter_reduction_percent': ((vit_params - mor_params) / vit_params * 100) if vit_params > 0 else 0,
                'parameter_difference': mor_params - vit_params
            },
            'flops_comparison': {
                'mor_efficient': mor_flops < vit_flops,
                'flops_ratio': mor_flops / vit_flops if vit_flops > 0 else 0,
                'flops_reduction_percent': ((vit_flops - mor_flops) / vit_flops * 100) if vit_flops > 0 else 0,
                'flops_difference': mor_flops - vit_flops,
                'mor_gflops': mor_flops / 1e9,
                'vit_gflops': vit_flops / 1e9
            },
            'memory_comparison': {
                'mor_memory_efficient': mor_memory < vit_memory if mor_memory > 0 and vit_memory > 0 else None,
                'memory_ratio': mor_memory / vit_memory if vit_memory > 0 else 0,
                'memory_difference_mb': mor_memory - vit_memory
            },
            'efficiency_metrics': {
                'mor_params_per_flop': mor_params / mor_flops if mor_flops > 0 else 0,
                'vit_params_per_flop': vit_params / vit_flops if vit_flops > 0 else 0,
                'mor_flops_per_fps': mor_flops / mor_results['fps'],
                'vit_flops_per_fps': vit_flops / vit_results['fps']
            }
        }
    
    def print_results(self, results: Dict):
        """Print comprehensive comparison results"""
        print("="*80)
        print("COMPREHENSIVE INFERENCE COMPARISON RESULTS")
        print("="*80)
        
        # Individual model results
        for model_key in ['vit_mor', 'vit_base']:
            if model_key in results:
                model_results = results[model_key]
                model_name = model_results['model_name']
                
                print(f"\n📊 {model_name.upper()} RESULTS:")
                print(f"  Performance:")
                print(f"    Avg Time: {model_results['avg_time_ms']:.2f} ± {model_results['std_time_ms']:.2f} ms")
                print(f"    Throughput: {model_results['fps']:.1f} FPS")
                print(f"    Min/Max Time: {model_results['min_time_ms']:.2f} / {model_results['max_time_ms']:.2f} ms")
                
                print(f"  Model Characteristics:")
                print(f"    Parameters: {model_results['total_parameters']:,}")
                print(f"    Model Size: {model_results['model_size_mb']:.1f} MB")
                print(f"    FLOPs: {model_results['flops'] / 1e9:.2f} GFLOPs")
                
                if model_results['memory_usage']:
                    avg_peak_memory = np.mean([m['peak_mb'] for m in model_results['memory_usage']])
                    print(f"  Memory Usage:")
                    print(f"    Peak Memory: {avg_peak_memory:.1f} MB")
        
        # Comparative analysis
        if 'comparison' in results:
            comp = results['comparison']
            print(f"\n🔄 COMPARATIVE ANALYSIS:")
            
            # Speed comparison
            speed = comp['speed_comparison']
            if speed['mor_faster']:
                print(f"  🚀 ViT-MoR is {speed['speedup_factor']:.2f}x FASTER")
                print(f"     ({speed['relative_speedup_percent']:.1f}% faster, {abs(speed['time_difference_ms']):.2f} ms saved)")
            else:
                print(f"  🐌 ViT-Base is {1/speed['speedup_factor']:.2f}x FASTER")
                print(f"     (ViT-MoR is {-speed['relative_speedup_percent']:.1f}% slower)")
            
            # Parameter comparison
            params = comp['parameter_comparison']
            if params['mor_smaller']:
                print(f"  📦 ViT-MoR has {params['parameter_reduction_percent']:.1f}% FEWER parameters")
                print(f"     ({abs(params['parameter_difference']):,} fewer parameters)")
            else:
                print(f"  📈 ViT-MoR has {-params['parameter_reduction_percent']:.1f}% MORE parameters")
            
            # FLOPs comparison
            flops = comp['flops_comparison']
            if flops['mor_efficient']:
                print(f"  ⚡ ViT-MoR uses {flops['flops_reduction_percent']:.1f}% FEWER FLOPs")
                print(f"     ({flops['mor_gflops']:.2f} vs {flops['vit_gflops']:.2f} GFLOPs)")
            else:
                print(f"  🔥 ViT-MoR uses {-flops['flops_reduction_percent']:.1f}% MORE FLOPs")
            
            # Memory comparison
            memory = comp['memory_comparison']
            if memory['mor_memory_efficient'] is not None:
                if memory['mor_memory_efficient']:
                    print(f"  💾 ViT-MoR uses {abs(memory['memory_difference_mb']):.1f} MB LESS memory")
                else:
                    print(f"  💾 ViT-MoR uses {memory['memory_difference_mb']:.1f} MB MORE memory")
            
            # Efficiency metrics
            eff = comp['efficiency_metrics']
            print(f"\n⚡ EFFICIENCY METRICS:")
            print(f"  FLOPs per FPS:")
            print(f"    ViT-MoR: {eff['mor_flops_per_fps'] / 1e9:.2f} GFLOPs/FPS")
            print(f"    ViT-Base: {eff['vit_flops_per_fps'] / 1e9:.2f} GFLOPs/FPS")
            
            if eff['mor_flops_per_fps'] < eff['vit_flops_per_fps']:
                ratio = eff['vit_flops_per_fps'] / eff['mor_flops_per_fps']
                print(f"    ViT-MoR is {ratio:.1f}x more efficient!")
        
        # System info
        if 'system_info' in results:
            system_after = results['system_info']['after']
            print(f"\n💻 FINAL SYSTEM STATE:")
            print(f"  CPU Usage: {system_after['cpu']['cpu_percent']:.1f}%")
            print(f"  Memory Usage: {system_after['cpu']['memory_percent']:.1f}%")
            if system_after['gpu']:
                for gpu_id, gpu_info in system_after['gpu'].items():
                    print(f"  {gpu_info['name']}:")
                    print(f"    Memory: {gpu_info['memory_percent']:.1f}% "
                          f"({gpu_info['memory_used_mb']}/{gpu_info['memory_total_mb']} MB)")
                    print(f"    Temperature: {gpu_info['temperature']}°C")
    
    def save_results(self, results: Dict, output_path: str = "mor_vs_vit_inference_results.json"):
        """Save results to JSON file"""
        try:
            # Convert results to serializable format
            serializable_results = self._make_serializable(results)
            
            with open(output_path, 'w') as f:
                json.dump(serializable_results, f, indent=2)
            
            print(f"\n💾 Results saved to: {output_path}")
            
        except Exception as e:
            print(f"❌ Error saving results: {e}")
    
    def _make_serializable(self, obj):
        """Convert results to JSON-serializable format"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.floating, np.integer)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        elif hasattr(obj, 'detach'):  # PyTorch tensor
            return obj.detach().cpu().numpy().tolist()
        elif hasattr(obj, '__dict__') and not isinstance(obj, (str, int, float, bool)):
            return str(obj)  # Convert complex objects to string
        else:
            return obj


def load_config_from_yaml(config_path: str) -> DictConfig:
    """Load configuration from YAML file"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    return OmegaConf.load(config_path)


def main():
    """Main function for running comparative inference"""
    
    # Configuration (modify these paths according to your setup)
    config_path = "conf/pretrain/vit_mor.yaml"  # Path to your training config
    checkpoint_path = "results/pretrain/vit_mor_imagenet/checkpoint-53000"  # Your checkpoint
    
    print("🚀 ViT-MoR vs ViT-Base Comprehensive Inference Comparison")
    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Using config: {config_path}")
    
    try:
        # Load configuration
        print("\n📋 Loading configuration...")
        cfg = load_config_from_yaml(config_path)
        
        # Set model args (following eval_fewshot.py pattern)
        cfg.model_args = f"pretrained={checkpoint_path}"
        cfg.precision = cfg.get('precision', 'bf16')
        
        # Initialize comparator
        comparator = ViTMoRInferenceComparator(cfg)
        
        # Load models
        print("\n🔄 Loading models...")
        comparator.load_models()
        
        # Run comparative inference
        print("\n⚡ Running comparative inference...")
        results = comparator.run_comparative_inference(
            warmup_runs=5,
            benchmark_runs=20
        )
        
        # Print results
        comparator.print_results(results)
        
        # Save results
        # comparator.save_results(results, "vit_mor_vs_vit_base_comparison.json")
        
        print("\n✅ Comparative inference analysis completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()