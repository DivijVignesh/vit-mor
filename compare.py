# Comparative Inference Script: ViT-MoR vs ViT-Base

import os
import time
import torch
import yaml
import psutil
import GPUtil
from PIL import Image
import torchvision.transforms as transforms
from omegaconf import DictConfig
from safetensors.torch import load_file
import numpy as np
from collections import defaultdict

# ViT-MoR imports
from model.mor_model.modeling_vit import ViTConfig, MoRViTForImageClassification
from vision_dataset.load_dataset import load_vision_dataset_from_config

# Standard ViT imports
from transformers import ViTForImageClassification, ViTImageProcessor


class ComparativeInferenceProfiler:
    """
    Comparative inference profiler for ViT-MoR vs Standard ViT models
    """
    
    def __init__(self, mor_checkpoint_path, config_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.mor_checkpoint_path = mor_checkpoint_path
        self.config_path = config_path
        
        # Models
        self.mor_model = None
        self.vit_base_model = None
        
        # Configs and processors
        self.config = None
        self.mor_transform = None
        self.vit_processor = None
        
        # Performance metrics
        self.metrics = defaultdict(dict)
        
        # Load configuration and models
        self._load_config()
        self._load_mor_model()
        self._load_vit_base_model()
        self._setup_transforms()
        
    def _load_config(self):
        """Load configuration from YAML file"""
        print("Loading configuration...")
        with open(self.config_path, 'r') as f:
            cfg_dict = yaml.safe_load(f)
        
        # Convert scientific notation and other types
        self._convert_yaml_types(cfg_dict)
        self.config = DictConfig(cfg_dict)
        print(f"Config loaded: {self.config.model}")
        
    def _convert_yaml_types(self, cfg):
        """Convert YAML string values to appropriate types"""
        conversions = {
            'layer_norm_eps': float,
            'initializer_range': float,
            'hidden_dropout_prob': float,
            'attention_probs_dropout_prob': float,
            'learning_rate': float,
        }
        
        for key, convert_func in conversions.items():
            if key in cfg and isinstance(cfg[key], str):
                try:
                    cfg[key] = convert_func(cfg[key])
                except:
                    pass
                    
        # Handle MoR temperature
        if 'mor' in cfg and 'temp' in cfg['mor'] and isinstance(cfg['mor']['temp'], str):
            cfg['mor']['temp'] = float(cfg['mor']['temp'])
        
        return cfg
    
    def _create_vit_config(self):
        """Create ViTConfig from loaded configuration"""
        return ViTConfig(
            image_size=int(self.config.image_size),
            patch_size=int(self.config.patch_size),
            num_channels=3,
            num_labels=int(self.config.num_labels),
            hidden_size=int(self.config.hidden_size),
            num_hidden_layers=int(self.config.num_hidden_layers),
            num_attention_heads=int(self.config.num_attention_heads),
            intermediate_size=int(self.config.intermediate_size),
            hidden_act=str(self.config.hidden_act),
            hidden_dropout_prob=float(self.config.hidden_dropout_prob),
            attention_probs_dropout_prob=float(self.config.attention_probs_dropout_prob),
            initializer_range=float(self.config.initializer_range),
            layer_norm_eps=float(self.config.layer_norm_eps),
            qkv_bias=bool(self.config.qkv_bias)
        )
    
    def _load_mor_model(self):
        """Load and setup ViT-MoR model"""
        print("Loading ViT-MoR model...")
        
        # Create model configuration
        vit_config = self._create_vit_config()
        
        # Initialize model
        self.mor_model = MoRViTForImageClassification(vit_config)
        
        # Apply MoR transformations if enabled
        if self.config.mor.enable:
            print(f"Applying MoR transformations: type={self.config.mor.type}")
            if self.config.mor.type == 'expert':
                self.mor_model.transform_layer_to_mor_expert(self.config)
            elif self.config.mor.type == 'token':
                self.mor_model.transform_layer_to_mor_token(self.config)
        
        # Load checkpoint weights
        if os.path.exists(self.mor_checkpoint_path):
            print(f"Loading ViT-MoR weights from: {self.mor_checkpoint_path}")
            if self.mor_checkpoint_path.endswith('.safetensors'):
                state_dict = load_file(self.mor_checkpoint_path)
            else:
                state_dict = torch.load(self.mor_checkpoint_path, map_location='cpu')
            
            missing_keys, unexpected_keys = self.mor_model.load_state_dict(state_dict, strict=False)
            print(f"ViT-MoR weights loaded - Missing: {len(missing_keys)}, Unexpected: {len(unexpected_keys)}")
        
        # Setup model for inference
        target_dtype = self._get_target_dtype()
        self.mor_model = self.mor_model.to(device=self.device, dtype=target_dtype)
        self.mor_model.eval()
        
        # Count parameters
        mor_total_params = sum(p.numel() for p in self.mor_model.parameters())
        mor_trainable_params = sum(p.numel() for p in self.mor_model.parameters() if p.requires_grad)
        
        print(f"ViT-MoR loaded: {mor_total_params:,} total params, {mor_trainable_params:,} trainable")
        
    def _load_vit_base_model(self):
        """Load standard ViT-Base model from HuggingFace"""
        print("Loading ViT-Base model...")
        
        try:
            # Load ViT-Base model (~86M parameters)
            # model_name = "google/vit-base-patch16-224"
            model_name = "google/vit-base-patch16-224-in21k"
            self.vit_base_model = ViTForImageClassification.from_pretrained(
                model_name,
                num_labels=self.config.num_labels,
                ignore_mismatched_sizes=True
            )
            
            # Load image processor
            self.vit_processor = ViTImageProcessor.from_pretrained(model_name)
            
            # Setup model for inference
            target_dtype = self._get_target_dtype()
            self.vit_base_model = self.vit_base_model.to(device=self.device, dtype=target_dtype)
            self.vit_base_model.eval()
            
            # Count parameters
            vit_total_params = sum(p.numel() for p in self.vit_base_model.parameters())
            vit_trainable_params = sum(p.numel() for p in self.vit_base_model.parameters() if p.requires_grad)
            
            print(f"ViT-Base loaded: {vit_total_params:,} total params, {vit_trainable_params:,} trainable")
            
        except Exception as e:
            print(f"Error loading ViT-Base model: {e}")
            print("Continuing with only ViT-MoR model...")
            self.vit_base_model = None
            self.vit_processor = None
    
    def _get_target_dtype(self):
        """Get target dtype from config precision"""
        precision_map = {
            'fp32': torch.float32,
            'float32': torch.float32,
            'fp16': torch.float16,
            'float16': torch.float16,
            'bf16': torch.bfloat16,
            'bfloat16': torch.bfloat16,
        }
        return precision_map.get(self.config.get('precision', 'fp32'), torch.float32)
    
    def _setup_transforms(self):
        """Setup image preprocessing transforms"""
        # ViT-MoR transforms
        self.mor_transform = transforms.Compose([
            transforms.Resize((self.config.image_size, self.config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        print(f"Transforms setup for size: {self.config.image_size}x{self.config.image_size}")
    
    def get_system_info(self):
        """Get current system resource information"""
        # CPU info
        cpu_info = {
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'cpu_count': psutil.cpu_count(),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_available_gb': psutil.virtual_memory().available / (1024**3),
        }
        
        # GPU info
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
    
    def load_random_image(self, dataset_path=None):
        """Load a random image from dataset or create a random tensor"""
        if dataset_path:
            try:
                # Load from actual dataset
                _, val_dataset = load_vision_dataset_from_config(self.config)
                if len(val_dataset) > 0:
                    idx = torch.randint(0, len(val_dataset), (1,)).item()
                    sample = val_dataset[idx]
                    
                    if isinstance(sample, dict):
                        image = sample.get('pixel_values', sample.get('image'))
                        label = sample.get('labels', sample.get('label', 0))
                    else:
                        image, label = sample
                    
                    # Convert to PIL if tensor
                    if isinstance(image, torch.Tensor):
                        if image.dim() == 3:
                            # Denormalize and convert to PIL
                            image = image.permute(1, 2, 0).numpy()
                            image = (image * 255).astype(np.uint8)
                            image = Image.fromarray(image)
                    
                    return image, label
            except Exception as e:
                print(f"Failed to load from dataset: {e}")
        
        # Generate random image
        print("Generating random test image...")
        random_image = torch.randn(3, self.config.image_size, self.config.image_size)
        # Convert to PIL Image
        random_image = (random_image * 0.5 + 0.5).clamp(0, 1)  # Normalize to [0, 1]
        random_image = (random_image * 255).byte()
        random_image = random_image.permute(1, 2, 0).numpy()
        random_image = Image.fromarray(random_image.astype(np.uint8))
        
        return random_image, 0  # Random label
    
    def preprocess_image_mor(self, image):
        """Preprocess image for ViT-MoR model"""
        if isinstance(image, Image.Image):
            image_tensor = self.mor_transform(image)
        else:
            image_tensor = image
        
        # Add batch dimension and move to device
        image_tensor = image_tensor.unsqueeze(0).to(
            device=self.device, 
            dtype=self._get_target_dtype()
        )
        
        return image_tensor
    
    def preprocess_image_vit(self, image):
        """Preprocess image for standard ViT model"""
        if self.vit_processor is None:
            return None
        
        # Use HuggingFace processor
        inputs = self.vit_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device=self.device, dtype=self._get_target_dtype()) 
                 for k, v in inputs.items()}
        
        return inputs
    
    def run_single_model_inference(self, model, inputs, model_name, warmup_runs=3, benchmark_runs=10):
        """Run inference for a single model"""
        print(f"\n--- {model_name} Inference ---")
        
        # Warmup runs
        with torch.no_grad():
            for i in range(warmup_runs):
                if isinstance(inputs, dict):
                    _ = model(**inputs)
                else:
                    _ = model(pixel_values=inputs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        
        # Benchmark runs
        inference_times = []
        memory_usage = []
        
        with torch.no_grad():
            for i in range(benchmark_runs):
                # Memory before
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    memory_before = torch.cuda.memory_allocated()
                
                # Time inference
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
                
                # Memory after
                if torch.cuda.is_available():
                    memory_after = torch.cuda.memory_allocated()
                    peak_memory = torch.cuda.max_memory_allocated()
                    memory_usage.append({
                        'allocated_mb': (memory_after - memory_before) / (1024**2),
                        'peak_mb': peak_memory / (1024**2)
                    })
                
                inference_time = (end_time - start_time) * 1000  # Convert to ms
                inference_times.append(inference_time)
                
                print(f"  Run {i+1:2d}: {inference_time:6.2f} ms")
        
        return outputs, inference_times, memory_usage
    
    def run_comparative_inference(self, image, warmup_runs=3, benchmark_runs=10):
        """Run comparative inference between ViT-MoR and ViT-Base"""
        print(f"\n{'='*60}")
        print("RUNNING COMPARATIVE INFERENCE PROFILING")
        print(f"{'='*60}")
        
        results = {}
        
        # System info before inference
        system_before = self.get_system_info()
        print("System state before inference:")
        print(f"  CPU: {system_before['cpu']['cpu_percent']:.1f}%")
        print(f"  Memory: {system_before['cpu']['memory_percent']:.1f}%")
        if system_before['gpu']:
            for gpu_id, gpu_info in system_before['gpu'].items():
                print(f"  {gpu_info['name']}: {gpu_info['memory_percent']:.1f}% memory, {gpu_info['load_percent']:.1f}% load")
        
        # 1. ViT-MoR Inference
        print(f"\n🔄 ViT-MoR Model Inference")
        mor_inputs = self.preprocess_image_mor(image)
        mor_outputs, mor_times, mor_memory = self.run_single_model_inference(
            self.mor_model, mor_inputs, "ViT-MoR", warmup_runs, benchmark_runs
        )
        
        results['vit_mor'] = self._process_single_model_results(
            mor_outputs, mor_times, mor_memory, mor_inputs, self.mor_model, "ViT-MoR"
        )
        
        # 2. ViT-Base Inference (if available)
        if self.vit_base_model is not None:
            print(f"\n🏗️  ViT-Base Model Inference")
            vit_inputs = self.preprocess_image_vit(image)
            if vit_inputs is not None:
                vit_outputs, vit_times, vit_memory = self.run_single_model_inference(
                    self.vit_base_model, vit_inputs, "ViT-Base", warmup_runs, benchmark_runs
                )
                
                results['vit_base'] = self._process_single_model_results(
                    vit_outputs, vit_times, vit_memory, vit_inputs, self.vit_base_model, "ViT-Base"
                )
        
        # System info after inference
        system_after = self.get_system_info()
        results['system_resources'] = {
            'before': system_before,
            'after': system_after
        }
        
        # Comparative analysis
        if 'vit_base' in results:
            results['comparison'] = self._compute_comparison(results['vit_mor'], results['vit_base'])
        
        return results
    
    def _process_single_model_results(self, outputs, inference_times, memory_usage, 
                                    inputs, model, model_name):
        """Process results for a single model"""
        
        # Basic statistics
        avg_time = np.mean(inference_times)
        std_time = np.std(inference_times)
        min_time = np.min(inference_times)
        max_time = np.max(inference_times)
        
        # Model outputs analysis
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)
        predicted_class = torch.argmax(logits, dim=-1).item()
        confidence = torch.max(probabilities).item()
        
        # Model-specific metrics
        model_specific = {}
        
        # MoR-specific metrics
        if hasattr(outputs, 'sampling_loss') and outputs.sampling_loss is not None:
            model_specific['sampling_loss'] = outputs.sampling_loss.item()
        if hasattr(outputs, 'sampling_acc') and outputs.sampling_acc is not None:
            model_specific['sampling_acc'] = outputs.sampling_acc.item()
        if hasattr(outputs, 'router_z_loss') and outputs.router_z_loss is not None:
            model_specific['router_z_loss'] = outputs.router_z_loss.item()
        
        # Memory analysis
        memory_stats = {}
        if memory_usage:
            memory_stats = {
                'avg_allocated_mb': np.mean([m['allocated_mb'] for m in memory_usage]),
                'peak_memory_mb': np.max([m['peak_mb'] for m in memory_usage]),
                'total_memory_gb': torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
            }
        
        # Model complexity
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Input shape
        if isinstance(inputs, dict):
            input_shape = list(inputs['pixel_values'].shape)
        else:
            input_shape = list(inputs.shape)
        
        results = {
            'model_name': model_name,
            'inference_timing': {
                'avg_ms': avg_time,
                'std_ms': std_time,
                'min_ms': min_time,
                'max_ms': max_time,
                'fps': 1000 / avg_time,
                'all_times_ms': inference_times
            },
            'model_output': {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'top5_classes': torch.topk(probabilities, 5).indices.squeeze().tolist(),
                'top5_probs': torch.topk(probabilities, 5).values.squeeze().tolist(),
            },
            'model_specific_metrics': model_specific,
            'memory_usage': memory_stats,
            'model_info': {
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'model_size_mb': total_params * 4 / (1024**2),  # Assuming fp32
                'input_shape': input_shape,
                'device': str(self.device),
                'dtype': str(self._get_target_dtype())
            }
        }
        
        return results
    
    def _compute_comparison(self, mor_results, vit_results):
        """Compute comparative metrics between models"""
        
        mor_time = mor_results['inference_timing']['avg_ms']
        vit_time = vit_results['inference_timing']['avg_ms']
        
        mor_params = mor_results['model_info']['total_parameters']
        vit_params = vit_results['model_info']['total_parameters']
        
        mor_memory = mor_results['memory_usage'].get('peak_memory_mb', 0)
        vit_memory = vit_results['memory_usage'].get('peak_memory_mb', 0)
        
        comparison = {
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
            'memory_comparison': {
                'mor_memory_efficient': mor_memory < vit_memory if mor_memory > 0 and vit_memory > 0 else None,
                'memory_ratio': mor_memory / vit_memory if vit_memory > 0 else 0,
                'memory_difference_mb': mor_memory - vit_memory
            },
            'efficiency_metrics': {
                'mor_fps': mor_results['inference_timing']['fps'],
                'vit_fps': vit_results['inference_timing']['fps'],
                'mor_params_per_fps': mor_params / mor_results['inference_timing']['fps'],
                'vit_params_per_fps': vit_params / vit_results['inference_timing']['fps'],
            }
        }
        
        return comparison
    
    def print_comparative_results(self, results):
        """Print comprehensive comparative results"""
        print(f"\n{'='*70}")
        print("COMPARATIVE INFERENCE RESULTS")
        print(f"{'='*70}")
        
        # Individual model results
        models = ['vit_mor', 'vit_base']
        for model_key in models:
            if model_key in results:
                model_results = results[model_key]
                model_name = model_results['model_name']
                
                print(f"\n📊 {model_name.upper()} RESULTS:")
                print(f"  Performance:")
                timing = model_results['inference_timing']
                print(f"    Avg Time: {timing['avg_ms']:.2f} ± {timing['std_ms']:.2f} ms")
                print(f"    Throughput: {timing['fps']:.1f} FPS")
                
                print(f"  Model Info:")
                info = model_results['model_info']
                print(f"    Parameters: {info['total_parameters']:,}")
                print(f"    Model Size: {info['model_size_mb']:.1f} MB")
                
                if model_results['memory_usage']:
                    memory = model_results['memory_usage']
                    print(f"  Memory Usage:")
                    print(f"    Peak Memory: {memory['peak_memory_mb']:.1f} MB")
                
                # Model-specific metrics
                if model_results['model_specific_metrics']:
                    print(f"  Model-Specific Metrics:")
                    for key, value in model_results['model_specific_metrics'].items():
                        print(f"    {key}: {value:.6f}")
        
        # Comparative analysis
        if 'comparison' in results:
            comp = results['comparison']
            print(f"\n🔄 COMPARATIVE ANALYSIS:")
            
            # Speed comparison
            speed = comp['speed_comparison']
            if speed['mor_faster']:
                print(f"  🚀 ViT-MoR is FASTER by {speed['speedup_factor']:.2f}x")
                print(f"     ({speed['relative_speedup_percent']:.1f}% faster)")
            else:
                print(f"  🐌 ViT-Base is FASTER by {1/speed['speedup_factor']:.2f}x")
                print(f"     (ViT-MoR is {-speed['relative_speedup_percent']:.1f}% slower)")
            
            # Parameter comparison
            params = comp['parameter_comparison']
            if params['mor_smaller']:
                print(f"  📦 ViT-MoR has {params['parameter_reduction_percent']:.1f}% FEWER parameters")
                print(f"     ({abs(params['parameter_difference']):,} fewer parameters)")
            else:
                print(f"  📈 ViT-MoR has {-params['parameter_reduction_percent']:.1f}% MORE parameters")
                print(f"     ({params['parameter_difference']:,} more parameters)")
            
            # Memory comparison
            memory = comp['memory_comparison']
            if memory['mor_memory_efficient'] is not None:
                if memory['mor_memory_efficient']:
                    print(f"  💾 ViT-MoR uses {memory['memory_difference_mb']:.1f} MB LESS memory")
                else:
                    print(f"  💾 ViT-MoR uses {memory['memory_difference_mb']:.1f} MB MORE memory")
            
            # Efficiency metrics
            eff = comp['efficiency_metrics']
            print(f"\n⚡ EFFICIENCY METRICS:")
            print(f"  Parameters per FPS:")
            print(f"    ViT-MoR: {eff['mor_params_per_fps']:,.0f}")
            print(f"    ViT-Base: {eff['vit_params_per_fps']:,.0f}")
            
            if eff['mor_params_per_fps'] < eff['vit_params_per_fps']:
                ratio = eff['vit_params_per_fps'] / eff['mor_params_per_fps']
                print(f"    ViT-MoR is {ratio:.1f}x more parameter-efficient!")
        
        # System resources
        if 'system_resources' in results:
            system_after = results['system_resources']['after']
            print(f"\n💻 FINAL SYSTEM STATE:")
            print(f"  CPU Usage: {system_after['cpu']['cpu_percent']:.1f}%")
            print(f"  Memory Usage: {system_after['cpu']['memory_percent']:.1f}%")
            if system_after['gpu']:
                for gpu_id, gpu_info in system_after['gpu'].items():
                    print(f"  {gpu_info['name']}:")
                    print(f"    Memory: {gpu_info['memory_percent']:.1f}% ({gpu_info['memory_used_mb']}/{gpu_info['memory_total_mb']} MB)")
                    print(f"    Temperature: {gpu_info['temperature']}°C")
    
    def save_results(self, results, output_path="comparative_inference_results.json"):
        """Save results to JSON file"""
        import json
        
        # Convert numpy types to regular Python types for JSON serialization
        def convert_for_json(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, torch.Tensor):
                return obj.detach().cpu().numpy().tolist()
            return obj
        
        json_results = json.loads(json.dumps(results, default=convert_for_json))
        
        with open(output_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"\n💾 Results saved to: {output_path}")


def main():
    """Main function to run comparative inference"""
    
    # Configuration
    mor_checkpoint_path = "results/pretrain/vit_mor_imagenet/checkpoint-197000/model.safetensors"
    config_path = "conf/pretrain/vit_mor.yaml"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("🚀 ViT-MoR vs ViT-Base Comparative Inference Profiler")
    print(f"Using device: {device}")
    
    # Initialize profiler
    try:
        profiler = ComparativeInferenceProfiler(
            mor_checkpoint_path=mor_checkpoint_path,
            config_path=config_path,
            device=device
        )
    except Exception as e:
        print(f"❌ Error initializing profiler: {e}")
        return
    
    # Load test image
    try:
        print("\n📸 Loading test image...")
        image, true_label = profiler.load_random_image()
        print(f"Image loaded - True label: {true_label}")
        
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return
    
    # Run comparative inference profiling
    try:
        results = profiler.run_comparative_inference(
            image, 
            warmup_runs=5, 
            benchmark_runs=20
        )
        
        # Print results
        profiler.print_comparative_results(results)
        
        # Save results
        # profiler.save_results(results, "comparative_inference_results.json")
        
        print(f"\n✅ Comparative inference profiling completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()