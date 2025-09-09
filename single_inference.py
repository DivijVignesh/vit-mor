# Single Image Inference Script for ViT-MoR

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

from model.mor_model.modeling_vit import ViTConfig, MoRViTForImageClassification
from vision_dataset.load_dataset import load_vision_dataset_from_config

class ViTMoRInferenceProfiler:
    """
    Comprehensive inference profiler for ViT-MoR models
    """
    
    def __init__(self, checkpoint_path, config_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.model = None
        self.config = None
        self.transform = None
        
        # Performance metrics
        self.metrics = defaultdict(list)
        
        # Load configuration and model
        self._load_config()
        self._load_model()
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
    
    def _load_model(self):
        """Load and setup ViT-MoR model"""
        print("Loading model...")
        
        # Create model configuration
        vit_config = self._create_vit_config()
        
        # Initialize model
        self.model = MoRViTForImageClassification(vit_config)
        
        # Apply MoR transformations if enabled
        if self.config.mor.enable:
            print(f"Applying MoR transformations: type={self.config.mor.type}")
            if self.config.mor.type == 'expert':
                self.model.transform_layer_to_mor_expert(self.config)
            elif self.config.mor.type == 'token':
                self.model.transform_layer_to_mor_token(self.config)
        
        # Load checkpoint weights
        if os.path.exists(self.checkpoint_path):
            print(f"Loading weights from: {self.checkpoint_path}")
            if self.checkpoint_path.endswith('.safetensors'):
                state_dict = load_file(self.checkpoint_path)
            else:
                state_dict = torch.load(self.checkpoint_path, map_location='cpu')
            
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            print(f"Loaded weights - Missing: {len(missing_keys)}, Unexpected: {len(unexpected_keys)}")
        
        # Setup model for inference
        target_dtype = self._get_target_dtype()
        self.model = self.model.to(device=self.device, dtype=target_dtype)
        self.model.eval()
        
        print(f"Model loaded on {self.device} with dtype {target_dtype}")
        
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
        self.transform = transforms.Compose([
            transforms.Resize((self.config.image_size, self.config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        print(f"Image transforms setup for size: {self.config.image_size}x{self.config.image_size}")
    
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
    
    def preprocess_image(self, image):
        """Preprocess image for model input"""
        if isinstance(image, Image.Image):
            image_tensor = self.transform(image)
        else:
            image_tensor = image
        
        # Add batch dimension and move to device
        image_tensor = image_tensor.unsqueeze(0).to(
            device=self.device, 
            dtype=self._get_target_dtype()
        )
        
        return image_tensor
    
    def run_inference(self, image_tensor, warmup_runs=3, benchmark_runs=10):
        """Run inference with comprehensive profiling"""
        print(f"\n{'='*50}")
        print("RUNNING INFERENCE PROFILING")
        print(f"{'='*50}")
        
        # System info before inference
        system_before = self.get_system_info()
        print("System state before inference:")
        print(f"  CPU: {system_before['cpu']['cpu_percent']:.1f}%")
        print(f"  Memory: {system_before['cpu']['memory_percent']:.1f}%")
        if system_before['gpu']:
            for gpu_id, gpu_info in system_before['gpu'].items():
                print(f"  {gpu_info['name']}: {gpu_info['memory_percent']:.1f}% memory, {gpu_info['load_percent']:.1f}% load")
        
        # Warmup runs
        print(f"\nRunning {warmup_runs} warmup iterations...")
        with torch.no_grad():
            for i in range(warmup_runs):
                _ = self.model(pixel_values=image_tensor)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        
        # Benchmark runs
        print(f"Running {benchmark_runs} benchmark iterations...")
        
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
                outputs = self.model(pixel_values=image_tensor)
                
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
        
        # System info after inference
        system_after = self.get_system_info()
        
        # Process results
        results = self._process_results(
            outputs, inference_times, memory_usage, 
            system_before, system_after, image_tensor
        )
        
        return results
    
    def _process_results(self, outputs, inference_times, memory_usage, 
                        system_before, system_after, image_tensor):
        """Process and compile inference results"""
        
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
        
        # MoR-specific metrics
        mor_metrics = {}
        if hasattr(outputs, 'sampling_loss') and outputs.sampling_loss is not None:
            mor_metrics['sampling_loss'] = outputs.sampling_loss.item()
        if hasattr(outputs, 'sampling_acc') and outputs.sampling_acc is not None:
            mor_metrics['sampling_acc'] = outputs.sampling_acc.item()
        if hasattr(outputs, 'router_z_loss') and outputs.router_z_loss is not None:
            mor_metrics['router_z_loss'] = outputs.router_z_loss.item()
        
        # Memory analysis
        memory_stats = {}
        if memory_usage:
            memory_stats = {
                'avg_allocated_mb': np.mean([m['allocated_mb'] for m in memory_usage]),
                'peak_memory_mb': np.max([m['peak_mb'] for m in memory_usage]),
                'total_memory_gb': torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
            }
        
        # Model complexity
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        results = {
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
            'mor_metrics': mor_metrics,
            'memory_usage': memory_stats,
            'model_info': {
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'model_size_mb': total_params * 4 / (1024**2),  # Assuming fp32
                'input_shape': list(image_tensor.shape),
                'device': str(self.device),
                'dtype': str(self._get_target_dtype())
            },
            'system_resources': {
                'before': system_before,
                'after': system_after
            }
        }
        
        return results
    
    def print_results(self, results):
        """Print comprehensive results"""
        print(f"\n{'='*60}")
        print("INFERENCE RESULTS SUMMARY")
        print(f"{'='*60}")
        
        # Timing results
        timing = results['inference_timing']
        print(f"\n📊 PERFORMANCE METRICS:")
        print(f"  Average Inference Time: {timing['avg_ms']:.2f} ± {timing['std_ms']:.2f} ms")
        print(f"  Min/Max Time: {timing['min_ms']:.2f} / {timing['max_ms']:.2f} ms")
        print(f"  Throughput: {timing['fps']:.1f} FPS")
        
        # Model output
        output = results['model_output']
        print(f"\n🎯 MODEL OUTPUT:")
        print(f"  Predicted Class: {output['predicted_class']}")
        print(f"  Confidence: {output['confidence']:.4f}")
        print(f"  Top-5 Classes: {output['top5_classes']}")
        print(f"  Top-5 Probabilities: {[f'{p:.4f}' for p in output['top5_probs']]}")
        
        # MoR metrics
        if results['mor_metrics']:
            print(f"\n🔄 MoR METRICS:")
            for key, value in results['mor_metrics'].items():
                print(f"  {key}: {value:.6f}")
        
        # Memory usage
        if results['memory_usage']:
            memory = results['memory_usage']
            print(f"\n💾 MEMORY USAGE:")
            print(f"  Average Allocated: {memory['avg_allocated_mb']:.1f} MB")
            print(f"  Peak Memory: {memory['peak_memory_mb']:.1f} MB")
            print(f"  Total GPU Memory: {memory['total_memory_gb']:.1f} GB")
        
        # Model info
        model_info = results['model_info']
        print(f"\n🏗️  MODEL INFO:")
        print(f"  Total Parameters: {model_info['total_parameters']:,}")
        print(f"  Trainable Parameters: {model_info['trainable_parameters']:,}")
        print(f"  Model Size: {model_info['model_size_mb']:.1f} MB")
        print(f"  Device: {model_info['device']}")
        print(f"  Data Type: {model_info['dtype']}")
        print(f"  Input Shape: {model_info['input_shape']}")
        
        # System resources
        system_after = results['system_resources']['after']
        print(f"\n💻 SYSTEM RESOURCES:")
        print(f"  CPU Usage: {system_after['cpu']['cpu_percent']:.1f}%")
        print(f"  Memory Usage: {system_after['cpu']['memory_percent']:.1f}%")
        if system_after['gpu']:
            for gpu_id, gpu_info in system_after['gpu'].items():
                print(f"  {gpu_info['name']}:")
                print(f"    Memory: {gpu_info['memory_percent']:.1f}% ({gpu_info['memory_used_mb']}/{gpu_info['memory_total_mb']} MB)")
                print(f"    Load: {gpu_info['load_percent']:.1f}%")
                print(f"    Temperature: {gpu_info['temperature']}°C")
    
    def save_results(self, results, output_path="inference_results.json"):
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
    """Main function to run single image inference"""
    
    # Configuration
    checkpoint_path = "results/pretrain/vit_mor_imagenet1k_mor_pretrained/checkpoint-3000/model.safetensors"
    config_path = "conf/pretrain/imagenet_vit_mor.yaml"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("🚀 ViT-MoR Single Image Inference Profiler")
    print(f"Using device: {device}")
    
    # Initialize profiler
    try:
        profiler = ViTMoRInferenceProfiler(
            checkpoint_path=checkpoint_path,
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
        
        # Preprocess image
        image_tensor = profiler.preprocess_image(image)
        print(f"Image preprocessed to shape: {image_tensor.shape}")
        
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return
    
    # Run inference profiling
    try:
        results = profiler.run_inference(
            image_tensor, 
            warmup_runs=5, 
            benchmark_runs=20
        )
        
        # Print results
        profiler.print_results(results)
        
        # Save results
        profiler.save_results(results, "vit_mor_inference_results.json")
        
        print(f"\n✅ Inference profiling completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()