# Fixed test.py script for ViT-MoR with proper dtype handling

import os
import torch
import yaml
from torch.utils.data import DataLoader
from vision_dataset.load_dataset1 import load_vision_dataset_from_config
from model.mor_model.modeling_vit import ViTConfig, MoRViTForImageClassification
from safetensors.torch import load_file
from omegaconf import DictConfig, OmegaConf

def convert_yaml_types(cfg):
    """Convert string values to appropriate types"""
    # Convert scientific notation strings to floats
    if 'layer_norm_eps' in cfg and isinstance(cfg['layer_norm_eps'], str):
        cfg['layer_norm_eps'] = float(cfg['layer_norm_eps'])
    
    if 'initializer_range' in cfg and isinstance(cfg['initializer_range'], str):
        cfg['initializer_range'] = float(cfg['initializer_range'])
    
    if 'hidden_dropout_prob' in cfg and isinstance(cfg['hidden_dropout_prob'], str):
        cfg['hidden_dropout_prob'] = float(cfg['hidden_dropout_prob'])
    
    if 'attention_probs_dropout_prob' in cfg and isinstance(cfg['attention_probs_dropout_prob'], str):
        cfg['attention_probs_dropout_prob'] = float(cfg['attention_probs_dropout_prob'])
    
    if 'learning_rate' in cfg and isinstance(cfg['learning_rate'], str):
        cfg['learning_rate'] = float(cfg['learning_rate'])
    
    # Handle temperature parameter for MoR
    if 'mor' in cfg and 'temp' in cfg['mor'] and isinstance(cfg['mor']['temp'], str):
        cfg['mor']['temp'] = float(cfg['mor']['temp'])
    
    # Convert other numeric values that might be strings
    numeric_fields = [
        'image_size', 'patch_size', 'num_labels', 'hidden_size', 
        'num_hidden_layers', 'num_attention_heads', 'intermediate_size',
        'total_batch_size', 'per_device_train_batch_size'
    ]
    
    for field in numeric_fields:
        if field in cfg and isinstance(cfg[field], str):
            try:
                cfg[field] = int(cfg[field]) if cfg[field].isdigit() else float(cfg[field])
            except ValueError:
                pass  # Keep as string if conversion fails
    
    return cfg

def create_config_from_yaml(cfg):
    """Create ViTConfig from YAML configuration with proper type conversion"""
    return ViTConfig(
        image_size=int(cfg['image_size']),
        patch_size=int(cfg['patch_size']),
        num_channels=3,
        num_labels=int(cfg['num_labels']),
        hidden_size=int(cfg['hidden_size']),
        num_hidden_layers=int(cfg['num_hidden_layers']),
        num_attention_heads=int(cfg['num_attention_heads']),
        intermediate_size=int(cfg['intermediate_size']),
        hidden_act=str(cfg['hidden_act']),
        hidden_dropout_prob=float(cfg['hidden_dropout_prob']),
        attention_probs_dropout_prob=float(cfg['attention_probs_dropout_prob']),
        initializer_range=float(cfg['initializer_range']),
        layer_norm_eps=float(cfg['layer_norm_eps']),
        qkv_bias=bool(cfg['qkv_bias'])
    )

def setup_mor_model(model, cfg):
    """Set up MoR transformations and configurations"""
    # Convert dict to DictConfig for easier access
    if isinstance(cfg, dict):
        cfg = DictConfig(cfg)
    
    # Apply MoR transformations if enabled
    if cfg.mor.enable:
        print(f"Applying MoR transformations: type={cfg.mor.type}")
        
        if cfg.mor.type == 'expert':
            model.transform_layer_to_mor_expert(cfg)
            print("Applied expert choice MoR transformation")
        elif cfg.mor.type == 'token':
            model.transform_layer_to_mor_token(cfg)
            print("Applied token choice MoR transformation")
    
    # Set KV sharing configuration if enabled
    if cfg.kv_sharing.enable:
        print("Setting up KV sharing configuration")
        model.set_kv_sharing_config(cfg)
        print("KV sharing configuration applied")
    
    return model

def get_dtype_from_precision(precision_str):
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

def ensure_dtype_consistency(model, target_dtype):
    """Ensure all model parameters have the same dtype"""
    model = model.to(dtype=target_dtype)
    
    # Verify dtype consistency
    param_dtypes = set()
    for name, param in model.named_parameters():
        param_dtypes.add(param.dtype)
    
    print(f"Model parameter dtypes: {param_dtypes}")
    return model

def test_model(checkpoint_path, cfg, device='cuda'):
    """Test the MoR-ViT model with proper configuration and dtype handling"""
    
    # Determine target dtype from config
    target_dtype = get_dtype_from_precision(cfg.get('precision', 'fp32'))
    print(f"Target dtype: {target_dtype}")
    
    # Load validation dataset
    _, val_dataset = load_vision_dataset_from_config(cfg)
    
    # Add error handling for DataLoader
    try:
        val_loader = DataLoader(
            val_dataset, 
            batch_size=32,  # Reduced batch size for stability
            shuffle=False,
            num_workers=4 if os.cpu_count() > 4 else 2, 
            pin_memory=True
        )
        print(f"DataLoader created successfully with batch_size=32")
    except Exception as e:
        print(f"Error creating DataLoader: {e}")
        # Fallback with minimal settings
        val_loader = DataLoader(
            val_dataset, 
            batch_size=16, 
            shuffle=False, 
            num_workers=0
        )
        print("Using fallback DataLoader configuration")

    # Create model configuration from YAML
    config = create_config_from_yaml(cfg)
    print(f"Model config created: hidden_size={config.hidden_size}, "
          f"num_layers={config.num_hidden_layers}, "
          f"num_heads={config.num_attention_heads}")
    print(f"Layer norm eps: {config.layer_norm_eps} (type: {type(config.layer_norm_eps)})")
    
    # Initialize model with correct configuration
    model = MoRViTForImageClassification(config)
    print("Base MoRViTForImageClassification model initialized")
    
    # Set up MoR components
    model = setup_mor_model(model, cfg)
    
    # Move model to device first
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Model moved to device: {device}")
    
    # Load checkpoint weights
    checkpoint_loaded = False
    try:
        print(f"Loading checkpoint from: {checkpoint_path}")
        state_dict = load_file(checkpoint_path)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        if missing_keys:
            print(f"Missing keys ({len(missing_keys)}): {missing_keys[:5]}...")
        if unexpected_keys:
            print(f"Unexpected keys ({len(unexpected_keys)}): {unexpected_keys[:5]}...")
            
        # Check if critical components were loaded
        total_params = len(state_dict)
        loaded_params = total_params - len(missing_keys)
        print(f"Loaded {loaded_params}/{total_params} parameters ({loaded_params/total_params*100:.1f}%)")
        checkpoint_loaded = True
        
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        print("Proceeding with randomly initialized weights...")
        checkpoint_loaded = False
    
    # Ensure dtype consistency AFTER loading checkpoint
    print(f"Converting model to {target_dtype}")
    model = ensure_dtype_consistency(model, target_dtype)
    model.eval()
    
    # Enable mixed precision if using bfloat16
    use_autocast = target_dtype in [torch.float16, torch.bfloat16]
    autocast_dtype = target_dtype if use_autocast else torch.float32
    
    print(f"Using autocast: {use_autocast}, dtype: {autocast_dtype}")
    
    # Validation loop
    correct = 0
    total = 0
    total_loss = 0.0
    num_batches = 0
    
    print("Starting validation...")
    
    with torch.no_grad():
        try:
            for i, batch in enumerate(val_loader):
                # Handle different possible batch formats
                if isinstance(batch, dict):
                    if 'pixel_values' in batch:
                        inputs = batch['pixel_values']
                    elif 'image' in batch:
                        inputs = batch['image']
                    else:
                        print(f"Available batch keys: {list(batch.keys())}")
                        inputs = list(batch.values())[0]
                    
                    if 'labels' in batch:
                        labels = batch['labels']
                    elif 'label' in batch:
                        labels = batch['label']
                    else:
                        print(f"Available batch keys: {list(batch.keys())}")
                        labels = list(batch.values())[1]
                else:
                    # Handle tuple format (image, label)
                    inputs, labels = batch
                
                # Handle 4-channel images (convert RGBA to RGB)
                if inputs.shape[1] == 4:
                    inputs = inputs[:, :3, :, :]
                    print(f"Converted 4-channel image to 3-channel at batch {i}")
                
                # Ensure inputs are in correct format
                if inputs.dim() != 4:
                    print(f"Warning: Unexpected input shape {inputs.shape}")
                    continue
                
                # Convert inputs to target dtype and move to device
                inputs = inputs.to(device=device, dtype=target_dtype)
                labels = labels.to(device=device, dtype=torch.long)  # Labels should always be long
                
                # Use autocast for mixed precision
                if use_autocast and device.type == 'cuda':
                    with torch.autocast(device_type='cuda', dtype=autocast_dtype):
                        outputs = model(pixel_values=inputs, labels=labels)
                else:
                    outputs = model(pixel_values=inputs, labels=labels)
                
                # Calculate metrics (convert back to float32 for numerical stability)
                logits = outputs.logits.float()
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
                if outputs.loss is not None:
                    total_loss += outputs.loss.float().item()
                    num_batches += 1
                
                # Print progress every 50 batches (more frequent for debugging)
                if i % 50 == 0:
                    current_acc = correct / total if total > 0 else 0
                    current_loss = total_loss / num_batches if num_batches > 0 else 0
                    print(f"Batch {i}: Accuracy: {current_acc*100:.2f}%, "
                          f"Loss: {current_loss:.4f}, "
                          f"Processed: {total} samples")
                    
                    # Print tensor dtypes for first few batches
                    if i < 3:
                        print(f"  Input dtype: {inputs.dtype}, Labels dtype: {labels.dtype}")
                        print(f"  Output logits dtype: {outputs.logits.dtype}")
                
                # Quick test mode - stop after 100 batches for debugging
                if i >= 200:
                    print("Quick test mode: stopping after 100 batches")
                    break
                    
        except Exception as e:
            print(f"Error during validation: {e}")
            print(f"Last processed batch: {i if 'i' in locals() else 'None'}")
            import traceback
            traceback.print_exc()
            
            # Additional debugging information
            if 'inputs' in locals():
                print(f"Input shape: {inputs.shape}, dtype: {inputs.dtype}")
            if 'labels' in locals():
                print(f"Labels shape: {labels.shape}, dtype: {labels.dtype}")
            return
    
    # Final results
    if total > 0:
        accuracy = correct / total
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"\n=== FINAL RESULTS ===")
        print(f"Validation Accuracy: {accuracy * 100:.2f}%")
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Total samples processed: {total}")
        print(f"Correct predictions: {correct}")
        print(f"Checkpoint loaded: {checkpoint_loaded}")
        print(f"Model dtype: {target_dtype}")
        
        # Print MoR-specific metrics if available
        if hasattr(outputs, 'sampling_loss') and outputs.sampling_loss is not None:
            print(f"Sampling Loss: {outputs.sampling_loss.float().item():.4f}")
        if hasattr(outputs, 'sampling_acc') and outputs.sampling_acc is not None:
            print(f"Sampling Accuracy: {outputs.sampling_acc.float().item():.4f}")
        if hasattr(outputs, 'router_z_loss') and outputs.router_z_loss is not None:
            print(f"Router Z Loss: {outputs.router_z_loss.float().item():.4f}")
            
    else:
        print("No samples processed successfully")

if __name__ == "__main__":
    # Load configuration
    config_path = 'conf/pretrain/imagenet_vit_mor.yaml'
    
    try:
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
        
        # Convert string types to appropriate numeric types
        cfg = convert_yaml_types(cfg)
        
        print(f"Config loaded successfully from {config_path}")
        print(f"Model type: {cfg['model']}")
        print(f"Dataset: {cfg['dataset']}")
        print(f"MoR enabled: {cfg['mor']['enable']}")
        print(f"MoR type: {cfg['mor']['type']}")
        print(f"Precision: {cfg.get('precision', 'fp32')}")
        print(f"Layer norm eps: {cfg['layer_norm_eps']} (type: {type(cfg['layer_norm_eps'])})")
    except FileNotFoundError:
        print(f"Config file not found at: {config_path}")
        print("Please check the path and ensure the file exists.")
        exit(1)
    except Exception as e:
        print(f"Error loading config: {e}")
        exit(1)

    # Path to trained model checkpoint
    checkpoint_path = 'results/pretrain/vit_mor_imagenet1k_mor_pretrained/checkpoint-96000/model.safetensors'
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at: {checkpoint_path}")
        print("Please check the path or train a model first.")
        
        # List available checkpoints if results directory exists
        results_dir = 'results/pretrain'
        if os.path.exists(results_dir):
            print(f"\nAvailable checkpoints in {results_dir}:")
            for item in os.listdir(results_dir):
                item_path = os.path.join(results_dir, item)
                if os.path.isdir(item_path):
                    print(f"  - {item}/")
                    checkpoint_dir = os.path.join(item_path)
                    if os.path.exists(checkpoint_dir):
                        for checkpoint in os.listdir(checkpoint_dir):
                            if checkpoint.startswith('checkpoint-'):
                                print(f"    - {checkpoint}/")
        exit(1)
    
    print(f"Using checkpoint: {checkpoint_path}")
    
    # Run the test
    test_model(checkpoint_path, cfg)