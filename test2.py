import os
import torch
from torch.utils.data import DataLoader
from vision_dataset.load_dataset1 import load_vision_dataset_from_config
from model.mor_model.modeling_vit import ViTConfig, MoRViTForImageClassification
from safetensors.torch import load_file

def inspect_checkpoint_structure(checkpoint_path):
    """Inspect the structure of the checkpoint to understand the architecture"""
    state_dict = load_file(checkpoint_path)
    
    print("=== Checkpoint Structure Analysis ===")
    encoder_layers = set()
    for key in state_dict.keys():
        if 'model.encoder.' in key:
            parts = key.split('.')
            if len(parts) > 3:
                layer_num = parts[2]
                encoder_layers.add(layer_num)
    
    print(f"Found encoder layers: {sorted(encoder_layers)}")
    
    # Check if it's MoR architecture
    mor_keys = [k for k in state_dict.keys() if 'mor_router' in k]
    if mor_keys:
        print(f"This is a MoR model with {len(mor_keys)} MoR layers")
        
    # Check block structure
    block_keys = [k for k in state_dict.keys() if '.block.' in k]
    if block_keys:
        block_nums = set()
        for key in block_keys[:10]:  # Check first 10
            parts = key.split('.')
            for i, part in enumerate(parts):
                if part == 'block' and i+1 < len(parts):
                    block_nums.add(parts[i+1])
        print(f"Found block structure with blocks: {sorted(block_nums)}")
    
    return state_dict

def create_correct_config_from_checkpoint(checkpoint_path):
    """Create the correct configuration based on checkpoint structure"""
    state_dict = load_file(checkpoint_path)
    
    # Detect number of layers
    encoder_layers = set()
    for key in state_dict.keys():
        if 'model.encoder.' in key and key.count('.') >= 3:
            parts = key.split('.')
            if parts[2].isdigit():
                encoder_layers.add(int(parts[2]))
    
    num_layers = max(encoder_layers) + 1 if encoder_layers else 12
    
    # Check if MoR layers exist
    mor_layers = set()
    for key in state_dict.keys():
        if 'mor_router' in key:
            parts = key.split('.')
            layer_idx = int(parts[2])
            mor_layers.add(layer_idx)
    
    print(f"Detected {num_layers} layers total")
    print(f"MoR layers detected at positions: {sorted(mor_layers)}")
    
    # Create config based on detection
    # config = ViTConfig(
    #     image_size=224,
    #     patch_size=16,
    #     num_labels=1000,
    #     hidden_size=384,
    #     num_hidden_layers=8,
    #     num_attention_heads=6,
    #     intermediate_size=1536
    # )
    config = ViTConfig(
            image_size=224,
            patch_size=16,
            num_channels=3,
            num_labels=1000,
            hidden_size=768,           # ViT-Base uses 768, not 384
            num_hidden_layers=12,      # ViT-Base uses 12 layers, not 8  
            num_attention_heads=12,    # ViT-Base uses 12 heads, not 6
            intermediate_size=3072,    # ViT-Base uses 3072 (4 * 768), not 1536
            hidden_act="gelu",
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            initializer_range=0.02,
            layer_norm_eps=1e-12,
            qkv_bias=True,
        )

    
    return config, mor_layers

def test_model(checkpoint_path, cfg, device='cuda'):
    # First inspect the checkpoint
    print("Inspecting checkpoint structure...")
    inspect_checkpoint_structure(checkpoint_path)
    
    # Load validation dataset
    _, val_dataset = load_vision_dataset_from_config(cfg)
    
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,
                            num_workers=8, pin_memory=True)

    # Create correct model configuration based on checkpoint
    config, mor_layers = create_correct_config_from_checkpoint(checkpoint_path)
    
    print(f"Creating model with config: {config}")
    # model = MoRViTForImageClassification(config)
    model =  MoRViTForImageClassification.from_pretrained('google/vit-base-patch16-224', num_labels=1000, test=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    # Load checkpoint with better error handling
    try:
        state_dict = load_file(checkpoint_path)
        
        # Option 1: Try direct loading first
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        # If too many missing keys, the architectures don't match
        if len(missing_keys) > 50:  # Threshold for significant mismatch
            print(f"\nWARNING: Large architecture mismatch!")
            print(f"Missing keys: {len(missing_keys)}")
            print(f"Unexpected keys: {len(unexpected_keys)}")
            
            # Option 2: Try to create a mapping for compatible weights
            model_state = model.state_dict()
            compatible_weights = {}
            
            # Map compatible weights (skip MoR-specific layers for now)
            for model_key in model_state.keys():
                # Try to find matching weights in checkpoint
                if model_key in state_dict:
                    compatible_weights[model_key] = state_dict[model_key]
                    print(f"✓ Loaded: {model_key}")
                else:
                    # Try alternative key patterns
                    alt_keys = []
                    
                    # For standard transformer layers, try different naming patterns
                    if 'encoder.' in model_key:
                        parts = model_key.split('.')
                        # Try with block.0 pattern (first block of MoR)
                        alt_key1 = model_key.replace('encoder.', 'encoder.').replace('.attention.', '.block.0.attention.')
                        alt_key2 = model_key.replace('encoder.', 'encoder.').replace('.intermediate.', '.block.0.intermediate.')
                        alt_key3 = model_key.replace('encoder.', 'encoder.').replace('.layernorm_', '.block.0.layernorm_')
                        alt_keys.extend([alt_key1, alt_key2, alt_key3])
                    
                    found = False
                    for alt_key in alt_keys:
                        if alt_key in state_dict:
                            compatible_weights[model_key] = state_dict[alt_key]
                            print(f"✓ Mapped: {model_key} <- {alt_key}")
                            found = True
                            break
                    
                    if not found:
                        print(f"✗ No match: {model_key}")
            
            # Load the compatible weights
            model.load_state_dict(compatible_weights, strict=False)
            print(f"Loaded {len(compatible_weights)}/{len(model_state)} weights")
        else:
            print(f"Model loaded successfully!")
            print(f"Missing keys: {len(missing_keys)}")
            print(f"Unexpected keys: {len(unexpected_keys)}")
            
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        print("The checkpoint architecture doesn't match the model.")
        print("You may need to:")
        print("1. Use the correct model architecture that matches your checkpoint")
        print("2. Or retrain with the current architecture")
        return

    # Run validation
    correct = 0
    total = 0

    with torch.no_grad():
        try:
            for i, batch in enumerate(val_loader):
                # Handle batch format
                if isinstance(batch, dict):
                    inputs = batch.get('pixel_values', batch.get('image', list(batch.values())[0]))
                    labels = batch.get('labels', batch.get('label', list(batch.values())[1]))
                else:
                    inputs, labels = batch
                
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # Handle 4-channel images if any remain
                if inputs.shape[1] == 4:
                    inputs = inputs[:, :3, :, :]
                
                outputs = model(pixel_values=inputs)
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
                if i % 100 == 0:
                    current_acc = (correct / total * 100) if total > 0 else 0
                    print(f"Batch {i}: Correct: {correct}, Total: {total}, Acc: {current_acc:.2f}%")
                    
        except Exception as e:
            print(f"Error during validation: {e}")
            import traceback
            traceback.print_exc()
            return
            
    if total > 0:
        accuracy = correct / total
        print(f"\nFinal Validation Accuracy: {accuracy * 100:.2f}%")
        print(f"Total samples processed: {total}")
    else:
        print("No samples processed successfully")

if __name__ == "__main__":
    import yaml

    try:
        with open('conf/pretrain/imagenet_vit_mor.yaml', 'r') as f:
            cfg = yaml.safe_load(f)
        print("Config loaded successfully")
    except Exception as e:
        print(f"Error loading config: {e}")
        exit(1)

    checkpoint_path = 'results/pretrain/vit_mor_imagenet1k_mor_pretrained/checkpoint-22000/model.safetensors'
    
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at: {checkpoint_path}")
        exit(1)

    test_model(checkpoint_path, cfg)