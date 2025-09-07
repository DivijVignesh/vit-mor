import os
import torch
from torch.utils.data import DataLoader
from vision_dataset.load_dataset1 import load_vision_dataset_from_config
from model.mor_model.modeling_vit import ViTConfig, MoRViTForImageClassification
from safetensors.torch import load_file

def test_model(checkpoint_path, cfg, device='cuda'):
    # Load validation dataset
    _, val_dataset = load_vision_dataset_from_config(cfg)
    
    # Add error handling for DataLoader
    try:
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,
                                num_workers=8, pin_memory=True)  # Set num_workers=0 for debugging
    except Exception as e:
        print(f"Error creating DataLoader: {e}")
        # Fallback with minimal settings
        val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=8)

    # Prepare model
    # config = ViTConfig(
    #     image_size=224,
    #     patch_size=16,
    #     num_labels=1000, #11821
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
    # model = MoRViTForImageClassification(config)
    model =  MoRViTForImageClassification.from_pretrained('google/vit-base-patch16-224', num_labels=1000, test=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    # Load safetensors checkpoint weights
    try:
        state_dict = load_file(checkpoint_path)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    correct = 0
    total = 0

    with torch.no_grad():
        try:
            for i, batch in enumerate(val_loader):
                # Handle different possible batch formats
                if isinstance(batch, dict):
                    if 'pixel_values' in batch:
                        inputs = batch['pixel_values'].to(device)
                    elif 'image' in batch:
                        inputs = batch['image'].to(device)
                    else:
                        # Print available keys for debugging
                        print(f"Available batch keys: {list(batch.keys())}")
                        inputs = list(batch.values())[0].to(device)
                    
                    if 'labels' in batch:
                        labels = batch['labels'].to(device)
                    elif 'label' in batch:
                        labels = batch['label'].to(device)
                    else:
                        # Print available keys for debugging
                        print(f"Available batch keys: {list(batch.keys())}")
                        labels = list(batch.values())[1].to(device)
                else:
                    # Handle tuple format (image, label)
                    inputs, labels = batch
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                
                # Handle 4-channel images (convert RGBA to RGB)
                if inputs.shape[1] == 4:
                    inputs = inputs[:, :3, :, :]  # Keep only RGB channels, drop alpha
                    print(f"Converted 4-channel image to 3-channel at batch {i}")
                
                # Ensure inputs are in correct format
                if inputs.dim() != 4:
                    print(f"Warning: Unexpected input shape {inputs.shape}")
                    continue
                
                outputs = model(pixel_values=inputs)
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
                # Print progress every 100 batches
                if i % 100 == 0:
                    print(f"Batch {i}: Correct: {correct}, Total: {total}")
                    
        except Exception as e:
            print(f"Error during validation: {e}")
            print(f"Last processed batch: {i if 'i' in locals() else 'None'}")
            import traceback
            traceback.print_exc()
            return
            
    if total > 0:
        accuracy = correct / total
        print(f"Validation Accuracy: {accuracy * 100:.2f}%")
    else:
        print("No samples processed successfully")

if __name__ == "__main__":
    import yaml

    # Load your training/eval config yaml
    try:
        with open('conf/pretrain/imagenet_vit_mor.yaml', 'r') as f:
            cfg = yaml.safe_load(f)
        print("Config loaded successfully")
    except FileNotFoundError:
        print("Config file not found. Please check the path.")
        exit(1)
    except Exception as e:
        print(f"Error loading config: {e}")
        exit(1)

    # Path to your trained model checkpoint
    checkpoint_path = 'results/pretrain/vit_mor_imagenet1k_mor_pretrained/checkpoint-3000/model.safetensors'
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at: {checkpoint_path}")
        exit(1)

    test_model(checkpoint_path, cfg)