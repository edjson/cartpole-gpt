"""
PyTorch → ONNX converter for TransformerModel (cartpole)
For Simulink integration
"""

import torch
import argparse
from pathlib import Path

def convert_pt_to_onnx(checkpoint_path, output_path, n_dims=5, n_embd=256, n_layer=12, n_head=8, seq_length=128):
    """
    Convert trained .pt model to ONNX for Simulink.
    
    Args:
        checkpoint_path (str): Path to .pt checkpoint
        output_path (str): Path to save .onnx file
        n_dims (int): State dimension (5 for cartpole)
        n_embd (int): Embedding dimension (256)
        n_layer (int): Number of transformer layers (12)
        n_head (int): Number of attention heads (8)
        seq_length (int): Sequence length for dummy input (128)
    """
    
    print(f"🔧 Loading model from {checkpoint_path}")
    
    # Import model class from checkpoint directory
    checkpoint_dir = Path(checkpoint_path).parent
    import sys
    sys.path.insert(0, str(checkpoint_dir))
    from models_cartpole import TransformerModel
    
    # Build model with config
    model = TransformerModel(
        n_dims=n_dims,
        n_positions=1024,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head
    )
    model.eval()
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    
    # Strip "module." prefix (from DistributedDataParallel)
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    
    print(f"✓ Model loaded")
    
    # Create dummy inputs
    dummy_xs = torch.randn(1, seq_length, n_dims)  # [batch=1, seq_len, state_dim=5]
    # ys: [batch, seq_len, 2] where [:,:,0] = control (float), [:,:,1] = switch_label (0, 1, or 2)
    dummy_control = torch.randn(1, seq_length, 1)
    dummy_switch = torch.randint(0, 3, (1, seq_length, 1)).float()  # Valid indices: 0, 1, 2
    dummy_ys = torch.cat([dummy_control, dummy_switch], dim=-1)
    
    print(f"\n📊 Dummy inputs:")
    print(f"  xs (states): {dummy_xs.shape}")
    print(f"  ys (controls): {dummy_ys.shape}")
    
    # Export to ONNX
    print(f"\n⏳ Exporting to ONNX (this may take ~30s)...")
    torch.onnx.export(
        model,
        (dummy_xs, dummy_ys),
        output_path,
        input_names=["states", "controls"],
        output_names=["control_pred", "state_pred", "switch_logits"],
        dynamic_axes={
            "states": {0: "batch", 1: "seq_len"},
            "controls": {0: "batch", 1: "seq_len"},
            "control_pred": {0: "batch", 1: "seq_len"},
            "state_pred": {0: "batch", 1: "seq_len"},
            "switch_logits": {0: "batch", 1: "seq_len"},
        },
        opset_version=14,
        do_constant_folding=True,
        verbose=False,
    )
    
    print(f"\n✓ Export complete: {output_path}")
    print(f"\n📋 Output tensor shapes:")
    print(f"  control_pred: [batch, seq_len, 1]")
    print(f"  state_pred: [batch, seq_len, 5]")
    print(f"  switch_logits: [batch, seq_len, 3]")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--output", type=str, default="cartpole_transformer.onnx", help="Output ONNX path")
    parser.add_argument("--seq_length", type=int, default=128, help="Sequence length for dummy input")
    
    args = parser.parse_args()
    
    convert_pt_to_onnx(
        args.checkpoint,
        args.output,
        n_dims=5,
        n_embd=256,
        n_layer=12,
        n_head=8,
        seq_length=args.seq_length,
    )
