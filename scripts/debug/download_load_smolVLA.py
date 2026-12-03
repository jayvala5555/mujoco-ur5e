import time
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

model_name = "lerobot/smolvla_base"

print("=" * 55)
print("Loading pretrained SmolVLA:", model_name)
print("Device: CPU (temporary verification only)")
print("=" * 55)

start = time.time()

policy = SmolVLAPolicy.from_pretrained(model_name)
policy.eval()

elapsed = time.time() - start

total_params = sum(p.numel() for p in policy.parameters())  
trainable_params = sum(
    p.numel() for p in policy.parameters() if p.requires_grad
)

print("\n========== MODEL LOADED ==========")
print("Model:", model_name)
print("Parameters:", f"{total_params:,}")
print("Trainable parameters:", f"{trainable_params:,}")
print("Loading time:", f"{elapsed:.1f} seconds")
print("Device:", next(policy.parameters()).device)
print("Configuration:")
print("  Chunk size:", policy.config.chunk_size)
print("  Action steps:", policy.config.n_action_steps)
print("  Max state dimension:", policy.config.max_state_dim)
print("  Max action dimension:", policy.config.max_action_dim)
print("==================================")