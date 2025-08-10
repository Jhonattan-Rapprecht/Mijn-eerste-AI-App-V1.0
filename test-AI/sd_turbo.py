from diffusers import StableDiffusionPipeline
import torch

# Use CPU
device = "cpu"

# Load the Turbo model (small & fast)
pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float32
)

pipe = pipe.to(device)

# Prompt
prompt = "a futuristic cyberpunk city, neon lights, cinematic"

# Generate (SD-Turbo can do 1-step generation)
image = pipe(prompt, num_inference_steps=1, guidance_scale=0.0).images[0]

# Save image
image.save("turbo_output.png")

print("Image saved as turbo_output.png")
