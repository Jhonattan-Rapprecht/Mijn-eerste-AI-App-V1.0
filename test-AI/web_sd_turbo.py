import gradio as gr
from diffusers import StableDiffusionPipeline
import torch

# Load model
device = "cpu"  # Codespaces has no GPU
pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float32
).to(device)

def generate(prompt):
    image = pipe(prompt, num_inference_steps=1, guidance_scale=0.0).images[0]
    return image

# Gradio interface
demo = gr.Interface(
    fn=generate,
    inputs=gr.Textbox(label="Enter your prompt", placeholder="A futuristic city in the clouds"),
    outputs=gr.Image(type="pil"),
    title="Stable Diffusion Turbo - Codespaces",
    description="Type a prompt and get an AI-generated image."
)

demo.launch(server_name="0.0.0.0", server_port=7860)
