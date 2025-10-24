import torch
from diffusers import StableDiffusionPipeline

def load_model(model_dir, device_choice):
    if device_choice == "cuda" and torch.cuda.is_available():
        dtype = torch.float16
        device = "cuda"
    else:
        dtype = torch.float32
        device = "cpu"

    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        safety_checker=None
    ).to(device)

    return pipe


def generate_images(pipe, prompt, num_images, steps, guidance, seed, device):
    if seed == -1:
        generator = None
    else:
        generator = torch.Generator(device=device).manual_seed(int(seed))

    result = pipe(
        [prompt] * num_images,
        num_inference_steps=steps,
        guidance_scale=float(guidance),
        generator=generator
    )

    return result.images
