import streamlit as st
from io import BytesIO
from PIL import Image
import os
from utils import load_model, generate_images

st.set_page_config(page_title="AI Image Generator", layout="centered")

st.title("🖼️ AI Image Generation — Stable Diffusion")

prompt = st.text_area(
    "Enter your prompt",
    height=120,
    value="a mountain landscape at sunrise painted in watercolor style"
)
num_images = st.slider("Number of images", 1, 4, 1)
steps = st.slider("Inference steps", 10, 75, 30)
guidance = st.slider("Guidance scale", 1.0, 20.0, 7.5)
seed = st.number_input("Seed (-1 for random)", value=-1, step=1)
model_dir = st.text_input(
    "Model path or Hugging Face repo id",
    value="runwayml/stable-diffusion-v1-5"
)

col1, col2 = st.columns([1, 3])
with col1:
    device_choice = st.selectbox("Device", options=["cuda", "cpu"])
with col2:
    generate_btn = st.button("Generate Image")

# Create output folder if not exists
os.makedirs("output_images", exist_ok=True)

if generate_btn:
    if not prompt.strip():
        st.error("Please enter a prompt.")
    else:
        with st.spinner("⏳ Generating image... please wait..."):
            model = load_model(model_dir, device_choice)
            images = generate_images(model, prompt, num_images, steps, guidance, seed, device_choice)

            for i, img in enumerate(images, start=1):
                st.image(img, caption=f"Result #{i}", use_column_width=True)

                # Save image locally
                file_path = f"output_images/generated_{i}.png"
                img.save(file_path)

                # Prepare for download
                buffered = BytesIO()
                img.save(buffered, format="PNG")

                st.download_button(
                    label=f"⬇️ Download #{i}",
                    data=buffered.getvalue(),
                    file_name=f"generated_{i}.png",
                    mime="image/png"
                )

        st.success("✅ Image(s) generated successfully! Check the 'output_images' folder.")
