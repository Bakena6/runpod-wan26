"""RunPod Serverless Handler for Wan 2.6 Video Generation with LoRA support."""
import runpod
import torch
import os
import base64
import tempfile
from io import BytesIO

# Global model - loaded once, reused across requests
PIPE = None

def load_model():
    """Load Wan 2.6 pipeline once at worker startup."""
    global PIPE
    if PIPE is not None:
        return PIPE

    from diffusers import WanImageToVideoPipeline, WanPipeline

    model_id = os.environ.get("MODEL_ID", "Wan-AI/Wan2.6-T2V-14B-Diffusers")
    model_path = os.environ.get("MODEL_PATH", f"/runpod-volume/models/{model_id}")

    # Check if model is on volume, otherwise download
    if os.path.exists(model_path):
        print(f"Loading model from disk: {model_path}")
        source = model_path
    else:
        print(f"Downloading model: {model_id}")
        source = model_id

    mode = os.environ.get("MODE", "t2v")

    if mode == "i2v":
        PIPE = WanImageToVideoPipeline.from_pretrained(
            source, torch_dtype=torch.bfloat16
        ).to("cuda")
    else:
        PIPE = WanPipeline.from_pretrained(
            source, torch_dtype=torch.bfloat16
        ).to("cuda")

    # Enable memory optimizations
    PIPE.enable_model_cpu_offload()

    print(f"Model loaded! Mode: {mode}")
    return PIPE


def handler(event):
    """Handle video generation request."""
    pipe = load_model()
    input_data = event["input"]

    prompt = input_data.get("prompt", "")
    negative_prompt = input_data.get("negative_prompt", "ugly, blurry, low quality")
    num_frames = input_data.get("num_frames", 81)
    num_inference_steps = input_data.get("num_inference_steps", 30)
    guidance_scale = input_data.get("guidance_scale", 5.0)
    width = input_data.get("width", 720)
    height = input_data.get("height", 480)

    # LoRA support
    lora_path = input_data.get("lora_path", "")
    lora_scale = input_data.get("lora_scale", 1.0)

    if lora_path:
        try:
            pipe.load_lora_weights(lora_path)
            pipe.fuse_lora(lora_scale=lora_scale)
            print(f"LoRA loaded: {lora_path}")
        except Exception as e:
            print(f"LoRA error: {e}")

    # Image input for I2V
    image = None
    if input_data.get("image_base64"):
        from PIL import Image
        img_data = base64.b64decode(input_data["image_base64"])
        image = Image.open(BytesIO(img_data)).convert("RGB")

    # Generate
    print(f"Generating: {prompt[:80]}...")

    gen_kwargs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "num_frames": num_frames,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "width": width,
        "height": height,
    }

    if image is not None:
        gen_kwargs["image"] = image

    output = pipe(**gen_kwargs)

    # Export video
    from diffusers.utils import export_to_video
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        video_path = f.name

    export_to_video(output.frames[0], video_path, fps=24)

    # Read and encode
    with open(video_path, "rb") as f:
        video_base64 = base64.b64encode(f.read()).decode()

    os.unlink(video_path)
    file_size = len(video_base64) * 3 / 4 / 1024 / 1024

    # Unload LoRA if was loaded
    if lora_path:
        try:
            pipe.unfuse_lora()
            pipe.unload_lora_weights()
        except:
            pass

    print(f"Done! Video: {file_size:.1f}MB")

    return {
        "video_base64": video_base64,
        "frames": num_frames,
        "size_mb": round(file_size, 1),
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
