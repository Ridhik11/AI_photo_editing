import gradio as gr
import numpy as np
from PIL import Image
import torch
from transformers import SamModel, SamProcessor
from diffusers import AutoPipelineForInpainting

# Load SAM (Segment Anything Model) and Processor
print("Loading Segment Anything Model (SAM).")
sam_model = SamModel.from_pretrained("facebook/sam-vit-base")
sam_processor = SamProcessor.from_pretrained("facebook/sam-vit-base")

# Set device to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
sam_model.to(device)

# Load inpainting diffusion model
print("Loading Inpainting Diffusion Model... This can take a few minutes.")
inpaint_pipeline = AutoPipelineForInpainting.from_pretrained(
    "runwayml/stable-diffusion-inpainting", torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
inpaint_pipeline.to(device)
print("Models loaded successfully!")

# Store original image and mask globally
original_image_global = None
current_mask_global = None

def get_sam_mask(image: Image.Image, point_coords: list, invert_mask: bool):
    """
    Generates a segmentation mask based on a user-clicked point on the image.
    The mask is then used to create a visual overlay and stored globally.
    """
    global original_image_global, current_mask_global
    original_image_global = image.copy()
    
    # Check if a point was actually clicked
    if not point_coords:
        return image, "Please click on an object in the image to generate a mask."

    input_points = np.array([point_coords])
    
    # Process image and points with SAM processor
    inputs = sam_processor(image, input_points=input_points, return_tensors="pt").to(device)
    
    # Generate the mask with the SAM model
    with torch.no_grad():
        outputs = sam_model(**inputs)

    # Post-process the masks to get the final segmentation
    masks = sam_processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
    )

    if not masks or not masks[0]['segmentation']:
        print("No mask found for the clicked point.")
        current_mask_global = None
        return image, "No object detected. Try clicking on a more prominent feature."

    # Select the mask with the highest IoU score
    best_mask_idx = np.argmax([m['predicted_iou'] for m in masks[0]])
    selected_mask = masks[0][best_mask_idx]['segmentation']

    if selected_mask.ndim == 3:
        selected_mask = selected_mask.squeeze(0)

    # Store the selected mask globally
    current_mask_global = selected_mask

    # Create a red overlay for visualization purposes
    overlay = Image.new('RGBA', image.size, (0, 0, 0, 0))
    red_mask = Image.fromarray(np.zeros_like(selected_mask, dtype=np.uint8))
    red_mask[selected_mask] = 255
    overlay.paste(Image.new('RGBA', image.size, (255, 0, 0, 100)), mask=red_mask)

    masked_image_display = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    status_message = "Mask generated! Review and refine if needed, then generate."
    return masked_image_display, status_message

def generate_image(
    prompt: str,
    negative_prompt: str,
    change_subject: bool
):
    """
    Generates a new image using an inpainting diffusion model, based on the global
    image, mask, and user-provided prompts.
    """
    if original_image_global is None or current_mask_global is None:
        return None, "Please upload an image and click on an object first to generate a mask."

    final_mask = current_mask_global
    
    # Prepare the mask for the inpainting model: white pixels define the area to be replaced.
    if change_subject:
        # If changing the subject, the subject itself is the area to be replaced.
        mask_for_inpainting_np = final_mask.astype(np.uint8) * 255
    else:
        # If changing the background, the inverse of the subject mask is the area to be replaced.
        mask_for_inpainting_np = np.logical_not(final_mask).astype(np.uint8) * 255

    mask_image_pil = Image.fromarray(mask_for_inpainting_np)

    try:
        # Run the inpainting pipeline with user prompts and the prepared mask
        generated_image = inpaint_pipeline(
            prompt=prompt,
            image=original_image_global,
            mask_image=mask_image_pil,
            negative_prompt=negative_prompt
        ).images[0]
        return generated_image, "Image generated successfully!"
    except Exception as e:
        return None, f"Error during image generation: {e}"

# Build Gradio interface for user interaction
with gr.Blocks() as demo:
    gr.Markdown(
        """
        # 🎭 Image Background/Subject Swapper with SAM & Diffusion 🎨
        Upload an image, click on the object you want to segment, and then tell the AI what to generate!
        You can either swap the background or the subject.
        """
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload your image and click on the object", tool="select")
            status_output = gr.Textbox(label="Status", interactive=False)
            
            # Use a state variable to store the clicked point
            selected_point = gr.State(value=None)
            
            # Update the state variable with the clicked coordinates
            image_input.select(
                fn=lambda evt: evt.index,
                inputs=None,
                outputs=[selected_point],
                queue=False
            )
            
            mask_button = gr.Button("Generate Mask (after clicking on object)")
            
            change_mode = gr.Radio(
                ["Change Background", "Change Subject"],
                label="What do you want to change?",
                value="Change Background"
            )
            
            prompt_text = gr.Textbox(label="Describe the new content (e.g., 'a lush forest', 'a golden retriever')", placeholder="A mystical cloud forest")
            negative_prompt_text = gr.Textbox(label="Negative Prompt (optional, e.g., 'blurry, bad quality')", placeholder="ugly, deformed, blurry")
            
            generate_button = gr.Button("Generate New Image")

        with gr.Column():
            image_output = gr.Image(type="pil", label="Result")

    # Connect Gradio buttons to functions
    mask_button.click(
        # The lambda function now correctly passes the image, the selected point, and the change_mode state.
        fn=lambda img, pt, mode: get_sam_mask(img, pt, mode == "Change Subject"),
        inputs=[image_input, selected_point, change_mode],
        outputs=[image_output, status_output]
    )

    generate_button.click(
        fn=generate_image,
        inputs=[prompt_text, negative_prompt_text, change_mode == "Change Subject"],
        outputs=[image_output, status_output]
    )

demo.launch(debug=True)
