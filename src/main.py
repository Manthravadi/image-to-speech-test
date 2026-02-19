import torch
import pillow_avif
from transformers import pipeline
from PIL import Image
import scipy
from scipy.io import wavfile
import subprocess
import numpy as np

def choose_image():
    image_options = {
        "1": ("Windows Wallpaper", "images/windows-wallpaper.webp"),
        "2": ("Adorable Anime Dog", "images/adorable-anime-dog.avif")
    }

    print("\nChoose an image:")
    for key, (label, _) in image_options.items():
        print(f"{key}) {label}")

    choice = input("Enter option: ").strip()

    if choice in image_options:
        return Image.open(image_options[choice][1])
    else:
        raise ValueError("Invalid option selected.")



chosen_image = choose_image()

# Not working for my anime style image, failing for windows wallpaper
# image_segmentation = pipeline(
#     task="object-detection",
#     model="facebook/detr-resnet-50"
# )
# detection = image_segmentation(chosen_image, threshold=0.5)

captioner = pipeline(
    task="image-text-to-text",
    model="Salesforce/blip-image-captioning-base",
)
# caption = captioner({"images": chosen_image, "text": "Describe this image."})[0]["generated_text"]

# Adding kwargs due to terminal output
# Both `max_new_tokens` (=60) and `max_length`(=20) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
# Total length = input tokens + generated tokens. Need to remember this. num_beams will give better captions. Need to test this value

# Working 

caption = captioner(
    {"images": chosen_image, "text": ""},
    generate_kwargs={"max_new_tokens": 50, "num_beams": 5}
)[0]["generated_text"]
# Weird :/ it is repeating that Describe this image. 
caption = caption.replace("Describe this image.", "").strip()

text = f"Here is a description of the image: {caption}."
print(text)


print(caption)

speech_audio = pipeline(
    task="text-to-audio",
    model="suno/bark-small",
)

gen_audio = speech_audio(text)

audio = np.asarray(gen_audio["audio"]).squeeze()
sr = int(gen_audio["sampling_rate"])

if audio.dtype != np.int16:
    audio = np.clip(audio, -1.0, 1.0)
    audio = (audio * 32767).astype(np.int16)

wavfile.write("output_audio.wav", rate=sr, data=audio)


subprocess.run(["afplay","output_audio.wav"], check=False)