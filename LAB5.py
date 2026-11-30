# ==============================================================================
# BSD3513 Introduction to Artificial Intelligence - Lab Report 5
# CPU-Based Image Classification Web App using PyTorch & Streamlit
# ==============================================================================

# Step 2: Import required libraries (Streamlit, PyTorch, Torchvision, PIL, Pandas)
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd

# Step 1: Configure page title and layout
st.set_page_config(
    page_title="ResNet-18 Image Classifier (CPU)",
    page_icon="🖼️",
    layout="centered"
)

# Step 3: Explicitly configure the application to run ONLY on CPU settings
device = torch.device("cpu")

# Step 4: Load pre-trained ResNet18 model and set to evaluation mode
# Using @st.cache_resource so the model is loaded only once for fast performance
@st.cache_resource
def load_resnet18_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)  # Ensure model stays on CPU
    model.eval()      # Set model to evaluation mode (disables dropout/batchnorm updates)
    preprocess = weights.transforms()           # Step 5: Recommended preprocessing transforms
    class_labels = weights.meta["categories"]   # Built-in 1,000 ImageNet class names
    return model, preprocess, class_labels

model, preprocess, labels = load_resnet18_model()

# --- User Interface Header ---
st.title("🖼️ Image Classification Web App")
st.write("Powered by **PyTorch Pre-trained ResNet-18** running on **CPU**.")
st.caption(f"Active Compute Device: `{str(device).upper()}`")

# Step 6: Design UI to allow users to upload an image file (JPG or PNG)
uploaded_file = st.file_uploader(
    "Upload an image for classification (JPG, JPEG, or PNG):",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Open the uploaded image and convert to 3-channel RGB format
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image on CPU..."):
        # Step 5 & Step 7: Apply preprocessing transforms and convert image into a tensor
        # preprocess() resizes, crops, converts to Tensor [3, 224, 224], and normalizes
        input_tensor = preprocess(image)