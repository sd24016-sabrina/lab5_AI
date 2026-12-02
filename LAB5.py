# Lab 5 - Image classification with ResNet18 (CPU only)
import time

import streamlit as st
import torch
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from torchvision import models
from torchvision.models import ResNet18_Weights

# step 1: page setup
st.set_page_config(page_title="ResNet18 Image Classifier", layout="wide")

# step 3: cpu only
device = torch.device("cpu")


# step 4 and 5: load pretrained resnet18 and its transforms
@st.cache_resource
def load_model():
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    preprocess = weights.transforms()   # resize 256, crop 224, normalize
    labels = weights.meta["categories"]
    return model, preprocess, labels


model, preprocess, labels = load_model()

st.title("Image Classification using ResNet18")
st.write("Upload an image and the model will predict the top 5 classes (ImageNet, 1000 classes). Runs on CPU.")

# step 6: upload
file = st.file_uploader("Choose an image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Please upload an image first.")
else:
    image = Image.open(file).convert("RGB")

    # step 7: image -> tensor -> model (no gradient)
    x = preprocess(image).unsqueeze(0)      # shape [1, 3, 224, 224]
    start = time.time()
    with torch.no_grad():
        output = model(x)
    t = (time.time() - start) * 1000

    # step 8: softmax and top 5
    probs = F.softmax(output, dim=1)[0]
    top_p, top_i = torch.topk(probs, 5)

    df = pd.DataFrame({
        "Class": [labels[i] for i in top_i.tolist()],
        "Probability (%)": [round(p * 100, 2) for p in top_p.tolist()],
    })

    # confidence level based on top 1 probability
    best = top_p[0].item()
    if best >= 0.7:
        level = "High"
    elif best >= 0.4:
        level = "Moderate"
    else:
        level = "Low"

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded image")
        st.image(image, caption=f"Size: {image.size[0]} x {image.size[1]}")

    with col2:
        st.subheader("Top 5 predictions")
        st.write(f"Top 1: **{df['Class'][0]}** ({best * 100:.2f}%) - confidence: **{level}**")
        if level == "Low":
            st.warning("Confidence is low. The image may have many objects or the object is not in ImageNet.")
        st.dataframe(df, hide_index=True)

        # step 9: bar chart
        st.bar_chart(df.set_index("Class"))

    # process path
    with st.expander("Process path and model info"):
        st.write("Image -> RGB -> resize 256 -> center crop 224 -> normalize -> tensor [1, 3, 224, 224]"
                 " -> ResNet18 -> 1000 scores -> softmax -> top 5")
        st.write(f"Input tensor shape: {tuple(x.shape)}")
        st.write(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
        st.write(f"Inference time (CPU): {t:.1f} ms")
