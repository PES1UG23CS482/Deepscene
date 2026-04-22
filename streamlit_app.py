"""Streamlit UI for DeepScene — run the insertion pipeline on an uploaded image.

Usage (from project root):
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import io

import numpy as np
import streamlit as st
from PIL import Image

from config import PipelineConfig, apply_runtime_profile
from pipeline import ScenePipeline

st.set_page_config(page_title="DeepScene", layout="wide")
st.title("DeepScene")
st.caption("Insert objects into a scene image using the full pipeline (SAM, depth, diffusion).")

uploaded = st.file_uploader("Scene image", type=["png", "jpg", "jpeg", "webp"])
prompt = st.text_input("Objects to insert (comma-separated)", "a wooden chair")
col_a, col_b, col_c = st.columns(3)
with col_a:
    profile = st.selectbox("Profile", ["balanced", "fast", "max_quality"], index=0)
with col_b:
    seed = st.number_input("Seed", value=42, step=1)
with col_c:
    device_in = st.text_input("Device (optional)", placeholder="auto")

if st.button("Run pipeline", type="primary"):
    if not uploaded:
        st.warning("Upload an image first.")
    else:
        raw = uploaded.read()
        img = np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)

        cfg = PipelineConfig()
        d = device_in.strip()
        if d:
            cfg.device.device = d
        cfg.seed = int(seed)
        cfg.runtime_profile = profile  # type: ignore[assignment]
        apply_runtime_profile(cfg)

        with st.spinner("Running pipeline (first run may download model weights)..."):
            pipe = ScenePipeline(cfg)
            result = pipe.run(img, prompt, seed=int(seed))

        c1, c2 = st.columns(2)
        c1.image(img, caption="Original", use_container_width=True)
        c2.image(result.image, caption="Output", use_container_width=True)

        st.subheader("Result")
        st.write(f"Any object inserted: **{result.any_object_inserted}**")
        for o in result.objects:
            st.write(
                f"- **{o.object_name}**: gen_diff={o.generation_diff:.1f}, "
                f"ok={o.generation_ok}, depth={o.depth_at_placement:.3f}"
            )

        out_bytes = io.BytesIO()
        Image.fromarray(result.image).save(out_bytes, format="PNG")
        st.download_button(
            label="Download output PNG",
            data=out_bytes.getvalue(),
            file_name="deepscene_output.png",
            mime="image/png",
        )
