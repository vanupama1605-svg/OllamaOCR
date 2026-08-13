import streamlit as st
from ollama import chat
import tempfile
import os
import re

st.title("Text Extractor (glm-ocr)")

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded image", use_container_width=True)

    if st.button("Extract text"):
        # Save uploaded file to a temp path since ollama expects a file path
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        with st.spinner("Reading text..."):
            response = chat(
                model='glm-ocr',
                messages=[
                    {
                        'role': 'user',
                        'content': 'Please read and extract all the text visible in this image.',
                        'images': [tmp_path],
                    }
                ],
                options={
                        'repeat_penalty': 1.3,   # penalize repeated tokens (default is ~1.1)
                        'num_predict': 512,      # cap output length so it can't loop forever
                        'temperature': 0.1,      # lower randomness for OCR-style tasks
                        },
            )

        os.remove(tmp_path)

        st.subheader("Extracted Text")    
        ##st.write(response['message']['content'])

        def dedupe_repeated_text(text):
            # Collapse exact repeated whole-text duplicates (e.g. text printed twice back to back)
            half = len(text) // 2
            if text[:half].strip() == text[half:].strip():
                return text[:half].strip()
            return text

        extracted = dedupe_repeated_text(response['message']['content'])
        st.write(extracted)


        
      