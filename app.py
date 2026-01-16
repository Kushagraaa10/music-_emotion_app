import streamlit as st
import numpy as np
from PIL import Image
from deepface import DeepFace
import yt_dlp

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Emotion Based Music Recommendation",
    page_icon="🎵",
    layout="centered"
)

st.title("🎵 Emotion Based Music Recommendation System")
st.write("Upload your image. The system will detect your emotion and play suitable music automatically.")

# ---------------- EMOTION → MUSIC MAP ----------------
emotion_music_map = {
    "happy": "happy upbeat songs",
    "sad": "sad emotional songs",
    "angry": "rock metal songs",
    "neutral": "chill lofi music",
    "surprise": "party dance songs",
    "fear": "calm relaxing music",
    "disgust": "peaceful instrumental music"
}

# ---------------- MUSIC FUNCTION ----------------
def recommend_music(emotion):
    query = emotion_music_map.get(emotion, "popular songs")

    ydl_opts = {
        "quiet": True,
        "extract_flat": True,
        "force_generic_extractor": True
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        result = ydl.extract_info(f"ytsearch1:{query}", download=False)
        video = result["entries"][0]

    link = f"https://www.youtube.com/watch?v={video['id']}"

    # AUTO OPEN YOUTUBE
    st.markdown(
        f"""
        <script>
            window.open("{link}", "_blank");
        </script>
        """,
        unsafe_allow_html=True
    )

    st.success("🎧 Music opened in a new tab!")

# ---------------- IMAGE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "Upload a face image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Detecting emotion..."):
        analysis = DeepFace.analyze(
            img_path=img_array,
            actions=["emotion"],
            enforce_detection=False
        )

        detected_emotion = analysis[0]["dominant_emotion"]

    st.subheader(f"😊 Detected Emotion: **{detected_emotion.upper()}**")

    if st.button("🎶 Play Music"):
        recommend_music(detected_emotion)
