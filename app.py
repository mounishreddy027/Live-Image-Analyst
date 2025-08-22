import streamlit as st
import google.generativeai as genai
from PIL import Image
import os
from dotenv import load_dotenv

# --- Configuration ---
# Load environment variables from .env file
load_dotenv()
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')

# Check if the API key is available
if not GOOGLE_API_KEY:
    st.error("Error: GOOGLE_API_KEY not found.")
    st.info("Please create a .env file in the same directory and add your Google API key to it (e.g., GOOGLE_API_KEY='Your_API_Key').")
    st.stop()

# Configure the Generative AI client
genai.configure(api_key=GOOGLE_API_KEY)

# --- Model Initialization ---
try:
    model = genai.GenerativeModel('gemini-1.5-flash')
except Exception as e:
    st.error(f"Error creating the model: {e}")
    st.stop()


# --- Streamlit App UI ---
st.title("📸 Visual Q&A Assistant with Gemini")
st.write("Take a picture with your webcam, ask a question, and let Gemini answer it!")

# Use Streamlit's camera_input widget to capture an image
uploaded_image = st.camera_input("First, take a picture...", key="camera")

# Initialize session state to store the response
if 'response_text' not in st.session_state:
    st.session_state.response_text = None

# Check if an image has been captured
if uploaded_image is not None:
    # Convert the uploaded file to a PIL Image
    img = Image.open(uploaded_image)
    st.image(img, caption="Here is the image you captured!", use_column_width=True)

    # Ask the user for a question
    question = st.text_input("❓ Now, ask a question about the image:", "Describe this image in detail.")

    # Create a button to trigger the API call
    if st.button("🧠 Ask Gemini"):
        if not question:
            st.warning("Please ask a question before proceeding.")
        else:
            # Show a thinking spinner while processing
            with st.spinner("Thinking..."):
                try:
                    # Send the question and image to the model
                    response = model.generate_content([question, img])
                    # Store the response text in session state
                    st.session_state.response_text = response.text
                except Exception as e:
                    st.error(f"❌ An error occurred during the API call: {e}")

# Display the response if it exists in the session state
if st.session_state.response_text:
    st.markdown("---")
    st.subheader("🤖 Gemini's Answer:")
    st.write(st.session_state.response_text)