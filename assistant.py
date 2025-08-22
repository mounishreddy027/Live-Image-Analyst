import cv2
import google.generativeai as genai
from PIL import Image
import os
from dotenv import load_dotenv

# --- Configuration ---
load_dotenv()
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')

if not GOOGLE_API_KEY:
    print("Error: GOOGLE_API_KEY not found.")
    print("Please create a .env file and add your Google API key to it.")
    exit()

genai.configure(api_key=GOOGLE_API_KEY)

# --- Main Application Logic ---
def main():
    """
    A single-run script to capture one image, get an AI response, and then exit.
    """
    
    # Initialize the model
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
    except Exception as e:
        print(f"Error creating the model: {e}")
        return

    # Start the webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam. Is it connected and not in use by another app?")
        return

    print("\n--- Visual Q&A Assistant (Single Shot) ---")
    print("✅ A webcam window will open.")
    print("➡️ Press 'c' to capture an image.")
    print("➡️ Press 'q' to quit without capturing.")
    
    captured_frame = None

    # Loop only to wait for the user to capture an image
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Can't receive frame. Exiting...")
            break
        
        cv2.imshow('Press "c" to capture, "q" to quit', frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            captured_frame = frame
            break
        elif key == ord('q'):
            break

    # *** THIS IS THE KEY CHANGE ***
    # The camera is released and the window is closed immediately after the loop ends.
    print("\nReleasing camera...")
    cap.release()
    cv2.destroyAllWindows()

    # If no frame was captured (user pressed 'q'), then exit the program.
    if captured_frame is None:
        print("No image captured. Exiting.")
        return

    print("📸 Image captured!")
    
    # Convert the captured frame for the model
    rgb_frame = cv2.cvtColor(captured_frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb_frame)

    try:
        question = input("❓ Ask a question, type 'quit', or press Enter to describe: ")
        
        if question.lower() in ['quit', 'exit']:
            print("Exiting.")
            return
        
        if not question:
            print("No question asked. Defaulting to image description.")
            question = "Describe this image in detail."
    except EOFError:
        return
        
    print("\n🧠 Thinking...")

    try:
        response = model.generate_content([question, img])
        print(f"\n🤖 Gemini says: {response.text}\n")
    except Exception as e:
        print(f"❌ An error occurred during the API call: {e}")

    # The program will now automatically end after this line.
    print("--- Task complete. Program finished. ---")


if __name__ == '__main__':
    main()