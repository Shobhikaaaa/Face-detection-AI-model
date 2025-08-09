import cv2
import numpy as np
import tensorflow as tf 
from tensorflow.keras.models import load_model
import traceback 
FACE_CASCADE_PATH = 'haarcascade_frontalface_default.xml' 
EXPRESSION_MODEL_PATH = 'model.h5' 
CAMERA_INDEX = 0 
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
RECTANGLE_COLOR = (0, 255, 0) 
TEXT_COLOR = (255, 255, 255) 
TEXT_BACKGROUND_COLOR = (0, 255, 0) 

RECTANGLE_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1
FONT_THICKNESS = 2
def detect_expressions_in_realtime():
    print("Initializing...")

    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

 
    if face_cascade.empty():
        print(f"Error: Could not load face cascade classifier from {FACE_CASCADE_PATH}")
        print("Please ensure 'haarcascade_frontalface_default.xml' is in the same directory as this script.")
        print("Exiting.")
        return


    expression_model = None 
    try:
        expression_model = load_model(EXPRESSION_MODEL_PATH)
       
        print("Expression model loaded successfully.")
    except Exception as e:
        print(f"Error: Could not load expression model from {EXPRESSION_MODEL_PATH}.")
        print(f"Details: {e}")
        print("--- FULL TRACEBACK ---")
        traceback.print_exc() # This will print the full error details for debugging
        print("----------------------")
        print("Please ensure 'model.h5' is in the same directory as this script and is a valid Keras model.")
        print("Exiting.")
        return

    # If expression model failed to load, exit early
    if expression_model is None:
        return

    print("All models loaded successfully.")

    # Open the default camera
    cap = cv2.VideoCapture(CAMERA_INDEX)

    # Check if the camera opened successfully
    if not cap.isOpened():
        print(f"Error: Could not open camera with index {CAMERA_INDEX}.")
        print("Please check if the camera is connected and not in use by another application.")
        print("Exiting.")
        return

    print("Camera opened successfully. Press 'q' to quit.")

    # --- Main Loop: Read frames and process ---
    while True:
        # Read a frame from the camera
        ret, frame = cap.read()

        # If the frame was not read successfully, break the loop
        if not ret:
            print("Failed to grab frame. Exiting...")  
            break

        # Convert the frame to grayscale for faster process  ing and model input
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the grayscale frame
        faces = face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Process each detected face
        for (x, y, w, h) in faces:
            # Draw a rectangle around the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), RECTANGLE_COLOR, RECTANGLE_THICKNESS)

            # Extract the region of interest (ROI) for the face
            # Ensure the ROI is within frame boundaries
            roi_gray = gray_frame[y:y+h, x:x+w]
            
            # Check if ROI is empty before processing (can happen with invalid detection bounds)
            if roi_gray.size == 0:
                continue

            # Resize the ROI to 48x48 pixels, which is the input size for the expression model
            # INTER_AREA is good for shrinking images
            resized_roi = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

            # Normalize the pixel values to be between 0 and 1 (or -1 to 1 depending on model training)
            # This model (from FER-2013 common sources) typically expects 0-1
            normalized_roi = resized_roi / 255.0

            # Reshape the image for model input: (batch_size, height, width, channels)
            # Our model expects a single channel (grayscale)
            reshaped_roi = np.expand_dims(np.expand_dims(normalized_roi, -1), 0)

            # Make a prediction using the expression model
            # The model outputs probabilities for each emotion
            predictions = expression_model.predict(reshaped_roi, verbose=0)[0] # verbose=0 to suppress prediction output

            # Get the index of the highest probability (the predicted emotion)
            emotion_index = np.argmax(predictions)
            predicted_emotion = EMOTIONS[emotion_index]

            # Get the confidence score of the predicted emotion
            confidence = predictions[emotion_index] * 100 # Convert to percentage

            # Prepare the text to display
            text = f"{predicted_emotion} ({confidence:.2f}%)"

            # Calculate text size to place it nicely
            (text_width, text_height), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)

            # Draw the background rectangle for the text (above the face)
            cv2.rectangle(frame, (x, y - text_height - 10), (x + text_width, y), TEXT_BACKGROUND_COLOR, cv2.FILLED)
            
            # Put the text on the frame
            cv2.putText(frame, text, (x, y - 10), FONT, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

        # Display the resulting frame with detected faces and emotions
        cv2.imshow('Real-time Facial Expression Recognition (Press Q to quit)', frame)

        # Break the loop if 'q' is pressed (waitKey(1) means 1ms delay)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # --- Cleanup ---
    # Release the camera and close all OpenCV windows
    cap.release()
    cv2.destroyAllWindows()
    print("Camera released and windows closed. Program terminated.")

# This ensures the function runs when the script is executed
if __name__ == "__main__":
    detect_expressions_in_realtime()