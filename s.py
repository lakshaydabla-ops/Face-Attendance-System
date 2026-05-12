# from deepface import DeepFace

# Compare two faces
# result = DeepFace.verify("photos/archit1.jpg", "photos/archit2.jpg")
# print("Verification Result:", result)

# Search for a face in a folder (database)
# result = DeepFace.find(img_path="archit1.jpg", db_path="L:/Face Attendence System/photos/")
# print(result)


# embedding = DeepFace.represent(img_path="archit1.jpg")
# print("Face Embedding:", embedding)

import cv2
from deepface import DeepFace

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    cv2.imshow("Webcam", frame)

    # Save frame as temp image
    cv2.imwrite("temp.jpg", frame)

    # Compare with known face
    result = DeepFace.verify("temp.jpg", "photos/archit1.jpg")
    print(result)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
