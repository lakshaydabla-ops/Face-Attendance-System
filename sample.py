import face_recognition
import cv2
import numpy as np 
import csv
import os 
from datetime import datetime

video_capture = cv2.VideoCapture(0)

known_faces_names = []
known_face_encodings = []

for person in["lakshay" , "vishesh" , "divyanshi" , "tejas" , "golu"]:
    person_folder = f"photos/{person}"
    if os.path.exists(person_folder):
        image_path = os.path.join(person_folder, img_name)
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)
        if encodings:
            known_face_encodings.append(encodings[0])
            known_faces_names.append(person)

students = known_faces_names.copy()

face_locations = []
face_encodings = []
face_names = []

now = datetime.now()
current_date = now.strftime("%d-%m-%Y")

f = open(current_date + '.csv', 'w+', newline='')
lnwriter = csv.writer(f)

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("Failed to capture image")
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small_frame = small_frame[:, :, ::-1]
    
    
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    face_names = []
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance = 0.3)
        name = "Unknown"
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)
        if matches:
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                if len(face_distances) > 0:  
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_faces_names[best_match_index]

        face_names.append(name)
            
        if name in known_faces_names:
            if name in students:
                students.remove(name)
                print(f"Attendance marked for: {name}")
                current_time = now.strftime("%H:%M:%S")
                lnwriter.writerow([name, current_time])

    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 2
        right *= 2
        bottom *= 2
        left *= 2
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

    cv2.imshow("Attendance System", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
f.close()