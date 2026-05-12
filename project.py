import face_recognition
import cv2
import numpy as np 
import csv
import os 
from datetime import datetime

video_capture = cv2.VideoCapture(0)
s = True

AlbertEinstein_image = face_recognition.load_image_file("photos/AlbertEinstein.jpg")
AlbertEinstein_encoding = face_recognition.face_encodings(AlbertEinstein_image)[0]

ElonMusk_image = face_recognition.load_image_file("photos/ElonMusk.jpg")
ElonMusk_encoding = face_recognition.face_encodings(ElonMusk_image)[0]

IsaacNewton_image = face_recognition.load_image_file("photos/IsaacNewton.jpg")
IsaacNewton_encoding = face_recognition.face_encodings(IsaacNewton_image)[0]

NikolaTesla_image = face_recognition.load_image_file("photos/NikolaTesla.jpg")
NikolaTesla_encoding = face_recognition.face_encodings(NikolaTesla_image)[0]

known_faces_names = ["AlbertEinstein", "IsaacNewton" , "NikolaTesla", "ElonMusk"]
known_face_encodings = [AlbertEinstein_encoding, IsaacNewton_encoding , NikolaTesla_encoding , ElonMusk_encoding]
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

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = small_frame[:, :, ::-1]
    
    if s:
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance = 0.4)
            name = "Unknown"
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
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
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Attendance System", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
f.close()