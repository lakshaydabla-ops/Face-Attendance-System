import face_recognition
import cv2
import numpy as np 
import csv
import os 
from datetime import datetime

video_capture = cv2.VideoCapture(0)
s = True

lakshay_image = face_recognition.load_image_file("photos/lakshay.jpg")
lakshay_encoding = face_recognition.face_encodings(lakshay_image)[0]

archit1_image = face_recognition.load_image_file("photos/archit1.jpg")
archit1_encoding = face_recognition.face_encodings(archit1_image)[0]

chetna_image = face_recognition.load_image_file("photos/chetna.jpg")
chetna_encoding = face_recognition.face_encodings(chetna_image)[0]

divyanshi_image = face_recognition.load_image_file("photos/divyanshi.jpg")
divyanshi_encoding = face_recognition.face_encodings(divyanshi_image)[0]

tejas_image = face_recognition.load_image_file("photos/tejas.jpg")
tejas_encoding = face_recognition.face_encodings(tejas_image)[0]
   
aadi_image = face_recognition.load_image_file("photos/aadi.jpg")
aadi_encoding = face_recognition.face_encodings(aadi_image)[0]

known_faces_names = ["lakshay", "chetna" , "divyanshi", "tejas", "aadi","archit1"]
known_face_encodings = [lakshay_encoding, chetna_encoding , divyanshi_encoding , tejas_encoding, aadi_encoding, archit1_encoding]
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