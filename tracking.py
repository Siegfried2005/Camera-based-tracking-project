import supervision as sv
import numpy as np
import cv2
from insightface.app import FaceAnalysis 

app=FaceAnalysis()
#initialise le modèle
app.prepare(ctx_id=-1)

tracker=sv.ByteTrack()
cap=cv2.VideoCapture(0)
known_tracks={}

while True:  
   ret,frame=cap.read()
   if not ret:
     break 
   boxes=[]
   scores=[]
   faces=app.get(frame)

   for face in faces:
     boxes.append(face.bbox)
     scores.append(face.det_score)
      
   boxes=np.array(boxes) 
   scores=np.array(scores) 
   if len(faces)>0:
     
    detections = sv.Detections(
    xyxy=boxes,
    confidence=scores
    )

    tracks = tracker.update_with_detections(detections) 
   
    for (face,track) in zip(faces,tracks):
     bbox=face.bbox
     track_id=track[4]
     if track_id  in known_tracks:
        nom=known_tracks[track_id]

     else:
      sim=cosine_similarity(emb_ref_image,face.normed_embedding)

      if sim>=0.68:
          known_tracks[track_id] = "Siegfried"

      else :
         known_tracks[track_id] = "Unknown"

     nom= known_tracks[track_id]  
       
     x1,y1,x2,y2=bbox
     #track_id=track[4]

     cv2.rectangle(
         frame,
         (int(x1),int(y1)),(int(x2),int(y2)),
         (0,255,0),
         thickness=2
         )
     
     cv2.putText(
           frame,
           f"ID {track_id}:{nom}",
           (int(x1), int(y1) - 10),
           cv2.FONT_HERSHEY_SIMPLEX,
           0.6,
           (255, 0, 255),
           2
          ) 
   cv2.imshow("image", frame) 

   if cv2.waitKey(1) & 0xFF == ord("q"):
     break
cap.release()  
cv2.destroyAllWindows()   