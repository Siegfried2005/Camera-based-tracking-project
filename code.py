import cv2
import supervision as sv
import numpy as np
#import threading
from numpy import dot
from numpy.linalg import norm   
from insightface.app import FaceAnalysis 
import onnxruntime as ort

ort.preload_dlls()
app=FaceAnalysis(name="buffalo_l",providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
#initialise le modèle
app.prepare(ctx_id=0)

def read_image(image):
  img=cv2.imread(image)
  if img is None:
   print("Erreur de chargement de l'image de reference .\n")
   exit() 
  else:
   print("Image de reference bien chargée.\n")  
  return img   


def get_embedding(image):
  faces=app.get(image)
  if len(faces) > 0:  
   emb=faces[0].normed_embedding 
   print("Embedding de l'image de reference extrait.\n")
   return emb 
  else: 
    print("Aucune face détectée sur l'image de reference.\n") 
  
def cosine_similarity(embedding1,embedding2):
  similarity=dot(embedding1,embedding2)
  return similarity                        

def iou_fonction(box1,box2):
  x1,y1,x2,y2=box1
  x1_t,y1_t,x2_t,y2_t=box2

  x1m=max(x1, x1_t)
  y1m=max(y1, y1_t)
  x2m=min(x2, x2_t)
  y2m=min(y2, y2_t) 

  inter_width=max(0,x2m-x1m)
  inter_height=max(0,y2m-y1m)
  inter_area=inter_width*inter_height

  box1_area = (x2 - x1) * (y2 - y1)
  box2_area = (x2_t - x1_t) * (y2_t - y1_t)

  union_area=box1_area+ box2_area -inter_area

  if union_area==0:
    return 0
  
  return inter_area/union_area

def load_cameras(camera_sources):
    
 cameras = []
 for source in camera_sources:
   cap = cv2.VideoCapture(source)
   if cap.isOpened():
     print(f"Caméra {source} ouverte.")
     cameras.append(cap)
   else:
    print(f"Impossible d'ouvrir la caméra {source}.")
     
  
 if len(cameras) == 0:
    print("Aucune caméra disponible.") 
    exit() 
    return cameras      

def find_person(embedding, database, threshold=0.3):

  best_id = None
  best_similarity = 0
  for person_id, saved_embedding in database.items():
   sim = cosine_similarity(embedding, saved_embedding)
   if sim > best_similarity:
    best_similarity = sim
    best_id = person_id

  if best_similarity >= threshold:
   return best_id
  return None


ref_image=read_image("Donald.jpg")
emb_ref_image=get_embedding(ref_image)
if emb_ref_image is None:
  print("Impossible d'extraire l'embedding de référence.")
  exit()

cameras = load_cameras([0, 1])
trackers = {}
for camera_id in range(len(cameras)):
  trackers[camera_id] = sv.ByteTrack()
  
known_tracks={}

for camera_id in range(len(cameras)):
    known_tracks[camera_id] = {}

running=True
#db_lock=threading.Lock
global_database = {"TARGET": emb_ref_image}
next_person_id = 0
frame_counters = {camera_id: 0 for camera_id in range(len(cameras))}
last_drawn = {camera_id: [] for camera_id in range(len(cameras))}
DETECTION_INTERVAL = 13
while running:  
   for camera_id, cap in enumerate(cameras): 
    ret,frame=cap.read()
    tracker = trackers[camera_id]
    camera_tracks = known_tracks[camera_id]
    if not ret:
     print(f"Flux perdu sur la caméra {camera_id}")
     continue
    frame_counters[camera_id] += 1

    if frame_counters[camera_id] % DETECTION_INTERVAL != 0:
        for (x1, y1, x2, y2, nom) in last_drawn[camera_id]:
         cv2.rectangle(
         frame,         
         (x1, y1),
         (x2, y2),
         (0, 255, 0),
         thickness=2
        )
         
        cv2.putText(
        frame,
        nom,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 255),
        2
        )

        cv2.imshow(f"Camera {camera_id}", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
          running = False
          break
        continue
    boxes=[]
    scores=[]
    faces = app.get(frame)

    if len(faces) == 0:
     cv2.imshow(f"Camera {camera_id}", frame)  
     if cv2.waitKey(1) & 0xFF == ord("q"):
        running=False
        break
     continue

    for face in faces:
     boxes.append(face.bbox)
     scores.append(face.det_score)
      
    boxes=np.array(boxes) 
    scores=np.array(scores) 
     
    detections = sv.Detections(
     xyxy=boxes,
     confidence=scores
     )

    tracks = tracker.update_with_detections(detections) 
    
    active_ids = {track[4] for track in tracks}
    ids_to_remove = set(camera_tracks.keys()) - active_ids
    for old_id in ids_to_remove:
      del camera_tracks[old_id]

    current_drawn = []
    for track in tracks :
      track_bbox=track[0]
      track_id=track[4]
      if track_id in camera_tracks:
       nom = camera_tracks[track_id]
      else: 
       best_face=None
       best_iou=0.0

       for face in faces:
        iou=iou_fonction(track_bbox,face.bbox)

        if iou>best_iou:
         best_iou=iou
         best_face=face

       nom = "Unknown"   
       if best_face is not None and best_iou > 0.3 :
         person_id = find_person(
        best_face.normed_embedding,
        global_database
    )

         if person_id is None:
           person_id = next_person_id
           global_database[person_id] = best_face.normed_embedding
           next_person_id += 1
         elif person_id != "TARGET":
           alpha = 0.2
           updated_embedding = (
               global_database[person_id] * (1 - alpha)+ best_face.normed_embedding * alpha
           )
           global_database[person_id] = updated_embedding / norm(updated_embedding)

         if person_id == "TARGET":
           nom = "TARGET"
         else:
           nom =f"Person{person_id}"

      camera_tracks[track_id] = nom
      x1, y1, x2, y2 = map(int, track_bbox)

      current_drawn.append((x1, y1, x2, y2, nom))

      cv2.rectangle(
         frame,
         (int(x1),int(y1)),
         (int(x2),int(y2)),
         (0,255,0),
         thickness=2
         )
     
      cv2.putText(
        frame,
        f"{nom}",
        (int(x1), int(y1) - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 255),
        2
        ) 
     
    cv2.imshow(f"Camera {camera_id}", frame)
    last_drawn[camera_id] = current_drawn
    if cv2.waitKey(1) & 0xFF == ord("q"):
     running=False
     break

for cap in cameras:
  cap.release()
cv2.destroyAllWindows()