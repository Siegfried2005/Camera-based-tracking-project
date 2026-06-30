import cv2
from numpy import dot
from numpy.linalg import norm   
from insightface.app import FaceAnalysis 

app=FaceAnalysis()
#initialise le modèle
app.prepare(ctx_id=-1)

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

ref_image=read_image("Siegfried.JPG")
emb_ref_image=get_embedding(ref_image)

cap=cv2.VideoCapture(0)
while True:  
   ret,frame=cap.read()
   if not ret:
     break 
   
   faces=app.get(frame)
   if len(faces) > 0: 
     for face in faces:
      emb_frame=face.normed_embedding
      bbox=face.bbox
      x1,y1,x2,y2=bbox

      sim=cosine_similarity(emb_ref_image,emb_frame) 

      if sim>=0.68:
       cv2.rectangle(
         frame,
         (int(x1),int(y1)),(int(x2),int(y2)),
         (0,255,0),
         thickness=2
         )
       cv2.putText(
           frame,
           f"{sim:.2f}",
           (int(x1), int(y1) - 10),
           cv2.FONT_HERSHEY_SIMPLEX,
           0.6,
           (255, 0, 255),
           2
          )
       
      else:
       cv2.rectangle(
         frame,
         (int(x1),int(y1)),(int(x2),int(y2)),
         (0,0,255),
         thickness=2
         ) 
       cv2.putText(
           frame,
           f"{sim:.2f}",
           (int(x1), int(y1) - 10),
           cv2.FONT_HERSHEY_SIMPLEX,
           0.6,
           (255, 0, 255),
           2
          )
      cv2.imshow("image", frame) 

   if cv2.waitKey(1) & 0xFF == ord("q"):
     break

#if len(faces1) >0:
#for i in range(len(faces)):
  #x1,y1,x2,y2=faces[i].bbox 
 #emb1 = faces1[0].embedding
#cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),thickness=1)
#cv2.imshow("Annotated image",img)
#print(type(faces[0]))
#print((faces[3].bbox))
cv2.waitKey(0)
cv2.destroyAllWindows()