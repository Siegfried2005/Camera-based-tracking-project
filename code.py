import cv2
from insightface.app import FaceAnalysis
#from insightface.app import FaceAnalysis 

img=cv2.imread("/home/siegfried/codes/Python/visages.jpg")
#
if img is None:
  print("Erreur de chargement de l'image")
  exit()
  
app=FaceAnalysis()
#initialise le modèle 
app.prepare(ctx_id=-1)

faces=app.get(img)
print(f"Le nombre d'images détectés est {len(faces)}\n")

#print(type(faces[0]))
print((faces[3].sex))
