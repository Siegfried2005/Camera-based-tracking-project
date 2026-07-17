import cv2
import numpy as np


def make_mosaic(frames, cols=2, cell_size=(480, 270)):
    """Assemble une liste de frames en une seule image grille."""
    resized = [cv2.resize(f, cell_size) for f in frames]

    rows = -(-len(resized) // cols)  # arrondi au supérieur
    blank = np.zeros((cell_size[1], cell_size[0], 3), dtype=np.uint8)
    while len(resized) < rows * cols:
        resized.append(blank)

    row_images = [
        cv2.hconcat(resized[i * cols:(i + 1) * cols])
        for i in range(rows)
    ]
    return cv2.vconcat(row_images)


cap1 = cv2.VideoCapture(0)
cap2 = cv2.VideoCapture(1)
cap3 = cv2.VideoCapture(2)

while True:
    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()
    ret3, frame3 = cap3.read()

    if not ret1 or not ret2 or not ret3:
        print("Flux perdu")
        break

    mosaic = make_mosaic([frame1, frame2, frame3], cols=2)
    cv2.imshow("Caméras", mosaic)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap1.release()
cap2.release()
cap3.release()
cv2.destroyAllWindows()