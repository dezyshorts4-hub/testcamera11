from ultralytics import YOLO

# YOLOv8 modelini yuklab olish (Birinchi marta internetdan fayl tortadi)
model = YOLO('yolov8n.pt') 

print("🚀 AI Kamera ishga tushmoqda...")

# source=0 (Kompyuter kamerasini bildiradi)
# show=True (Oynani ochib ko'rsatish)
# classes=[0, 2, 67] (0=Odam, 2=Mashina, 67=Telefon)
model.predict(source=0, show=True, classes=[0, 2, 67], conf=0.5, stream=True)