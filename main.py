from ultralytics import YOLO
import cv2

model=YOLO("best.pt")
camera = cv2.VideoCapture(0)

while True:

    isFrame, frame = camera.read() #frame , bool is there a pic
    if not isFrame:
        break

    results=model.predict(frame,conf=0.5,verbose=False)
    result=results[0]
    boxes = result.boxes
    for box in boxes:
        cls = box.cls.item()
        print(cls)
        conf = round(box.conf.item(),2)
        print(conf)
        x1,y1,x2,y2=box.xyxy[0].cpu().numpy().astype(int)

        cv2.rectangle(frame,(x1,y1),(x2,y2),color=(255,255,255),thickness=2)
        cv2.putText(frame, f"{cls}", (x1, y1), cv2.FONT_ITALIC, 0.5, (0, 0, 255), 2)
        cv2.putText(frame, f"{conf}", (x1+50,y1), cv2.FONT_ITALIC, 0.5, (0, 0, 255), 2)

    cv2.putText(frame,"Mask detection",(10,50),cv2.FONT_ITALIC,1,(0,0,255) , 2)
    cv2.imshow("MOMOMO", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
