@echo off
REM Train YOLOv8/v12 on SFCHD-SCALE dataset

set DEVICE=0

REM 
yolo train data=data.yaml model=best.pt epochs=100 imgsz=512 batch=8 device=0 optimizer=AdamW lr0=0.004 lrf=0.02
REM CHANGE the model = parameter to your desired model architecture ( best.pt -> Yolo_pretrained.pt)
pause