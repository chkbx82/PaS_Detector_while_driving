import cv2
from ultralytics import YOLO
from datetime import datetime
from playsound import playsound


# YOLOv11s 모델을 로드.
model = YOLO("yolo11s.pt")

# 기본 카메라 오픈 (컴퓨터 기준, 내장 카메라.. N100 들 실제 미니 컴퓨터 환경에서는 달라질 수 있으나 테스트를 위해 0번 인덱스로 구성.)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("An Error has been occurred trying to open the camera.")
    exit()

# 수업 연계 - 감지되는 시간 마다 (밀리초 단위) 기록
phone_use_times = []

print("System started.")

while True:
    retval, frame = cap.read()
    if not retval:
        break

    # 모델 셋업
    results = model(frame, imgsz=640, conf=0.35)  # imgsz를 640*640으로 설정. (NMS 기술 자동 적용)

    # 결과
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id] # 67이 입력되어야 정상.
            conf = float(box.conf[0]) # 35% 이상의 신뢰도

            # 휴대폰 감지.
            if label.lower() in ["cell phone", "mobile phone", "phone"]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # 빨간색 박스 표시
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{label} {conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # 감지 시간 기록
                time_detected = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                phone_use_times.append(time_detected)

                print(f"You used your phone while driving :(")
                playsound("./beep-01a.wav")


    # 화면 출력
    cv2.imshow("Phone Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 종료 처리
cap.release()
cv2.destroyAllWindows()

print("\n===== 휴대전화 사용 기록 =====")
for t in phone_use_times:
    print(t)
