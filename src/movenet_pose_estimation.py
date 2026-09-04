from PIL import Image
from pycoral.adapters import common
from pycoral.utils.edgetpu import make_interpreter
import cv2
import time
import math

_NUM_KEYPOINTS = 17

KEYPOINT_DICT = {
    'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4,
    'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8,
    'left_wrist': 9, 'right_wrist': 10, 'left_hip': 11, 'right_hip': 12,
    'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16
}

def process_frame(frame, interpreter):
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    resized_img = img_pil.resize(common.input_size(interpreter), Image.LANCZOS)
    common.set_input(interpreter, resized_img)
    interpreter.invoke()
    pose = common.output_tensor(interpreter, 0).copy().reshape(_NUM_KEYPOINTS, 3)
    return pose

def calculate_distance(p1, p2):
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

def main():
    model = 'models/movenet_single_pose_lightning_ptq_edgetpu.tflite'
    interpreter = make_interpreter(model)
    interpreter.allocate_tensors()

    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)

    pTime, fps = 0, 0
    bicep_curl_count = 0

    curl_up = False  
    curl_down = True  

    threshold_up = 80   
    threshold_down = 150  

    while True:
        success, frame = cap.read()
        if not success:
            break

        pose = process_frame(frame, interpreter)
        width, height = frame.shape[1], frame.shape[0]

        right_shoulder = pose[KEYPOINT_DICT['right_shoulder']]
        right_wrist = pose[KEYPOINT_DICT['right_wrist']]

        # Initialize distance to avoid unbound variable error
        shoulder_wrist_distance = 0  

        # Draw Keypoints
        for i in range(_NUM_KEYPOINTS):
            x, y = int(pose[i][1] * width), int(pose[i][0] * height)
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            keypoint_name = list(KEYPOINT_DICT.keys())[i]
            cv2.putText(frame, keypoint_name, (x + 5, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        if right_shoulder[2] > 0.5 and right_wrist[2] > 0.5:
            shoulder_wrist_distance = calculate_distance(
                (right_shoulder[1] * width, right_shoulder[0] * height),
                (right_wrist[1] * width, right_wrist[0] * height)
            )

            if shoulder_wrist_distance < threshold_up and curl_down:
                curl_up = True
                curl_down = False

            if shoulder_wrist_distance > threshold_down and curl_up:
                curl_up = False
                curl_down = True
                bicep_curl_count += 1  

        cv2.putText(frame, f'Distance: {shoulder_wrist_distance:.2f}', (20, 90), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
        cv2.putText(frame, f'Bicep Curls: {bicep_curl_count}', (20, 60), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 3)

        cTime = time.time()
        if pTime != 0:
            fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(frame, f'FPS: {int(fps)}', (20, 30), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 3)
        cv2.imshow("Pose Estimation", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
