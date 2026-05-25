import cv2
import mediapipe as mp
import pyautogui
import math

# Webcam size
CAM_WIDTH = 640
CAM_HEIGHT = 480

# Movement area margin
FRAME_MARGIN = 120

# Cursor smoothing
SMOOTHENING = 3

# Previous mouse coordinates
prev_x, prev_y = 0, 0

# Current mouse coordinates
curr_x, curr_y = 0, 0

# Screen size
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Click threshold
CLICK_DISTANCE = 30

# Click cooldown
clicking = False

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Drawing utility
mp_draw = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

# Set webcam resolution
cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)

while True:

    success, img = cap.read()

    if not success:
        break

    # Flip image
    img = cv2.flip(img, 1)

    # Convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Improve performance
    img_rgb.flags.writeable = False

    # Process hands
    results = hands.process(img_rgb)

    img_rgb.flags.writeable = True

    # Get image dimensions
    h, w, c = img.shape

    # Draw movement boundary
    cv2.rectangle(
        img,
        (FRAME_MARGIN, FRAME_MARGIN),
        (w - FRAME_MARGIN, h - FRAME_MARGIN),
        (255, 0, 255),
        2
    )

    # Hand landmarks
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw landmarks
            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = []

            # Store landmark positions
            for id, lm in enumerate(hand_landmarks.landmark):

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                landmarks.append((id, cx, cy))

                # Index finger tip
                if id == 8:

                    cv2.circle(
                        img,
                        (cx, cy),
                        15,
                        (255, 0, 255),
                        cv2.FILLED
                    )

                    # Map coordinates
                    mapped_x = max(
                        0,
                        min(
                            SCREEN_WIDTH,
                            (cx - FRAME_MARGIN)
                            * SCREEN_WIDTH
                            / (w - 2 * FRAME_MARGIN)
                        )
                    )

                    mapped_y = max(
                        0,
                        min(
                            SCREEN_HEIGHT,
                            (cy - FRAME_MARGIN)
                            * SCREEN_HEIGHT
                            / (h - 2 * FRAME_MARGIN)
                        )
                    )

                    # Smooth movement
                    curr_x = prev_x + (mapped_x - prev_x) / SMOOTHENING
                    curr_y = prev_y + (mapped_y - prev_y) / SMOOTHENING

                    # Move cursor
                    pyautogui.moveTo(curr_x, curr_y)

                    prev_x, prev_y = curr_x, curr_y

            # Click detection
            if len(landmarks) != 0:

                # Thumb tip
                thumb_x, thumb_y = landmarks[4][1], landmarks[4][2]

                # Index finger tip
                index_x, index_y = landmarks[8][1], landmarks[8][2]

                # Draw circles
                cv2.circle(img, (thumb_x, thumb_y), 10, (0, 255, 0), cv2.FILLED)
                cv2.circle(img, (index_x, index_y), 10, (0, 255, 0), cv2.FILLED)

                # Draw line
                cv2.line(
                    img,
                    (thumb_x, thumb_y),
                    (index_x, index_y),
                    (0, 255, 0),
                    3
                )

                # Calculate distance
                distance = math.hypot(index_x - thumb_x, index_y - thumb_y)

                # Click gesture
                if distance < CLICK_DISTANCE:

                    cv2.circle(
                        img,
                        ((thumb_x + index_x) // 2, (thumb_y + index_y) // 2),
                        15,
                        (0, 0, 255),
                        cv2.FILLED
                    )

                    # Prevent spam clicking
                    if not clicking:
                        pyautogui.click()
                        clicking = True

                else:
                    clicking = False

    # Show webcam
    cv2.imshow("AI Virtual Mouse", img)

    # Quit on q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Releaqse resources
cap.release()
cv2.destroyAllWindows()