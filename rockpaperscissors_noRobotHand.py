import cv2
import tkinter as tk
from PIL import Image, ImageTk
import mediapipe as mp
import random
import time
import threading
import os

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions

# -----------------------------
# Hand connections for drawing
# -----------------------------
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9,10), (10,11), (11,12),      # Middle
    (0,13), (13,14), (14,15), (15,16),     # Ring
    (0,17), (17,18), (18,19), (19,20)      # Pinky
]

# -----------------------------
# MediaPipe Tasks setup
# -----------------------------
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=1
)
hand_landmarker = HandLandmarker.create_from_options(options)

# -----------------------------
# Finger detection (horizontal hand)
# -----------------------------
def fingers_up(hand_landmarks, hand_label="Right"):
    tips = [4, 8, 12, 16, 20]      # thumb, index, middle, ring, pinky
    pips = [3, 6, 10, 14, 18]

    fingers = []
    #direction = 1 if hand_label == "Right" else -1
    if (hand_landmarks[9].x - hand_landmarks[0].x) > 0:
        direction = 1
    else:
        direction = -1
    #print(direction)
    #print(hand_landmarks[9].x," - ",hand_landmarks[0].x)

    # Thumb
    if (hand_landmarks[4].x - hand_landmarks[3].x) * direction > 0.02:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for tip, pip in zip(tips[1:], pips[1:]):
        #print(hand_landmarks[tip].x," - ",hand_landmarks[pip].x)
        if (hand_landmarks[tip].x - hand_landmarks[pip].x) * direction > 0.02:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

# -----------------------------
# RPS classification
# -----------------------------
def classify_rps(fingers):
    if fingers[1:] == [0,0,0,0]:
        return "Rock"
    elif fingers[1:] == [1,1,1,1]:
        return "Paper"
    elif fingers[1:] == [1,1,0,0]:
        return "Scissors"
    else:
        return "Unknown"

# -----------------------------
# Draw landmarks overlay
# -----------------------------
def draw_landmarks(frame, landmarks):
    h, w, _ = frame.shape

    # Draw points
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    # Draw connections
    for start, end in HAND_CONNECTIONS:
        x1 = int(landmarks[start].x * w)
        y1 = int(landmarks[start].y * h)
        x2 = int(landmarks[end].x * w)
        y2 = int(landmarks[end].y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

# -----------------------------
# Clear parallel port inteface
# -----------------------------
def clear_parport():
    for i in range(10):
        os.system("sudo usbreset 1a86:7584 >/dev/null 2>/dev/null")

# -----------------------------
# Main App
# -----------------------------
class RPSApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Rock-Paper-Scissors Game")

        # Webcam preview
        self.cap = cv2.VideoCapture(0)
        self.preview_label = tk.Label(window)
        self.preview_label.pack()

        # Container for images
        self.image_frame = tk.Frame(window)
        self.image_frame.pack(pady=10)

        # Live webcam preview (left)
        self.preview_label = tk.Label(self.image_frame)
        self.preview_label.pack(side=tk.LEFT, padx=10)

        # Recognized snapshot (right)
        self.result_label_img = tk.Label(self.image_frame)
        self.result_label_img.pack(side=tk.LEFT, padx=10)


        # Buttons
        self.start_btn = tk.Button(window, text="Start Game", command=self.start_game)
        self.start_btn.pack(side=tk.LEFT, padx=10, pady=10)

        self.reset_btn = tk.Button(window, text="Reset Score", command=self.reset_score)
        self.reset_btn.pack(side=tk.LEFT, padx=10, pady=10)

        self.reset_btn = tk.Button(window, text="Reset Hand", command=clear_parport)
        self.reset_btn.pack(side=tk.LEFT, padx=10, pady=10)

        # Game state
        self.human_score = 0
        self.computer_score = 0
        self.last_gesture = None
        self.latest_frame = None
        self.countdown = 0
        self.round_active = False

        # Parallel port
        #self.folder = "/dev/usb"
        #self.lp_files = [f for f in os.listdir(self.folder) if f.startswith("lp")]
        #if len(self.lp_files) == 1:
        #    self.lp_file = self.lp_files[0]
        #else:
        #    print("Unexpected number of lp files:", self.lp_files)
        #self.lp_path = os.path.join(self.folder, self.lp_file)
        #os.system("sudo chmod o+rw "+self.lp_path)

        # Text result
        self.score_text_label = tk.Label(window, text="Score - You: 0 Computer: 0", font=("Arial", 14))
        self.score_text_label.pack(pady=10)

        # Start live preview
        self.update_preview()

    # -----------------------------
    # Reset score
    # -----------------------------
    def reset_score(self):
        self.human_score = 0
        self.computer_score = 0
        self.score_text_label.config(text=f"Score - You: {self.human_score} Computer: {self.computer_score}")

    # -----------------------------
    # Evaluate RPS round
    # -----------------------------
    def evaluate_rps(self, human_gesture):
        options = ["Rock", "Paper", "Scissors"]
        computer_gesture = random.choice(options)

        if human_gesture == computer_gesture:
            winner = "Tie!"
        elif (human_gesture == "Rock" and computer_gesture == "Scissors") or \
             (human_gesture == "Paper" and computer_gesture == "Rock") or \
             (human_gesture == "Scissors" and computer_gesture == "Paper"):
            winner = "You Win!"
            self.human_score += 1
        else:
            winner = "Computer Wins!"
            self.computer_score += 1

        return computer_gesture, winner

    def countdown_tick(self):
        self.countdown -= 1

        if self.countdown > 0:
            self.window.after(1000, self.countdown_tick)
        else:
            self.capture_and_evaluate()

    # -----------------------------
    # Live webcam preview
    # -----------------------------
    def update_preview(self):
        ret, frame = self.cap.read()
        if not ret:
            self.window.after(10, self.update_preview)
            return

        frame = cv2.flip(frame, 1)

        # Store latest frame for snapshot use
        self.latest_frame = frame.copy()

        display_frame = frame.copy()

        # Countdown overlay (no detection here)
        if self.countdown > 0:
            cv2.putText(
                display_frame,
                str(self.countdown),
                (display_frame.shape[1] // 2 - 20, display_frame.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                3,
                (0, 0, 255),
                6
            )

        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(img)

        self.preview_label.imgtk = imgtk
        self.preview_label.configure(image=imgtk)

        self.window.after(10, self.update_preview)

    # -----------------------------
    # Start Game Button
    # -----------------------------
    def start_game(self):
        if self.round_active:
            return  # prevent double-clicks

        self.round_active = True
        self.countdown = 3
        self.window.after(1000, self.countdown_tick)

    def capture_and_evaluate(self):
        if self.latest_frame is None:
            self.round_active = False
            return

        frame = self.latest_frame.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = hand_landmarker.detect(mp_img)

        human_gesture = "Unknown"
        confidence = 0.0

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            handedness = result.handedness[0][0]

            hand_label = handedness.category_name
            confidence = handedness.score

            fingers = fingers_up(landmarks, hand_label)
            human_gesture = classify_rps(fingers)

            draw_landmarks(frame, landmarks)
            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )


        if human_gesture != "Unknown":
            computer_gesture, winner = self.evaluate_rps(human_gesture)
        else:
            computer_gesture, winner = "-", "No hand detected"

        # Display snapshot with overlay
        rgb_out = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_out)
        imgtk = ImageTk.PhotoImage(img)

        self.result_label_img.imgtk = imgtk
        self.result_label_img.configure(image=imgtk)

        self.score_text_label.config(
            text=f"You: {human_gesture} | Computer: {computer_gesture} | {winner}\n"
                f"Confidence: {confidence:.2f}\n"
                f"Score - You: {self.human_score} Computer: {self.computer_score}"
        )

        # Output to parallel port
        #os.system("sudo chmod o+rw "+self.lp_path)
        #with open(self.lp_path, "wb") as lp:
        #    if computer_gesture == "Rock":
        #        lp.write(b"GGG")
        #    if computer_gesture == "Scissors":
        #        lp.write(b"OOO")
        #    lp.flush()
        #    lp.close()
        #self.window.after(2500, clear_parport)

        self.round_active = False

if __name__ == "__main__":
    root = tk.Tk()
    app = RPSApp(root)
    root.mainloop()

