import cv2
import mediapipe as mp
import time
import random

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands()
FINGER_TIPS = [8, 12, 16, 20]

def get_gesture(hand_landmarks):
    fingers = []
    for tip in FINGER_TIPS:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    if fingers == [0, 0, 0, 0]:
        return "Rock"
    elif fingers == [1, 1, 1, 1]:
        return "Paper"
    elif fingers[:2] == [1, 1] and fingers[2:] == [0, 0]:
        return "Scissors"
    else:
        return "Unknown"

def decide_winner(player, computer):
    if player == computer:
        return "Draw"
    if (player == "Rock" and computer == "Scissors") or \
       (player == "Paper" and computer == "Rock") or \
       (player == "Scissors" and computer == "Paper"):
        return "You Win!"
    return "Computer Wins!"

# stability tracking
stable_gesture, stable_since = None, None
HOLD_TIME = 1.0

moves = ["Rock", "Paper", "Scissors"]
comp_move = None
winner_label = ""

player_score = 0
computer_score = 0
GAME_OVER = False

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesture_text = "Waiting..."

    if not GAME_OVER and results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        current = get_gesture(hand_landmarks)

        if current == stable_gesture:
            if time.time() - stable_since >= HOLD_TIME:
                gesture_text = f"Locked: {current}"
                if current in moves and comp_move is None:
                    comp_move = random.choice(moves)
                    winner_label = decide_winner(current, comp_move)

                    if winner_label == "You Win!":
                        player_score += 1
                    elif winner_label == "Computer Wins!":
                        computer_score += 1

                    # 🔧 check for game over
                    if player_score >= 5 or computer_score >= 5:
                        GAME_OVER = True
        else:
            stable_gesture, stable_since = current, time.time()
            comp_move = None
            winner_label = ""

    elif not GAME_OVER:
        comp_move = None
        stable_gesture = None
        winner_label = ""

    # display player gesture
    cv2.putText(frame, f"You: {gesture_text}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    # display computer gesture
    if "Locked" in gesture_text and comp_move:
        cv2.putText(frame, f"Computer: {comp_move}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # display winner of round
    if winner_label:
        cv2.putText(frame, winner_label, (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # display scores
    cv2.putText(frame, f"You: {player_score}", (450, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Computer: {computer_score}", (450, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    # display game over message8
    if GAME_OVER:
        if player_score > computer_score:
            msg = "Game Over! You Won!"
        else:
            msg = "Game Over! Computer Won!"
        cv2.putText(frame, msg, (10, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("RPS", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
