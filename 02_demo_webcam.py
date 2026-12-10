"""
=============================================================
Rock Paper Scissors - DEMO WEBCAM TEMPS REEL
=============================================================
Ce script ouvre la webcam et te permet de jouer contre l'IA
en temps reel : Pierre, Feuille, Ciseaux !
auteur : ARIOUI Mohamed Achraf Ouassim

=============================================================

UTILISATION :
    python 02_demo_webcam.py

TOUCHES :
    - ESPACE : capturer ton geste et jouer un round
    - R : reset le score
    - Q : quitter
=============================================================
"""

import cv2
import numpy as np
import tensorflow as tf
import random
import time

# CONFIGURATION

# Essaie d'abord MobileNet, sinon CNN simple
try:
    model = tf.keras.models.load_model('models/mobilenet_final.keras')
    MODEL_NAME = "MobileNetV2"
    IMG_SIZE = 224
    print(f"Modele charge : MobileNetV2 (224x224)")
except:
    try:
        model = tf.keras.models.load_model('models/cnn_simple_final.keras')
        MODEL_NAME = "CNN Simple"
        IMG_SIZE = 150
        print(f"Modele charge : CNN Simple (150x150)")
    except:
        print("ERREUR : Aucun modele trouve dans 'models/'")
        print("Lance d'abord 01_exploration_et_training.py")
        exit()

CLASS_NAMES = ['rock', 'paper', 'scissors']
CLASS_EMOJIS = {'rock': 'PIERRE', 'paper': 'FEUILLE', 'scissors': 'CISEAUX'}

# Scores
score_joueur = 0
score_ia = 0
score_egalite = 0

# FONCTIONS DU JEU


def preprocess_frame(frame, roi):
    """Pretraiter la zone de la main pour la prediction"""
    x, y, w, h = roi
    hand_region = frame[y:y+h, x:x+w]
    hand_resized = cv2.resize(hand_region, (IMG_SIZE, IMG_SIZE))
    hand_normalized = hand_resized.astype('float32') / 255.0
    hand_batch = np.expand_dims(hand_normalized, axis=0)
    return hand_batch

def predict_gesture(model, processed_frame):
    """Predire le geste a partir de l'image traitee"""
    predictions = model.predict(processed_frame, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx]
    return CLASS_NAMES[class_idx], confidence

def ia_choice():
    """L'IA choisit aleatoirement"""
    return random.choice(CLASS_NAMES)

def determine_winner(player, computer):
    """Determiner le gagnant"""
    if player == computer:
        return "EGALITE"
    elif (player == 'rock' and computer == 'scissors') or \
         (player == 'paper' and computer == 'rock') or \
         (player == 'scissors' and computer == 'paper'):
        return "JOUEUR GAGNE"
    else:
        return "IA GAGNE"

def draw_result_on_frame(frame, player_gesture, player_conf, ia_gesture, result):
    """Dessiner les resultats sur l'image"""
    h, w = frame.shape[:2]

    # Fond semi-transparent pour les resultats
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h-200), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Texte du joueur
    cv2.putText(frame, f"TOI : {CLASS_EMOJIS[player_gesture]} ({player_conf*100:.1f}%)",
                (20, h-150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Texte de l'IA
    cv2.putText(frame, f"IA  : {CLASS_EMOJIS[ia_gesture]}",
                (20, h-110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Resultat
    if result == "JOUEUR GAGNE":
        color = (0, 255, 0)  # Vert
    elif result == "IA GAGNE":
        color = (0, 0, 255)  # Rouge
    else:
        color = (0, 255, 255)  # Jaune

    cv2.putText(frame, result, (20, h-60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # Score
    cv2.putText(frame, f"Score - Toi: {score_joueur}  IA: {score_ia}  Egalite: {score_egalite}",
                (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return frame



#  WEBCAM


print("\n" + "="*50)
print("ROCK PAPER SCISSORS - DEMO WEBCAM")
print("="*50)
print(f"Modele utilise : {MODEL_NAME}")
print("\nCommandes :")
print("  ESPACE = Jouer un round (montre ton geste dans le cadre vert)")
print("  R = Reset le score")
print("  Q = Quitter")
print("="*50)

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERREUR : Impossible d'ouvrir la webcam")
    exit()

# Taille de la fenetre
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Region d'interet (ou placer la main)
# Ajuste ces valeurs selon ta webcam
roi_x, roi_y, roi_w, roi_h = 350, 50, 250, 250

last_result = None
show_result_until = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Miroir (plus naturel)
    frame = cv2.flip(frame, 1)
    display_frame = frame.copy()

    # Dessiner la zone ROI (ou mettre la main)
    cv2.rectangle(display_frame, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h),
                  (0, 255, 0), 3)
    cv2.putText(display_frame, "Place ta main ici",
                (roi_x, roi_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Titre
    cv2.putText(display_frame, "ROCK PAPER SCISSORS vs IA",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(display_frame, f"Modele: {MODEL_NAME}",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(display_frame, "ESPACE=Jouer  R=Reset  Q=Quitter",
                (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Score en haut a droite
    cv2.putText(display_frame, f"Toi:{score_joueur} IA:{score_ia} Nul:{score_egalite}",
                (350, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Afficher le dernier resultat
    if last_result and time.time() < show_result_until:
        display_frame = draw_result_on_frame(
            display_frame,
            last_result['player'],
            last_result['confidence'],
            last_result['ia'],
            last_result['winner']
        )

    # Afficher la frame
    cv2.imshow('Rock Paper Scissors vs IA', display_frame)

    # Gestion des touches
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('r'):
        score_joueur = 0
        score_ia = 0
        score_egalite = 0
        last_result = None
        print("Score reinitialise !")

    elif key == ord(' '):  # ESPACE = jouer
        # Countdown 3-2-1
        for countdown in [3, 2, 1]:
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            temp = frame.copy()
            cv2.rectangle(temp, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 255, 0), 3)
            cv2.putText(temp, str(countdown), (roi_x + 100, roi_y + 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 8)
            cv2.imshow('Rock Paper Scissors vs IA', temp)
            cv2.waitKey(700)

        # Capturer le geste
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)

        # Predire
        processed = preprocess_frame(frame, (roi_x, roi_y, roi_w, roi_h))
        player_gesture, confidence = predict_gesture(model, processed)

        # L'IA joue
        ia_gesture = ia_choice()

        # Resultat
        winner = determine_winner(player_gesture, ia_gesture)

        # Mettre a jour le score
        if winner == "JOUEUR GAGNE":
            score_joueur += 1
        elif winner == "IA GAGNE":
            score_ia += 1
        else:
            score_egalite += 1

        last_result = {
            'player': player_gesture,
            'confidence': confidence,
            'ia': ia_gesture,
            'winner': winner
        }
        show_result_until = time.time() + 5  # Afficher 5 secondes

        print(f"Toi: {CLASS_EMOJIS[player_gesture]} ({confidence*100:.1f}%) | "
              f"IA: {CLASS_EMOJIS[ia_gesture]} | "
              f"=> {winner}")

# Nettoyage
cap.release()
cv2.destroyAllWindows()

print(f"\n{'='*50}")
print(f"SCORE FINAL")
print(f"  Joueur  : {score_joueur}")
print(f"  IA      : {score_ia}")
print(f"  Egalite : {score_egalite}")
print(f"{'='*50}")