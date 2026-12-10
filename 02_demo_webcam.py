"""
=============================================================
Rock Paper Scissors - DEMO WEBCAM TEMPS REEL
=============================================================
Interface graphique stylisee avec Tkinter + OpenCV
Joue contre l'IA en temps reel !

Auteur : ARIOUI Mohamed Achraf Ouassim
Projet M2 - Traitement de Documents Numeriques
=============================================================

UTILISATION :
    python 02_demo_webcam.py

TOUCHES :
    - ESPACE : capturer ton geste et jouer un round
    - R : reset le score
    - Q / Echap : quitter
=============================================================
"""

import cv2
import numpy as np
import tensorflow as tf
import random
import time
import os
import tkinter as tk
from PIL import Image, ImageTk
import threading

# ============================================================
# CHARGEMENT DU MODELE
# ============================================================

MODEL_PATH = None
for path in ['models/mobilenet_final.keras', 'models/mobilenet_best.keras',
             'models/cnn_simple_final.keras', 'models/cnn_simple_best.keras',
             'models/resnet_final.keras', 'models/resnet_best.keras']:
    if os.path.exists(path):
        MODEL_PATH = path
        break

if MODEL_PATH is None:
    print("ERREUR : Aucun modele trouve dans 'models/'")
    print("Place tes fichiers .keras dans le dossier 'models/'")
    exit()

print(f"Chargement du modele : {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)

input_shape = model.input_shape
IMG_SIZE = input_shape[1]
MODEL_NAME = "MobileNetV2" if "mobilenet" in MODEL_PATH else "ResNet50" if "resnet" in MODEL_PATH else "CNN Simple"
print(f"Modele charge : {MODEL_NAME} ({IMG_SIZE}x{IMG_SIZE})")

CLASS_NAMES = ['paper', 'rock', 'scissors']
CLASS_DISPLAY = {'paper': 'FEUILLE', 'rock': 'PIERRE', 'scissors': 'CISEAUX'}
CLASS_EMOJIS_TXT = {'paper': '[FEUILLE]', 'rock': '[PIERRE]', 'scissors': '[CISEAUX]'}

# ============================================================
# COULEURS
# ============================================================

BG_DARK = "#0f0e17"
BG_CARD = "#1a1a2e"
BG_HEADER = "#16213e"
BG_ACCENT = "#0f3460"
RED = "#e94560"
GREEN = "#00d68f"
YELLOW = "#ffaa00"
BLUE = "#00b4d8"
WHITE = "#ffffff"
GRAY = "#7f8c8d"

# ============================================================
# FONCTIONS JEU
# ============================================================

def predict_gesture(frame, roi):
    x, y, w, h = roi
    hand = frame[y:y+h, x:x+w]
    hand = cv2.resize(hand, (IMG_SIZE, IMG_SIZE))
    hand = hand.astype('float32') / 255.0
    hand = np.expand_dims(hand, axis=0)
    preds = model.predict(hand, verbose=0)
    idx = np.argmax(preds[0])
    return CLASS_NAMES[idx], preds[0][idx], preds[0]

def ia_choice():
    return random.choice(CLASS_NAMES)

def who_wins(player, ia):
    if player == ia:
        return "draw"
    if (player == 'rock' and ia == 'scissors') or \
       (player == 'paper' and ia == 'rock') or \
       (player == 'scissors' and ia == 'paper'):
        return "player"
    return "ia"

# ============================================================
# APPLICATION
# ============================================================

class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Rock Paper Scissors vs IA")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(False, False)

        # Scores
        self.s_player = 0
        self.s_ia = 0
        self.s_draw = 0
        self.round = 0
        self.history = []
        self.busy = False
        self.last_winner = None

        # Webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("ERREUR : Webcam inaccessible")
            exit()
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.roi = (350, 80, 230, 230)
        self.build_ui()
        self.bind_keys()
        self.tick()
        self.root.mainloop()

    # -------------------------------------------------------
    # UI
    # -------------------------------------------------------
    def build_ui(self):

        # === HEADER ===
        hdr = tk.Frame(self.root, bg=BG_HEADER, height=60)
        hdr.pack(fill='x')
        hdr.pack_propagate(False)
        f = tk.Frame(hdr, bg=BG_HEADER)
        f.pack(expand=True)
        tk.Label(f, text="ROCK  PAPER  SCISSORS",
                 font=("Segoe UI", 20, "bold"), bg=BG_HEADER, fg=WHITE).pack(side='left')
        tk.Label(f, text="  vs IA", font=("Segoe UI", 20), bg=BG_HEADER, fg=RED).pack(side='left')

        # === BODY : gauche (cam) + droite (panel) ===
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(fill='both', expand=True, padx=12, pady=8)

        # -- Webcam --
        left = tk.Frame(body, bg=BG_DARK)
        left.pack(side='left')

        tk.Label(left, text="CAMERA EN DIRECT",
                 font=("Segoe UI", 10, "bold"), bg=BG_DARK, fg=BLUE).pack(anchor='w')

        self.canvas = tk.Canvas(left, width=640, height=480, bg='black',
                                highlightthickness=2, highlightbackground=BG_ACCENT)
        self.canvas.pack(pady=(4, 0))

        bar = tk.Frame(left, bg=BG_CARD)
        bar.pack(fill='x', pady=(6, 0))
        tk.Label(bar, text="  ESPACE = Jouer   |   R = Reset   |   Q = Quitter  ",
                 font=("Consolas", 9), bg=BG_CARD, fg=GRAY, pady=5).pack()

        # -- Panel droit --
        right = tk.Frame(body, bg=BG_DARK, width=270)
        right.pack(side='right', fill='y', padx=(12, 0))
        right.pack_propagate(False)

        # SCOREBOARD
        tk.Label(right, text="SCOREBOARD", font=("Segoe UI", 12, "bold"),
                 bg=BG_CARD, fg=YELLOW, pady=6).pack(fill='x')

        sc = tk.Frame(right, bg=BG_CARD)
        sc.pack(fill='x')

        # Joueur
        r1 = tk.Frame(sc, bg=BG_CARD)
        r1.pack(fill='x', padx=12, pady=(8, 4))
        tk.Label(r1, text="JOUEUR", font=("Segoe UI", 10, "bold"),
                 bg=BG_CARD, fg=GREEN).pack(side='left')
        self.lb_sp = tk.Label(r1, text="0", font=("Segoe UI", 26, "bold"),
                              bg=BG_CARD, fg=GREEN)
        self.lb_sp.pack(side='right')

        tk.Frame(sc, bg=BG_ACCENT, height=1).pack(fill='x', padx=12)

        # IA
        r2 = tk.Frame(sc, bg=BG_CARD)
        r2.pack(fill='x', padx=12, pady=4)
        tk.Label(r2, text="IA", font=("Segoe UI", 10, "bold"),
                 bg=BG_CARD, fg=RED).pack(side='left')
        self.lb_si = tk.Label(r2, text="0", font=("Segoe UI", 26, "bold"),
                              bg=BG_CARD, fg=RED)
        self.lb_si.pack(side='right')

        tk.Frame(sc, bg=BG_ACCENT, height=1).pack(fill='x', padx=12)

        # Egalite
        r3 = tk.Frame(sc, bg=BG_CARD)
        r3.pack(fill='x', padx=12, pady=(4, 8))
        tk.Label(r3, text="EGALITE", font=("Segoe UI", 9),
                 bg=BG_CARD, fg=YELLOW).pack(side='left')
        self.lb_sd = tk.Label(r3, text="0", font=("Segoe UI", 18),
                              bg=BG_CARD, fg=YELLOW)
        self.lb_sd.pack(side='right')

        self.lb_round = tk.Label(right, text="Round 0",
                                  font=("Segoe UI", 9), bg=BG_DARK, fg=GRAY)
        self.lb_round.pack(pady=6)

        # ZONE RESULTAT
        self.res_frame = tk.Frame(right, bg=BG_CARD, height=190)
        self.res_frame.pack(fill='x')
        self.res_frame.pack_propagate(False)
        self.res_inner = tk.Frame(self.res_frame, bg=BG_CARD)
        self.res_inner.pack(expand=True, fill='both')
        self._show_waiting()

        # HISTORIQUE
        tk.Label(right, text="HISTORIQUE", font=("Segoe UI", 9, "bold"),
                 bg=BG_CARD, fg=GRAY, pady=4).pack(fill='x', pady=(8, 0))
        self.lb_hist = tk.Label(right, text="Aucun round",
                                font=("Consolas", 9), bg=BG_CARD, fg=GRAY,
                                justify='left', anchor='nw')
        self.lb_hist.pack(fill='both', expand=True, padx=6, pady=4)

        # BOUTONS
        bf = tk.Frame(right, bg=BG_DARK)
        bf.pack(fill='x', pady=(8, 0))
        self.btn_play = tk.Button(bf, text="JOUER", font=("Segoe UI", 12, "bold"),
                                   bg=RED, fg=WHITE, activebackground="#c4384f",
                                   relief='flat', cursor='hand2', pady=6,
                                   command=self.play)
        self.btn_play.pack(fill='x', pady=(0, 4))
        tk.Button(bf, text="Reset", font=("Segoe UI", 10),
                  bg=BG_ACCENT, fg=WHITE, activebackground="#1a4080",
                  relief='flat', cursor='hand2', pady=3,
                  command=self.reset).pack(fill='x')

    # -------------------------------------------------------
    def bind_keys(self):
        self.root.bind('<space>', lambda e: self.play())
        self.root.bind('r', lambda e: self.reset())
        self.root.bind('R', lambda e: self.reset())
        self.root.bind('q', lambda e: self.quit())
        self.root.bind('Q', lambda e: self.quit())
        self.root.bind('<Escape>', lambda e: self.quit())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    # -------------------------------------------------------
    def tick(self):
        """Boucle camera 30 fps"""
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            x, y, w, h = self.roi

            # Couleur du cadre selon etat
            if self.busy:
                c = (0, 0, 255)
                t = 4
            elif self.last_winner == 'player':
                c = (0, 220, 100)
                t = 4
            elif self.last_winner == 'ia':
                c = (60, 60, 230)
                t = 4
            else:
                c = (0, 200, 255)
                t = 2

            cv2.rectangle(frame, (x, y), (x+w, y+h), c, t)
            if not self.busy:
                cv2.putText(frame, "Place ta main ici", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 2)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.canvas.create_image(0, 0, anchor='nw', image=img)
            self.canvas._img = img

        self.root.after(33, self.tick)

    # -------------------------------------------------------
    def _clear_res(self):
        for w in self.res_inner.winfo_children():
            w.destroy()

    def _show_waiting(self):
        self._clear_res()
        tk.Label(self.res_inner, text="Appuie sur ESPACE\npour jouer !",
                 font=("Segoe UI", 13), bg=BG_CARD, fg=GRAY,
                 justify='center').pack(expand=True)

    def _show_cd(self, n):
        self._clear_res()
        color = RED if n == 1 else YELLOW if n == 2 else BLUE
        tk.Label(self.res_inner, text=str(n) if isinstance(n, int) else n,
                 font=("Segoe UI", 55, "bold"), bg=BG_CARD, fg=color
                 ).pack(expand=True)

    # -------------------------------------------------------
    def play(self):
        if self.busy:
            return
        self.busy = True
        self.last_winner = None
        self.btn_play.config(state='disabled', bg=BG_ACCENT)
        threading.Thread(target=self._do_round, daemon=True).start()

    def _do_round(self):
        for n in [3, 2, 1]:
            self.root.after(0, self._show_cd, n)
            time.sleep(0.7)
        self.root.after(0, self._show_cd, "GO!")
        time.sleep(0.3)

        ret, frame = self.cap.read()
        if not ret:
            self.busy = False
            return
        frame = cv2.flip(frame, 1)
        gesture, conf, probs = predict_gesture(frame, self.roi)
        ia = ia_choice()
        w = who_wins(gesture, ia)
        self.root.after(0, self._finish_round, gesture, conf, ia, w)

    def _finish_round(self, gesture, conf, ia, w):
        self.busy = False
        self.round += 1
        self.last_winner = w

        if w == "player":
            self.s_player += 1
            txt = "TU GAGNES !"
            col = GREEN
        elif w == "ia":
            self.s_ia += 1
            txt = "IA GAGNE !"
            col = RED
        else:
            self.s_draw += 1
            txt = "EGALITE !"
            col = YELLOW

        # Scores
        self.lb_sp.config(text=str(self.s_player))
        self.lb_si.config(text=str(self.s_ia))
        self.lb_sd.config(text=str(self.s_draw))
        self.lb_round.config(text=f"Round {self.round}")

        # Panel resultat
        self._clear_res()

        tk.Label(self.res_inner, text=f"JOUEUR :  {CLASS_DISPLAY[gesture]}",
                 font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=GREEN
                 ).pack(anchor='w', padx=10, pady=(12, 0))
        tk.Label(self.res_inner, text=f"   Confiance : {conf*100:.1f}%",
                 font=("Segoe UI", 9), bg=BG_CARD, fg=GRAY
                 ).pack(anchor='w', padx=10)

        tk.Label(self.res_inner, text="VS",
                 font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=GRAY).pack(pady=2)

        tk.Label(self.res_inner, text=f"IA :  {CLASS_DISPLAY[ia]}",
                 font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=RED
                 ).pack(anchor='w', padx=10)

        tk.Label(self.res_inner, text=txt,
                 font=("Segoe UI", 16, "bold"), bg=BG_CARD, fg=col
                 ).pack(pady=(8, 10))

        # Historique
        sym = "W" if w == "player" else "L" if w == "ia" else "D"
        self.history.append(
            f"R{self.round}: {CLASS_DISPLAY[gesture]} vs {CLASS_DISPLAY[ia]}  [{sym}]"
        )
        self.lb_hist.config(text="\n".join(self.history[-8:]))

        # Bouton
        self.btn_play.config(state='normal', bg=RED)

        print(f"R{self.round}: Toi={CLASS_DISPLAY[gesture]} ({conf*100:.1f}%)  "
              f"IA={CLASS_DISPLAY[ia]}  => {txt}")

    # -------------------------------------------------------
    def reset(self):
        self.s_player = self.s_ia = self.s_draw = self.round = 0
        self.history.clear()
        self.last_winner = None
        self.lb_sp.config(text="0")
        self.lb_si.config(text="0")
        self.lb_sd.config(text="0")
        self.lb_round.config(text="Round 0")
        self.lb_hist.config(text="Aucun round")
        self._show_waiting()
        print("Reset !")

    def quit(self):
        print(f"\nSCORE FINAL : Joueur {self.s_player} - IA {self.s_ia} - Egalite {self.s_draw}")
        self.cap.release()
        self.root.destroy()

# ============================================================
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  ROCK PAPER SCISSORS vs IA")
    print(f"  Modele : {MODEL_NAME} ({IMG_SIZE}x{IMG_SIZE})")
    print("="*50 + "\n")
    app = App()