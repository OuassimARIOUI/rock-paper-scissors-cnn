===========================================================
ROCK PAPER SCISSORS - RECONNAISSANCE DE FORMES PAR CNN
===========================================================

STRUCTURE DU PROJET :
--------------------
rock_paper_scissors/
  01_exploration_et_training.py   <- Entrainement des 3 modeles
  02_demo_webcam.py               <- Demo temps reel avec webcam
  README.txt                      <- Ce fichier

DOSSIERS CREES AUTOMATIQUEMENT :
  models/     <- Modeles sauvegardes (.keras)
  results/    <- Graphiques et metriques


INSTALLATION :
--------------
pip install tensorflow tensorflow-datasets opencv-python
pip install scikit-learn matplotlib seaborn numpy


ETAPES :
--------
1. Lance 01_exploration_et_training.py
   -> Charge le dataset
   -> Entraine 3 modeles (CNN, MobileNetV2, ResNet50)
   -> Compare les resultats
   -> Sauvegarde tout dans models/ et results/

2. Lance 02_demo_webcam.py
   -> Ouvre ta webcam
   -> Place ta main dans le cadre vert
   -> Appuie sur ESPACE pour jouer
   -> Q pour quitter


SUR GOOGLE COLAB :
------------------
- Copie le contenu de 01_exploration_et_training.py
  dans un notebook Colab
- Active le GPU : Runtime > Change runtime type > GPU
- Le dataset se telecharge automatiquement
- Pour la demo webcam, fais-le en local (pas sur Colab)


MODELES COMPARES :
------------------
1. CNN Simple      : reseau convolutif from scratch
2. MobileNetV2     : transfer learning + fine-tuning
3. ResNet50        : transfer learning + fine-tuning