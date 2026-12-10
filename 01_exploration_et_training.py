"""
=============================================================
Rock Paper Scissors - Classification par Deep Learning
=============================================================
TP Reconnaissance de Formes
Dataset : Rock Paper Scissors (TensorFlow Datasets)
3 classes : Rock, Paper, Scissors
auteur : ARIOUI Mohamed Achraf Ouassim
=============================================================
"""

# PARTIE 1 : INSTALLATION ET IMPORTS

# Si tu es sur Google Colab, décommente ces lignes :
# !pip install tensorflow tensorflow-datasets scikit-learn matplotlib seaborn

import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2, ResNet50
from sklearn.metrics import classification_report, confusion_matrix
import os
import json
import warnings
warnings.filterwarnings('ignore')

print(f"TensorFlow version : {tf.__version__}")
print(f"GPU disponible : {tf.config.list_physical_devices('GPU')}")

# Noms des classes
CLASS_NAMES = ['rock', 'paper', 'scissors']
NUM_CLASSES = 3
IMG_SIZE = 150  # pour le CNN simple
IMG_SIZE_TL = 224  # pour le transfer learning

# Dossier pour sauvegarder les modèles et résultats
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)


# PARTIE 2 : CHARGEMENT DU DATASET

print("\n" + "="*50)
print("CHARGEMENT DU DATASET")
print("="*50)

# Charger le dataset depuis TensorFlow Datasets
(ds_train, ds_test), info = tfds.load(
    'rock_paper_scissors',
    split=['train', 'test'],
    as_supervised=True,
    with_info=True
)

print(f"\nInfos du dataset :")
print(f"  - Images d'entrainement : {info.splits['train'].num_examples}")
print(f"  - Images de test : {info.splits['test'].num_examples}")
print(f"  - Classes : {CLASS_NAMES}")
print(f"  - Taille des images : 300x300x3")


# PARTIE 3 : EXPLORATION DES DONNEES


print("\n" + "="*50)
print("EXPLORATION DES DONNEES")
print("="*50)

# Afficher des exemples de chaque classe
fig, axes = plt.subplots(3, 5, figsize=(15, 9))
fig.suptitle('Exemples du dataset Rock Paper Scissors', fontsize=16)

for class_idx, class_name in enumerate(CLASS_NAMES):
    # Filtrer les images de cette classe
    class_ds = ds_train.filter(lambda img, label: label == class_idx)
    for i, (image, label) in enumerate(class_ds.take(5)):
        axes[class_idx, i].imshow(image.numpy())
        axes[class_idx, i].set_title(class_name)
        axes[class_idx, i].axis('off')

plt.tight_layout()
plt.savefig('results/exemples_dataset.png', dpi=150, bbox_inches='tight')
plt.show()
print("-> Image sauvegardee : results/exemples_dataset.png")

# Compter les images par classe
train_counts = {name: 0 for name in CLASS_NAMES}
for _, label in ds_train:
    train_counts[CLASS_NAMES[label.numpy()]] += 1

print(f"\nDistribution des classes (train) :")
for name, count in train_counts.items():
    print(f"  {name}: {count} images")

# Graphique de distribution
plt.figure(figsize=(8, 5))
plt.bar(train_counts.keys(), train_counts.values(), color=['#e74c3c', '#3498db', '#2ecc71'])
plt.title('Distribution des classes')
plt.ylabel('Nombre d\'images')
plt.savefig('results/distribution_classes.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# PARTIE 4 : PRETRAITEMENT DES DONNEES
# ============================================================

print("\n" + "="*50)
print("PRETRAITEMENT DES DONNEES")
print("="*50)

# --- Fonctions de pretraitement ---

def preprocess_simple(image, label):
    """Pretraitement pour le CNN simple (150x150)"""
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0  # Normalisation [0, 1]
    return image, label

def preprocess_transfer(image, label):
    """Pretraitement pour le transfer learning (224x224)"""
    image = tf.image.resize(image, [IMG_SIZE_TL, IMG_SIZE_TL])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def augment(image, label):
    """Data augmentation"""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    # Rotation aleatoire
    if tf.random.uniform([]) > 0.5:
        image = tf.image.rot90(image, k=tf.random.uniform([], 1, 4, dtype=tf.int32))
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label

# --- Creer les datasets pour le CNN simple ---
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

# Split train en train (80%) + validation (20%)
train_size = info.splits['train'].num_examples
val_size = int(0.2 * train_size)

ds_val = ds_train.take(val_size)
ds_train_split = ds_train.skip(val_size)

# Dataset pour CNN simple
train_ds_simple = (ds_train_split
    .map(preprocess_simple, num_parallel_calls=AUTOTUNE)
    .map(augment, num_parallel_calls=AUTOTUNE)
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

val_ds_simple = (ds_val
    .map(preprocess_simple, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

test_ds_simple = (ds_test
    .map(preprocess_simple, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

# Dataset pour Transfer Learning
train_ds_tl = (ds_train_split
    .map(preprocess_transfer, num_parallel_calls=AUTOTUNE)
    .map(augment, num_parallel_calls=AUTOTUNE)
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

val_ds_tl = (ds_val
    .map(preprocess_transfer, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

test_ds_tl = (ds_test
    .map(preprocess_transfer, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

# Afficher des exemples apres augmentation
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Exemples apres data augmentation', fontsize=16)
for i, (images, labels) in enumerate(train_ds_simple.take(1)):
    for j in range(5):
        axes[0, j].imshow(images[j].numpy())
        axes[0, j].set_title(f"Original - {CLASS_NAMES[labels[j]]}")
        axes[0, j].axis('off')
# Montrer les memes images augmentees differemment
for i, (images, labels) in enumerate(train_ds_simple.take(1)):
    for j in range(5):
        axes[1, j].imshow(images[j].numpy())
        axes[1, j].set_title(f"Augmente - {CLASS_NAMES[labels[j]]}")
        axes[1, j].axis('off')

plt.tight_layout()
plt.savefig('results/data_augmentation.png', dpi=150, bbox_inches='tight')
plt.show()

print("Pretraitement termine !")
print(f"  - Train : ~{train_size - val_size} images")
print(f"  - Validation : ~{val_size} images")
print(f"  - Test : {info.splits['test'].num_examples} images")


# ============================================================
# PARTIE 5 : MODELE 1 - CNN SIMPLE (BASELINE)
# ============================================================

print("\n" + "="*50)
print("MODELE 1 : CNN SIMPLE (BASELINE)")
print("="*50)

def build_cnn_simple():
    model = models.Sequential([
        # Bloc 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloc 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloc 3
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloc 4
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Classification
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    return model

model_cnn = build_cnn_simple()
model_cnn.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model_cnn.summary()

# Callbacks
cnn_callbacks = [
    callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    callbacks.ModelCheckpoint('models/cnn_simple_best.keras', save_best_only=True)
]

# Entrainement
print("\nEntrainement du CNN simple...")
history_cnn = model_cnn.fit(
    train_ds_simple,
    validation_data=val_ds_simple,
    epochs=30,
    callbacks=cnn_callbacks,
    verbose=1
)

# Sauvegarder le modele
model_cnn.save('models/cnn_simple_final.keras')
print("Modele sauvegarde : models/cnn_simple_final.keras")


# ============================================================
# PARTIE 6 : MODELE 2 - MOBILENETV2 (TRANSFER LEARNING)
# ============================================================

print("\n" + "="*50)
print("MODELE 2 : MOBILENETV2 (TRANSFER LEARNING)")
print("="*50)

def build_mobilenet():
    # Charger MobileNetV2 pre-entraine sur ImageNet
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE_TL, IMG_SIZE_TL, 3)
    )
    # Geler les couches du modele de base
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    return model, base_model

model_mobile, base_mobile = build_mobilenet()
model_mobile.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model_mobile.summary()

mobile_callbacks = [
    callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    callbacks.ModelCheckpoint('models/mobilenet_best.keras', save_best_only=True)
]

# Phase 1 : Entrainer seulement les couches ajoutees
print("\nPhase 1 : Entrainement des couches de classification...")
history_mobile_p1 = model_mobile.fit(
    train_ds_tl,
    validation_data=val_ds_tl,
    epochs=10,
    callbacks=mobile_callbacks,
    verbose=1
)

# Phase 2 : Fine-tuning (degeler les dernieres couches)
print("\nPhase 2 : Fine-tuning...")
base_mobile.trainable = True
# Geler tout sauf les 30 dernieres couches
for layer in base_mobile.layers[:-30]:
    layer.trainable = False

model_mobile.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),  # LR plus petit
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history_mobile_p2 = model_mobile.fit(
    train_ds_tl,
    validation_data=val_ds_tl,
    epochs=10,
    callbacks=mobile_callbacks,
    verbose=1
)

model_mobile.save('models/mobilenet_final.keras')
print("Modele sauvegarde : models/mobilenet_final.keras")


# ============================================================
# PARTIE 7 : MODELE 3 - RESNET50 (TRANSFER LEARNING)
# ============================================================

print("\n" + "="*50)
print("MODELE 3 : RESNET50 (TRANSFER LEARNING)")
print("="*50)

def build_resnet():
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE_TL, IMG_SIZE_TL, 3)
    )
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    return model, base_model

model_resnet, base_resnet = build_resnet()
model_resnet.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model_resnet.summary()

resnet_callbacks = [
    callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    callbacks.ModelCheckpoint('models/resnet_best.keras', save_best_only=True)
]

# Phase 1
print("\nPhase 1 : Entrainement des couches de classification...")
history_resnet_p1 = model_resnet.fit(
    train_ds_tl,
    validation_data=val_ds_tl,
    epochs=10,
    callbacks=resnet_callbacks,
    verbose=1
)

# Phase 2 : Fine-tuning
print("\nPhase 2 : Fine-tuning...")
base_resnet.trainable = True
for layer in base_resnet.layers[:-30]:
    layer.trainable = False

model_resnet.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history_resnet_p2 = model_resnet.fit(
    train_ds_tl,
    validation_data=val_ds_tl,
    epochs=10,
    callbacks=resnet_callbacks,
    verbose=1
)

model_resnet.save('models/resnet_final.keras')
print("Modele sauvegarde : models/resnet_final.keras")


# ============================================================
# PARTIE 8 : EVALUATION ET COMPARAISON
# ============================================================

print("\n" + "="*50)
print("EVALUATION ET COMPARAISON DES MODELES")
print("="*50)

def evaluate_model(model, test_dataset, model_name):
    """Evaluer un modele et retourner les metriques"""
    # Predictions
    y_true = []
    y_pred = []
    for images, labels in test_dataset:
        predictions = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(labels.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Accuracy
    accuracy = np.mean(y_true == y_pred)
    print(f"\n--- {model_name} ---")
    print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")

    # Classification report
    print(f"\nRapport de classification :")
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    print(report)

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'Matrice de confusion - {model_name}')
    plt.ylabel('Vrai label')
    plt.xlabel('Label predit')
    plt.savefig(f'results/confusion_{model_name.lower().replace(" ", "_")}.png',
                dpi=150, bbox_inches='tight')
    plt.show()

    return accuracy, report

# Evaluer les 3 modeles
print("\nEvaluation sur le jeu de test...")
acc_cnn, report_cnn = evaluate_model(model_cnn, test_ds_simple, "CNN Simple")
acc_mobile, report_mobile = evaluate_model(model_mobile, test_ds_tl, "MobileNetV2")
acc_resnet, report_resnet = evaluate_model(model_resnet, test_ds_tl, "ResNet50")


# ============================================================
# PARTIE 9 : GRAPHIQUES DE COMPARAISON
# ============================================================

print("\n" + "="*50)
print("GRAPHIQUES DE COMPARAISON")
print("="*50)

# --- Courbes d'apprentissage pour chaque modele ---

def plot_training_history(history, title, filename, history2=None):
    """Tracer les courbes d'apprentissage"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Courbes d\'apprentissage - {title}', fontsize=14)

    # Combiner les historiques si fine-tuning en 2 phases
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    if history2:
        acc += history2.history['accuracy']
        val_acc += history2.history['val_accuracy']
        loss += history2.history['loss']
        val_loss += history2.history['val_loss']

    epochs = range(1, len(acc) + 1)

    # Accuracy
    ax1.plot(epochs, acc, 'b-', label='Train')
    ax1.plot(epochs, val_acc, 'r-', label='Validation')
    ax1.set_title('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(epochs, loss, 'b-', label='Train')
    ax2.plot(epochs, val_loss, 'r-', label='Validation')
    ax2.set_title('Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'results/{filename}.png', dpi=150, bbox_inches='tight')
    plt.show()

plot_training_history(history_cnn, "CNN Simple", "courbes_cnn")
plot_training_history(history_mobile_p1, "MobileNetV2", "courbes_mobilenet", history_mobile_p2)
plot_training_history(history_resnet_p1, "ResNet50", "courbes_resnet", history_resnet_p2)

# --- Comparaison finale ---
plt.figure(figsize=(10, 6))
models_names = ['CNN Simple', 'MobileNetV2', 'ResNet50']
accuracies = [acc_cnn, acc_mobile, acc_resnet]
colors = ['#e74c3c', '#3498db', '#2ecc71']

bars = plt.bar(models_names, [a * 100 for a in accuracies], color=colors, edgecolor='black')
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
             f'{acc*100:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)

plt.title('Comparaison des modeles - Accuracy sur le jeu de test', fontsize=14)
plt.ylabel('Accuracy (%)')
plt.ylim(0, 105)
plt.grid(axis='y', alpha=0.3)
plt.savefig('results/comparaison_modeles.png', dpi=150, bbox_inches='tight')
plt.show()

# Sauvegarder les resultats
results = {
    'CNN Simple': {'accuracy': float(acc_cnn)},
    'MobileNetV2': {'accuracy': float(acc_mobile)},
    'ResNet50': {'accuracy': float(acc_resnet)},
    'meilleur_modele': models_names[np.argmax(accuracies)]
}

with open('results/resultats.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n" + "="*50)
print("RESULTATS FINAUX")
print("="*50)
print(f"\n  CNN Simple    : {acc_cnn*100:.2f}%")
print(f"  MobileNetV2   : {acc_mobile*100:.2f}%")
print(f"  ResNet50      : {acc_resnet*100:.2f}%")
print(f"\n  Meilleur modele : {results['meilleur_modele']}")
print(f"\nTous les resultats sont dans le dossier 'results/'")
print(f"Tous les modeles sont dans le dossier 'models/'")
print("="*50)
