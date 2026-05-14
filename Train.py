
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import cv2
import warnings
warnings.filterwarnings('ignore')

# 1. PATHS
TRAIN_DIR = r"D:\Brain Tumor\Training"
TEST_DIR  = r"D:\Brain Tumor\Testing"
SAVE_DIR  = r"D:\Brain Tumor\results"
os.makedirs(SAVE_DIR, exist_ok=True)

IMG_SIZE    = 224
BATCH_SIZE  = 32
EPOCHS_1    = 10
EPOCHS_2    = 20
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']

# 2. DATA GENERATORS
print("Loading data...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.9, 1.1],
    validation_split=0.2
)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)
val_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print("Classes:", train_gen.class_indices)
print(f"Train: {train_gen.samples} | Val: {val_gen.samples} | Test: {test_gen.samples}")

# 3. MODEL
print("\nBuilding model...")

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(4, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# 4. CALLBACKS
callbacks = [
    ModelCheckpoint(
        os.path.join(SAVE_DIR, 'best_model.h5'),
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1
    ),
    EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-7, verbose=1)
]

# 5. PHASE 1 - FROZEN TRAINING
print("\n--- Phase 1: Frozen Training ---")
history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_1,
    callbacks=callbacks,
    verbose=1
)

# 6. PHASE 2 - FINE TUNING
print("\n--- Phase 2: Fine Tuning ---")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_2,
    callbacks=callbacks,
    verbose=1
)

# 7. TRAINING CURVES
def plot_history(h1, h2):
    acc      = h1.history['accuracy']     + h2.history['accuracy']
    val_acc  = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss     = h1.history['loss']         + h2.history['loss']
    val_loss = h1.history['val_loss']     + h2.history['val_loss']
    epochs   = range(1, len(acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Brain Tumor Detection - Training Results', fontsize=14, fontweight='bold')

    axes[0].plot(epochs, acc,     'b-o', label='Train Accuracy', markersize=3)
    axes[0].plot(epochs, val_acc, 'r-o', label='Val Accuracy',   markersize=3)
    axes[0].axvline(x=len(h1.history['accuracy']), color='gray', linestyle='--', label='Fine-tune start')
    axes[0].set_title('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, loss,     'b-o', label='Train Loss', markersize=3)
    axes[1].plot(epochs, val_loss, 'r-o', label='Val Loss',   markersize=3)
    axes[1].axvline(x=len(h1.history['loss']), color='gray', linestyle='--', label='Fine-tune start')
    axes[1].set_title('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'training_curves.png'), dpi=150)
    plt.show()
    print("Training curves saved!")

plot_history(history1, history2)

# 8. EVALUATION
print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(test_gen, verbose=1)
print(f"\nTest Accuracy : {test_acc*100:.2f}%")
print(f"Test Loss     : {test_loss:.4f}")

y_pred = np.argmax(model.predict(test_gen), axis=1)
y_true = test_gen.classes

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title('Confusion Matrix - Brain Tumor Detection', fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrix.png'), dpi=150)
plt.show()
print("Confusion matrix saved!")

# 9. GRAD-CAM
def get_gradcam(model, img_array, layer_name='top_conv'):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), CLASS_NAMES[pred_index.numpy()]

def show_gradcam_grid(test_dir, model, n=4):
    fig, axes = plt.subplots(n, 3, figsize=(12, n*4))
    fig.suptitle('Grad-CAM Heatmaps - Brain Tumor Detection', fontsize=14, fontweight='bold')

    count = 0
    for cls in CLASS_NAMES:
        if count >= n: break
        cls_dir = os.path.join(test_dir, cls)
        if not os.path.exists(cls_dir): continue
        img_file = os.listdir(cls_dir)[0]
        img_path = os.path.join(cls_dir, img_file)

        img = cv2.imread(img_path)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_array = np.expand_dims(img_rgb / 255.0, axis=0).astype(np.float32)

        heatmap, pred_class = get_gradcam(model, img_array)
        heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        axes[count][0].imshow(img_rgb)
        axes[count][0].set_title(f'Original - Actual: {cls}')
        axes[count][1].imshow(heatmap_resized, cmap='jet')
        axes[count][1].set_title('Grad-CAM Heatmap')
        axes[count][2].imshow(overlay_rgb)
        axes[count][2].set_title(f'Overlay - Predicted: {pred_class}')
        for ax in axes[count]: ax.axis('off')
        count += 1

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'gradcam_results.png'), dpi=150)
    plt.show()
    print("Grad-CAM saved!")

show_gradcam_grid(TEST_DIR, model)

# 10. SAVE MODEL
model.save(os.path.join(SAVE_DIR, 'brain_tumor_final.h5'))
print(f"\nModel saved to: {SAVE_DIR}")
print("\nTraining Complete!")
print(f"Final Test Accuracy: {test_acc*100:.2f}%")