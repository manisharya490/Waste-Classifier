import splitfolders
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import keras_tuner as kt

# Dataset directory
input_folder = "garbage_dataset"
output_folder = "output_dataset"

# 1️⃣  Split Dataset (70% Train, 15% Val, 15% Test)
# Only split if output folder doesn't exist to avoid overwriting or duplicates
if not os.path.exists(output_folder):
    print("📂 Splitting dataset into Rain/Val/Test...")
    splitfolders.ratio(input_folder, output=output_folder, seed=1337, ratio=(.7, .15, .15), group_prefix=None, move=False)
    print("✅ Dataset split complete!")
else:
    print("✅ Output dataset directory already exists. Skipping split.")

# 2️⃣  Advanced Augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest"
)

val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

target_size = (224, 224)
batch_size = 32

print("\n--- Training Data ---")
train_data = train_datagen.flow_from_directory(
    os.path.join(output_folder, "train"),
    target_size=target_size,
    batch_size=batch_size,
    class_mode="categorical"
)

print("\n--- Validation Data ---")
val_data = val_test_datagen.flow_from_directory(
    os.path.join(output_folder, "val"),
    target_size=target_size,
    batch_size=batch_size,
    class_mode="categorical"
)

print("\n--- Test Data ---")
test_data = val_test_datagen.flow_from_directory(
    os.path.join(output_folder, "test"),
    target_size=target_size,
    batch_size=batch_size,
    class_mode="categorical"
)

print("\n✅ Classes found:", train_data.class_indices)

# Save class indices for backend
with open("class_indices.json", "w") as f:
    json.dump(train_data.class_indices, f)

# 3️⃣  Hyperparameter Search (Dropout) using Keras Tuner
def build_model(hp):
    base_model = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    model = Sequential()
    model.add(base_model)
    model.add(GlobalAveragePooling2D())
    
    # Tune the dropout rate
    hp_dropout = hp.Float('dropout', min_value=0.2, max_value=0.5, step=0.1)
    model.add(Dropout(hp_dropout))
    
    model.add(Dense(256, activation="relu"))
    model.add(Dropout(0.2))
    model.add(Dense(train_data.num_classes, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=5e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

print("\n🔍 Starting Hyperparameter Search...")
tuner = kt.Hyperband(
    build_model,
    objective='val_accuracy',
    max_epochs=10,
    factor=3,
    directory='kt_dir',
    project_name='waste_classifier_kt'
)

stop_early = EarlyStopping(monitor='val_loss', patience=3)
tuner.search(train_data, epochs=10, validation_data=val_data, callbacks=[stop_early])

best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print(f"✅ Optimal Dropout Rate: {best_hps.get('dropout')}")

# 4️⃣  Build Final Model with Best Hyperparameters
print("\n🏋️ Starting Final Training...")
model = tuner.hypermodel.build(best_hps)

# Callbacks
callbacks = [
    EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6
    ),
    ModelCheckpoint(
        "waste_classifier_model_best.h5",
        save_best_only=True,
        monitor="val_loss",
    ),
]

# Initial Training (Frozen Backbone)
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=callbacks,
)

# 5️⃣  Fine-tuning
print("\n🔧 Starting Fine-tuning...")
base_model = model.layers[0]
base_model.trainable = True
for layer in base_model.layers[:-60]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history_finetune = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    callbacks=callbacks,
)

# Save final model
model.save("waste_classifier_model_finetuned.h5")
print("✅ Improved fine-tuned model saved as waste_classifier_model_finetuned.h5")

# 6️⃣  Evaluate on Test Set
print("\n--- Evaluate on Test Set ---")
test_loss, test_acc = model.evaluate(test_data)
print(f"🏆 Test Strength: Loss={test_loss:.4f}, Accuracy={test_acc*100:.2f}%")
