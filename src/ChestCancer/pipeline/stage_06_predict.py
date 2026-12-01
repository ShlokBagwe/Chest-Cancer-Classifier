import os
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input

from ChestCancer import logger


class PredictPipeline:
    CLASSES = ["adenocarcinoma", "large_cell", "normal", "squamous_cell"]
    MODEL_PATH = os.path.join("artifacts", "training", "best_model", "model_v4.h5")

    def __init__(self, filename: str = "inputImage.jpg"):
        self.filename = filename

        try:
            for gpu in tf.config.list_physical_devices("GPU"):
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

        # 1. Load trained model once at initialization
        logger.info(f"Loading model from: {self.MODEL_PATH}")
        self.model = load_model(self.MODEL_PATH)

        # 2. Warm-up prediction on dummy (224, 224, 3) input so first request is fast
        dummy = np.zeros((224, 224, 3), dtype=np.float32)
        dummy_batch = preprocess_input(np.expand_dims(dummy, axis=0))
        self.model.predict(dummy_batch, verbose=0)
        logger.info("Prediction model loaded and warmed up.")

    def predict(self, filename: str = None):
        # 1. Load and preprocess image (224x224, VGG16 preprocess_input)
        image_name = filename or self.filename
        test_image = image.load_img(image_name, target_size=(224, 224))
        test_image = image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)
        test_image = preprocess_input(test_image)

        # 2. Predict class probabilities
        preds = self.model.predict(test_image, verbose=0)[0]
        result = int(np.argmax(preds))
        prediction = self.CLASSES[result]

        # 3. Class probabilities in percent rounded to 1 decimal (alphabetical order)
        percents = preds * 100.0
        probabilities = {
            cls_name: round(float(pct), 1)
            for cls_name, pct in zip(self.CLASSES, percents)
        }

        # 4. Uncertainty check when top - second probability < 15 percentage points
        sorted_percents = np.sort(percents)[::-1]
        uncertain = bool(float(sorted_percents[0] - sorted_percents[1]) < 15.0)

        # 5. Return structured JSON-compatible prediction dict
        return {
            "label": prediction,
            "probabilities": probabilities,
            "uncertain": uncertain,
        }
