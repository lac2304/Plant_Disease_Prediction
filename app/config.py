import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH_KERAS = os.path.join(BASE_DIR, "models", "plant_disease_model.keras")
MODEL_PATH_H5 = os.path.join(BASE_DIR, "models", "plant_disease_model.h5")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "models", "class_names.json")

IMG_HEIGHT = 300
IMG_WIDTH = 300

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_BATCH_SIZE = 10
