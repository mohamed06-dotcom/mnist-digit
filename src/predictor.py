from tensorflow.keras.models import load_model
import numpy as np

class Predictor:
  def __init__(self, model_path):
    self.model = load_model(model_path)

  def predict(self, image):
    prediction = self.model.predict(image)[0]
    prediction_class = np.argmax(prediction)
    confidence = prediction[prediction_class]
    return prediction_class, confidence