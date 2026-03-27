import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from tensorflow.keras.models import load_model


# --- 1. Predictor Class ---
class Predictor:
    def __init__(self, model_path):
        # Load the model once when the application starts
        try:
            self.model = load_model(model_path)
            print(f"Model '{model_path}' loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None

    def predict(self, image):
        if self.model is None:
            raise ValueError("Model not loaded.")

        prediction = self.model.predict(image)[0]
        prediction_class = np.argmax(prediction)
        confidence = prediction[prediction_class]
        return prediction_class, confidence


# --- 2. Preprocessing Function ---
def preprocess_image(img) -> np.ndarray:
    if isinstance(img, str):
        img = Image.open(img)

    img = img.convert("L")
    img = ImageOps.invert(img)
    arr = np.array(img)

    coords = np.argwhere(arr > 20)
    if coords.size == 0:
        arr = np.zeros((28, 28), dtype=np.float32)
        return arr.reshape(1, 28, 28, 1)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    arr = arr[y0:y1, x0:x1]
    img = Image.fromarray(arr)

    img.thumbnail((20, 20), Image.Resampling.LANCZOS)

    new_img = Image.new("L", (28, 28), 0)

    x = (28 - img.width) // 2
    y = (28 - img.height) // 2
    new_img.paste(img, (x, y))

    arr = np.array(new_img).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)

    return arr


# --- 3. UI Class ---
class MNISTStudio:
    def __init__(self, root, predictor):
        self.root = root
        self.predictor = predictor  # Store the predictor instance

        self.root.title("MNIST Studio - Reconnaissance de chiffres")
        self.root.geometry("700x500")
        self.root.configure(bg="#f0f0f0")

        # Set up drawing state
        self.last_x, self.last_y = None, None

        # Create an off-screen image to save the drawing
        self.image = Image.new("L", (300, 300), 255)
        self.draw = ImageDraw.Draw(self.image)

        self.setup_ui()

    def setup_ui(self):
        # --- Header ---
        header = tk.Frame(self.root, bg="#ffffff", height=50, relief="flat")
        header.pack(fill="x", pady=(0, 10))
        tk.Label(header, text="🧠 MNIST Studio", font=("Arial", 14, "bold"), bg="#ffffff").pack(side="left", padx=20)

        # --- Main Container ---
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(expand=True, fill="both", padx=20)

        # --- Left Column: Drawing Area ---
        left_col = tk.Frame(main_frame, bg="#f0f0f0")
        left_col.pack(side="left", padx=10)

        tk.Label(left_col, text="Dessinez un chiffre", font=("Arial", 12, "bold"), bg="#f0f0f0").pack(anchor="w")

        self.canvas = tk.Canvas(left_col, width=300, height=300, bg="white", highlightthickness=2,
                                highlightbackground="#d0d0d0")
        self.canvas.pack(pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_coords)

        btn_frame = tk.Frame(left_col, bg="#f0f0f0")
        btn_frame.pack(fill="x")

        tk.Button(btn_frame, text="🔍 Prédire", command=self.predict, bg="#2c3e50", fg="white", width=15).pack(
            side="left", padx=5)
        tk.Button(btn_frame, text="🧹 Effacer", command=self.clear_canvas, bg="#bdc3c7", width=15).pack(side="right",
                                                                                                       padx=5)

        # --- Right Column: Results ---
        right_col = tk.Frame(main_frame, bg="#f0f0f0")
        right_col.pack(side="left", expand=True, fill="both", padx=10)

        # Result Card
        res_card = tk.Frame(right_col, bg="white", highlightthickness=1, highlightbackground="#e0e0e0")
        res_card.pack(fill="x", pady=(25, 10), ipady=20)
        tk.Label(res_card, text="🏆 Résultat principal", font=("Arial", 9), bg="white", fg="gray").pack(pady=5)
        self.res_label = tk.Label(res_card, text="-", font=("Arial", 64, "bold"), bg="white")
        self.res_label.pack()

        # Stats Row
        stats_frame = tk.Frame(right_col, bg="#f0f0f0")
        stats_frame.pack(fill="x")

        # Confidence Card
        conf_card = tk.Frame(stats_frame, bg="white", highlightthickness=1, highlightbackground="#e0e0e0")
        conf_card.pack(side="left", expand=True, fill="both", padx=(0, 5), ipady=10)
        tk.Label(conf_card, text="📊 Confiance", font=("Arial", 8), bg="white").pack()
        self.conf_val = tk.Label(conf_card, text="0.0%", font=("Arial", 14, "bold"), bg="white")
        self.conf_val.pack()

        # Status Card
        stat_card = tk.Frame(stats_frame, bg="white", highlightthickness=1, highlightbackground="#e0e0e0")
        stat_card.pack(side="left", expand=True, fill="both", padx=(5, 0), ipady=10)
        tk.Label(stat_card, text="🟢 État", font=("Arial", 8), bg="white").pack()
        self.stat_val = tk.Label(stat_card, text="Prêt", font=("Arial", 10), bg="white", fg="green")
        self.stat_val.pack()

    def paint(self, event):
        if self.last_x and self.last_y:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y, width=15, fill="black",
                                    capstyle="round", smooth=True)
            self.draw.line([self.last_x, self.last_y, event.x, event.y], fill=0, width=15)

        self.last_x, self.last_y = event.x, event.y

    def reset_coords(self, event):
        self.last_x, self.last_y = None, None

    def clear_canvas(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, 300, 300], fill=255)
        self.res_label.config(text="-")
        self.conf_val.config(text="0.0%", fg="black")
        self.stat_val.config(text="Prêt", fg="green")

    def predict(self):
        try:
            # 1. Update status
            self.stat_val.config(text="Calcul...", fg="orange")
            self.root.update()

            # 2. Preprocess the drawing
            processed_img = preprocess_image(self.image)

            # 3. Get prediction from the model
            pred_class, confidence = self.predictor.predict(processed_img)

            # 4. Implement Threshold Logic
            threshold = 0.8  # 80% confidence

            if confidence < threshold:
                # If below 80%, show a question mark and raise a warning
                self.res_label.config(text="?")
                self.conf_val.config(text=f"{confidence * 100:.1f}%", fg="red")
                self.stat_val.config(text="Non reconnu", fg="red")

                # Pop-up message box
                messagebox.showwarning(
                    "Entrée non reconnue",
                    "Confiance trop faible. Veuillez dessiner un chiffre clair (0–9)."
                )
            else:
                # 5. Update the UI with successful results
                self.res_label.config(text=str(pred_class))
                self.conf_val.config(text=f"{confidence * 100:.1f}%", fg="black")
                self.stat_val.config(text="Prédiction OK", fg="blue")

        except Exception as e:
            print(f"Prediction error: {e}")
            self.stat_val.config(text="Erreur Modèle", fg="red")
            messagebox.showerror("Erreur", f"Impossible de faire la prédiction:\n{e}")


if __name__ == "__main__":
    MODEL_PATH = "model/mnist_cnn 2.h5"

    model_predictor = Predictor(MODEL_PATH)

    # Start the UI and pass the predictor into it
    root = tk.Tk()
    app = MNISTStudio(root, model_predictor)
    root.mainloop()