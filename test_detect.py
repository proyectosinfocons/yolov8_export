from ultralytics import YOLO
import torch
import os

class CrimeDetector:
    """
    Clase para detección de actos criminales (incendio o robo)
    usando un modelo YOLOv8 entrenado.
    """

    def __init__(self, model_path="runs/detect/train/weights/best.pt"):
        """
        Inicializa el detector cargando el modelo YOLO.
        """
        # Verificar dispositivo disponible
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 Dispositivo usado: {self.device}")

        # Verificar que el modelo exista
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No se encontró el modelo: {model_path}")

        # Cargar el modelo YOLO entrenado
        self.model = YOLO(model_path)
        print(f"✅ Modelo cargado correctamente desde: {model_path}")

    def detect(self, image_path, conf_threshold=0.4, show=True):
        """
        Realiza la detección sobre una imagen dada.

        Parámetros:
        - image_path (str): Ruta completa de la imagen.
        - conf_threshold (float): Umbral de confianza.
        - show (bool): Mostrar ventana con resultados.

        Retorna:
        - Lista de detecciones con nombre de clase y confianza.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"No se encontró la imagen: {image_path}")

        print(f"🔍 Analizando imagen: {image_path}")

        # Ejecutar detección
        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            show=show,
            device=self.device
        )

        detections = []
        for r in results:
            boxes = r.boxes
            if len(boxes) == 0:
                print("⚠️ No se detectó ningún acto (ni incendio ni robo).")
            else:
                print("🧾 Resultados detectados:")
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = self.model.names[cls_id]
                    conf = float(box.conf[0])
                    detections.append({
                        "clase": cls_name,
                        "confianza": conf
                    })
                    print(f" - {cls_name.upper()} ({conf:.2f})")

        print("✅ Detección completada.")
        return detections

    def predict_label(self, image_path):
        """
        Devuelve directamente la etiqueta más probable (incendio o robo).
        """
        results = self.detect(image_path, show=False)
        if not results:
            return "ninguno"
        # Ordenar por confianza
        best = sorted(results, key=lambda x: x["confianza"], reverse=True)[0]
        return best["clase"]


# ============================================================
# USO DIRECTO
# ============================================================
if __name__ == "__main__":
    # Ruta absoluta de la imagen a analizar
    image_path = r"C:\Users\USUARIO\Downloads\Nueva carpeta (689)\Imagen de WhatsApp 2025-10-12 a las 01.45.46_7604ffe7.jpg"

    # Cargar detector con tu modelo entrenado
    detector = CrimeDetector(model_path="runs/detect/train/weights/best.pt")

    # Detección visual y por consola
    resultados = detector.detect(image_path, conf_threshold=0.4, show=True)

    # Etiqueta más probable
    etiqueta = detector.predict_label(image_path)
    print(f"\n📌 Clasificación final: {etiqueta.upper()}")
