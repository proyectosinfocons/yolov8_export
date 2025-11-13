from ultralytics import YOLO
import os

# =====================================
# CONFIGURACIÓN GENERAL
# =====================================
USE_PRETRAINED = False
DATASET_PATH = "dataset.yaml"
EXPORT_PATH = "exported_models"
MODEL_NAME = "yolov8n.torchscript.pt"

os.makedirs(EXPORT_PATH, exist_ok=True)

# =====================================
# CORRECCIÓN AUTOMÁTICA DE ETIQUETAS
# =====================================
def corregir_labels():
    print("\n🔍 Corrigiendo etiquetas (labels)...")
    label_dirs = [
        r"dataset/labels/train",
        r"dataset/labels/val"
    ]

    class_map = {
        "incendio": 0,
        "robo": 1
    }

    corregidos = 0
    for label_dir in label_dirs:
        if not os.path.exists(label_dir):
            continue

        for label_file in os.listdir(label_dir):
            if not label_file.endswith(".txt"):
                continue

            file_path = os.path.join(label_dir, label_file)
            with open(file_path, "r") as f:
                lines = f.readlines()

            # Detectar clase por nombre del archivo
            name_lower = label_file.lower()
            if "robo" in name_lower:
                correct_id = class_map["robo"]
            elif "incendio" in name_lower:
                correct_id = class_map["incendio"]
            else:
                print(f"⚠️ No se pudo determinar clase para: {label_file}")
                continue

            # Reescribir con el ID correcto
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    parts[0] = str(correct_id)
                    new_lines.append(" ".join(parts) + "\n")

            with open(file_path, "w") as f:
                f.writelines(new_lines)

            corregidos += 1
            print(f"✅ Corregido: {label_file} → clase {correct_id}")

    print(f"\n✅ Corrección completa. {corregidos} archivos actualizados.\n")

# Ejecutar corrección antes del entrenamiento
corregir_labels()

# =====================================
# ENTRENAMIENTO O CARGA DEL MODELO
# =====================================
if USE_PRETRAINED:
    print("Cargando YOLOv8n preentrenado...")
    model = YOLO("yolov8n.pt")
else:
    print("Entrenando modelo YOLOv8n con dataset personalizado...")
    model = YOLO("yolov8n.pt")
    results = model.train(data=DATASET_PATH, epochs=100, imgsz=640)
    print("✅ Entrenamiento completado.")

# =====================================
# EXPORTACIÓN A TORCHSCRIPT
# =====================================
trained_model_path = "runs/detect/train/weights/best.pt"

if os.path.exists(trained_model_path):
    print(f"Exportando modelo entrenado desde: {trained_model_path}")
    trained_model = YOLO(trained_model_path)
    trained_model.export(format="torchscript")

    # Buscar el archivo exportado real
    generated_model_path = os.path.join("runs/detect/train/weights", "best.torchscript")
    exported_model_path = os.path.join(EXPORT_PATH, MODEL_NAME)

    if os.path.exists(generated_model_path):
        os.rename(generated_model_path, exported_model_path)
        print(f"✅ Modelo TorchScript guardado en: {exported_model_path}")
    else:
        print("⚠️ No se encontró el archivo 'best.torchscript'. Revisa permisos o rutas.")
else:
    print("❌ No se encontró el modelo entrenado (best.pt). Verifica el entrenamiento.")
