from flask import Flask, Response, render_template, jsonify, request
import cv2
import json
from datetime import datetime
import threading
from detector_fatiga import DetectorFatigaMediaPipe

app = Flask(__name__)

# Instancias globales únicas
detector = DetectorFatigaMediaPipe()
camara = cv2.VideoCapture(0)
if not camara.isOpened():
    raise RuntimeError("No se pudo abrir la cámara 0")

eventos_json = "eventos.json"
lock = threading.Lock()

def guardar_evento(tipo, duracion=None):
    evento = {
        "tipo": tipo,
        "fecha": datetime.now().strftime("%Y-%m-%d"),
        "hora": datetime.now().strftime("%H:%M:%S")
    }
    if duracion is not None:
        evento["duracion"] = float(duracion)

    with lock:
        try:
            with open(eventos_json, "r", encoding="utf-8") as f:
                eventos = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            eventos = []
        eventos.append(evento)
        tmp = eventos_json + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(eventos, f, ensure_ascii=False, indent=4)
        import os
        os.replace(tmp, eventos_json)

def generar_frames(modo="simple"):
    while True:
        ok, frame = camara.read()
        if not ok:
            break

        # Procesar con el detector: dibuja malla/puntos y actualiza contadores
        frame, eventos_detectados, _ = detector.procesar_frame(frame, modo=modo)

        # Guardar eventos detectados
        for tipo, dur in eventos_detectados:
            guardar_evento(tipo, dur)

        # Codificar a JPEG y enviar como stream
        ret, buf = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    modo = request.args.get("modo", "simple")
    return Response(generar_frames(modo),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/resetear_contadores", methods=["POST"])
def resetear_contadores():
    detector.contadores = {'parpadeos_largos': 0, 'bostezos': 0, 'microsueños': 0, 'cabeceos': 0}
    # Opcional: limpiar archivo de eventos
    with lock:
        with open(eventos_json, "w", encoding="utf-8") as f:
            json.dump([], f)
    return jsonify({"success": True})

@app.route("/estadisticas")
def estadisticas():
    ponderacion = {
        "parpadeos_largos": 5,
        "bostezos": 10,
        "microsueños": 15,
        "cabeceos": 18
    }
    nivel_fatiga = sum(detector.contadores[e] * ponderacion[e] for e in detector.contadores)
    nivel_fatiga = min(100, max(0, nivel_fatiga))

    if nivel_fatiga >= 75:
        estado = "PELIGRO"
    elif nivel_fatiga >= 50:
        estado = "ALERTA"
    elif nivel_fatiga >= 25:
        estado = "PRECAUCIÓN"
    else:
        estado = "NORMAL"

    return jsonify({
        "contadores": detector.contadores,
        "nivel_fatiga": nivel_fatiga,
        "estado": estado
    })

@app.route("/historial")
def historial():
    try:
        with open("eventos.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            # Asegura lista
            if isinstance(data, dict):
                data = data.get("historial", [])
            return jsonify(data)
    except Exception:
        return jsonify([])

if __name__ == "__main__":
    # Inicializa contadores y arranca Flask
    detector.contadores = {'parpadeos_largos': 0, 'bostezos': 0, 'microsueños': 0, 'cabeceos': 0}
    app.run(debug=True)
