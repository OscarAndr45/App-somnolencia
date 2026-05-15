import mediapipe as mp
import cv2
import numpy as np
import time

class DetectorFatigaMediaPipe:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils

        # Landmarks de interés (MediaPipe indices)
        self.LEFT_EYE  = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        self.MOUTH     = [78, 81, 13, 311, 308, 178]
        self.HEAD_POSE = [1, 33, 263]  # nariz, oreja izq, oreja der

        # Umbrales y tiempos (~24 FPS)
        self.EAR_THRESH = 0.26
        self.MAR_THRESH = 0.58
        self.FPS = 24
        self.MIN_FRAMES_CERRADOS = 3   # ~125 ms
        self.MIN_FRAMES_EVENTO   = 5   # ~210 ms
        self.HEAD_TILT_THRESH    = 20  # grados

        # Contadores de frames
        self.frames_cerrados = 0
        self.frames_bostezo  = 0
        self.frames_cabeceo  = 0

        # Contadores y flags
        self.contadores = {'parpadeos_largos': 0, 'bostezos': 0, 'microsueños': 0, 'cabeceos': 0}
        self.bostezo_activo = False
        self.cabeceo_activo = False

        # Debug
        self._tick = 0

    # ---------- Helpers ----------
    def _dot(self, frame, puntos, color=(0,255,0), r=2):
        if puntos is None: return
        for (x, y) in puntos.astype(int):
            cv2.circle(frame, (int(x), int(y)), r, color, -1)

    def _ok(self, arr, n):
        return isinstance(arr, np.ndarray) and arr.shape == (n, 2) and np.isfinite(arr).all()

    def calcular_ear(self, ojo_puntos):
        h1 = np.linalg.norm(ojo_puntos[1] - ojo_puntos[5])
        h2 = np.linalg.norm(ojo_puntos[2] - ojo_puntos[4])
        w  = np.linalg.norm(ojo_puntos[0] - ojo_puntos[3])
        return (h1 + h2) / (2.0 * w + 1e-6)

    def calcular_mar(self, boca_puntos):
        vertical   = np.linalg.norm(boca_puntos[1] - boca_puntos[5])
        horizontal = np.linalg.norm(boca_puntos[0] - boca_puntos[4])
        return vertical / (horizontal + 1e-6)

    def calcular_inclinacion(self, head_puntos):
        nariz     = head_puntos[0]
        oreja_izq = head_puntos[1]
        oreja_der = head_puntos[2]
        vector_horizontal = oreja_der - oreja_izq
        midpoint_orejas = (oreja_izq + oreja_der) / 2
        vector_vertical = nariz - midpoint_orejas
        angulo = np.degrees(np.arctan2(vector_vertical[1], vector_horizontal[0] + 1e-6))
        return abs(angulo)

    # ---------- Core ----------
    def procesar_frame(self, frame, modo='simple'):
        eventos_detectados = []

        # Preprocesado suave para baja luz
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_eq = cv2.equalizeHist(frame_gray)
        frame_rgb = cv2.cvtColor(frame_eq, cv2.COLOR_GRAY2RGB)

        results = self.face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w = frame.shape[0], frame.shape[1]

                left_eye = np.array([[face_landmarks.landmark[i].x * w,
                                      face_landmarks.landmark[i].y * h] for i in self.LEFT_EYE])
                right_eye = np.array([[face_landmarks.landmark[i].x * w,
                                       face_landmarks.landmark[i].y * h] for i in self.RIGHT_EYE])
                mouth = np.array([[face_landmarks.landmark[i].x * w,
                                   face_landmarks.landmark[i].y * h] for i in self.MOUTH])
                head = np.array([[face_landmarks.landmark[i].x * w,
                                  face_landmarks.landmark[i].y * h] for i in self.HEAD_POSE])

                # Validación de arrays
                if not (self._ok(left_eye,6) and self._ok(right_eye,6) and self._ok(mouth,6) and self._ok(head,3)):
                    return frame, eventos_detectados, self.contadores

                # Punticos SIEMPRE visibles
                self._dot(frame, left_eye,  (0,255,0),   2)
                self._dot(frame, right_eye, (0,255,0),   2)
                self._dot(frame, mouth,     (255,0,0),   2)
                self._dot(frame, head,      (0,255,255), 3)

                # Métricas
                left_ear  = self.calcular_ear(left_eye)
                right_ear = self.calcular_ear(right_eye)
                ear = (left_ear + right_ear) / 2.0
                mar = self.calcular_mar(mouth)
                inclinacion = self.calcular_inclinacion(head)

                # ---------- Parpadeo / Microsueño ----------
                if ear < self.EAR_THRESH:
                    self.frames_cerrados += 1
                else:
                    if self.frames_cerrados >= self.MIN_FRAMES_CERRADOS:
                        dur = self.frames_cerrados / max(self.FPS, 1)
                        if dur >= 2.0:
                            self.contadores['microsueños'] += 1
                            eventos_detectados.append(("microsueño", dur))
                        elif dur >= 0.25:
                            self.contadores['parpadeos_largos'] += 1
                            eventos_detectados.append(("parpadeo_largo", dur))
                    self.frames_cerrados = 0

                # ---------- Bostezo (con histéresis) ----------
                if mar > self.MAR_THRESH:
                    self.frames_bostezo += 1
                    if self.frames_bostezo >= self.MIN_FRAMES_EVENTO and not self.bostezo_activo:
                        self.contadores['bostezos'] += 1
                        eventos_detectados.append(("bostezo", None))
                        self.bostezo_activo = True
                else:
                    if mar < (self.MAR_THRESH - 0.04):  # histéresis para liberar
                        self.frames_bostezo = 0
                        self.bostezo_activo = False

                # ---------- Cabeceo ----------
                if inclinacion > self.HEAD_TILT_THRESH:
                    self.frames_cabeceo += 1
                    if self.frames_cabeceo >= self.MIN_FRAMES_EVENTO and not self.cabeceo_activo:
                        self.contadores['cabeceos'] += 1
                        eventos_detectados.append(("cabeceo", None))
                        self.cabeceo_activo = True
                else:
                    self.frames_cabeceo = 0
                    self.cabeceo_activo = False

                # ---------- Dibujo de malla según modo ----------
                if modo == 'detallada':
                    self.mp_drawing.draw_landmarks(
                        frame, face_landmarks, self.mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(80,110,10), thickness=1, circle_radius=1),
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(80,256,121), thickness=1, circle_radius=1)
                    )
                elif modo == 'simple':
                    self.mp_drawing.draw_landmarks(
                        frame, face_landmarks, self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(0,255,0), thickness=1, circle_radius=1)
                    )
                elif modo == 'oscuro':
                    # Fondo negro y malla encima (re-dibujar punticos después)
                    frame[:,:] = (0,0,0)
                    self.mp_drawing.draw_landmarks(
                        frame, face_landmarks, self.mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(255,255,255), thickness=1, circle_radius=1),
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(255,0,0), thickness=1, circle_radius=1)
                    )
                    # Reforzar punticos sobre el fondo
                    self._dot(frame, left_eye,  (0,255,0), 2)
                    self._dot(frame, right_eye, (0,255,0), 2)
                    self._dot(frame, mouth,     (255,0,0), 2)
                    self._dot(frame, head,      (0,255,255), 3)

                # ---------- Overlay ----------
                cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.putText(frame, f"MAR: {mar:.2f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.putText(frame, f"Inclinacion: {inclinacion:.2f}", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

                # Debug ocasional
                self._tick += 1
                if self._tick % 10 == 0:
                    print(f"EAR={ear:.2f} MAR={mar:.2f} INC={inclinacion:.1f} "
                          f"fc={self.frames_cerrados} fb={self.frames_bostezo} "
                          f"pc={self.contadores['parpadeos_largos']} "
                          f"bz={self.contadores['bostezos']} cb={self.contadores['cabeceos']}")

        return frame, eventos_detectados, self.contadores
