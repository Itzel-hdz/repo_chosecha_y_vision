import argparse
import time
import cv2
from ultralytics import YOLO

MODELO = "runs/detect/fresas_3clases/weights/best.pt"
RECOGER = {"grande_roja", "chica_roja"}
VERDE = (0, 200, 0)    # BGR: se recoge
ROJO = (0, 0, 255)     # BGR: no se recoge


def dibujar(frame, resultado):
    """Dibuja caja + etiqueta de cada fresa y regresa (n_recoger, n_no)."""
    nombres = resultado.names
    n_si = n_no = 0
    for caja in resultado.boxes:
        x1, y1, x2, y2 = map(int, caja.xyxy[0])
        nombre = nombres[int(caja.cls[0])]
        conf = float(caja.conf[0])
        recoger = nombre in RECOGER
        color = VERDE if recoger else ROJO
        n_si += recoger
        n_no += not recoger

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(frame, (cx, cy), 4, color, -1)

        texto = f"{nombre} {conf:.2f} {'RECOGER' if recoger else 'NO'}"
        (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - h - 8), (x1 + w + 4, y1), color, -1)
        cv2.putText(frame, texto, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, f"Recoger: {n_si}  No: {n_no}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return n_si, n_no


def abrir_camara(args):
    """Regresa una función leer() -> frame BGR, y una función cerrar()."""
    if not args.webcam:
        try:
            import numpy as np
            import pyrealsense2 as rs
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            pipe.start(cfg)

            def leer():
                f = pipe.wait_for_frames().get_color_frame()
                return np.asanyarray(f.get_data()) if f else None

            print("Cámara: RealSense D435")
            return leer, pipe.stop
        except Exception as e:
            print(f"No se pudo usar RealSense ({e}). Usando webcam...")

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir ninguna cámara.")
    print(f"Cámara: webcam {args.cam}")
    return (lambda: cap.read()[1]), cap.release


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=MODELO)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--img", help="probar con una foto en vez de cámara")
    args = ap.parse_args()

    modelo = YOLO(args.modelo)

    if args.img:
        frame = cv2.imread(args.img)
        if frame is None:
            raise SystemExit(f"No pude leer {args.img}")
        dibujar(frame, modelo(frame, conf=args.conf, verbose=False)[0])
        cv2.imshow("Fresas", frame)
        cv2.waitKey(0)
        return

    leer, cerrar = abrir_camara(args)
    t0, fps = time.time(), 0.0
    try:
        while True:
            frame = leer()
            if frame is None:
                continue
            dibujar(frame, modelo(frame, conf=args.conf, verbose=False)[0])

            ahora = time.time()
            fps = 0.9 * fps + 0.1 * (1 / max(ahora - t0, 1e-6))
            t0 = ahora
            cv2.putText(frame, f"{fps:.0f} FPS", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Fresas", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                nombre = f"captura_{int(time.time())}.jpg"
                cv2.imwrite(nombre, frame)
                print("Guardada", nombre)
    finally:
        cerrar()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()