"""
Clasificación en video desde la cámara
======================================
    python src/app/live.py [--camara 0] [--cada 5] [--modelo ml|cnn]

Analiza uno de cada N cuadros y muestra el resultado sobre el video. La clase
mostrada es la más votada en los últimos análisis, para que no parpadee.
Salir con la tecla q.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2

from src.app.inference import CNN_NAME, ML_NAME, analyze, load_bundle

WINDOW = 7


def smooth(history) -> str:
    """Etiqueta más votada de la ventana."""
    return Counter(history).most_common(1)[0][0]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--cada", type=int, default=5)
    ap.add_argument("--modelo", choices=["ml", "cnn"], default="ml")
    args = ap.parse_args(argv)

    bundle = load_bundle(with_cnn=args.modelo == "cnn")
    name = CNN_NAME if args.modelo == "cnn" else ML_NAME
    if name == CNN_NAME and bundle.cnn is None:
        sys.exit("No hay CNN guardada en models/saved/.")
    temperature, threshold = bundle.calib[name]
    cap = cv2.VideoCapture(args.camara)
    if not cap.isOpened():
        sys.exit("No se pudo abrir la cámara.")
    history, last, i = deque(maxlen=WINDOW), None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % max(args.cada, 1) == 0:
            last = analyze(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), name, bundle.ml, bundle.cnn,
                           bundle.thresholds, threshold, temperature, **bundle.options())
            history.append(last.quality)
        i += 1
        x, y, w, h = last.bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
        # Las fuentes de OpenCV no tienen tildes.
        text = f"{smooth(history)} | {last.size} | {last.confidence:.0%}".replace("á", "a").replace("ñ", "n")
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("FruitVision", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
