
import os

os.environ["FLAGS_use_mkldnn"] = "0"

from dataclasses import dataclass
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pytesseract
from pytesseract import Output
import time
import threading
import cv2
from PIL import Image

@dataclass
class OcrResult:
    text: str
    confidence: float
    box: list[float]


def to_bgr_array(img):
    if isinstance(img, np.ndarray):
        return img
    arr = np.array(img.convert("RGB"))
    return arr[:, :, ::-1].copy()


@lru_cache(maxsize=None)
def get_easyocr_reader(lang: str):
    import easyocr
    return easyocr.Reader([lang], gpu=True)


@lru_cache(maxsize=None)
def get_paddleocr_reader(lang: str):
    import sys
    import types

    modelscope_stub = types.ModuleType("modelscope")
    modelscope_stub.__path__ = []

    def snapshot_download(*args, **kwargs):
        raise RuntimeError("ModelScope downloads are disabled in this process")

    modelscope_stub.snapshot_download = snapshot_download
    sys.modules["modelscope"] = modelscope_stub

    from paddleocr import PaddleOCR

    return PaddleOCR(
        lang=lang,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=True,
        enable_mkldnn=False,
    )

@lru_cache(maxsize=None)
def get_paddleocrVL_reader(lang: str):
    import sys
    import types

    modelscope_stub = types.ModuleType("modelscope")
    modelscope_stub.__path__ = []

    def snapshot_download(*args, **kwargs):
        raise RuntimeError("ModelScope downloads are disabled in this process")

    modelscope_stub.snapshot_download = snapshot_download
    sys.modules["modelscope"] = modelscope_stub

    from paddleocr import PaddleOCRVL

    return PaddleOCRVL()

def _run_ocr_local(img, method, lang='en') -> list[OcrResult]:
    results = []
    if method == 'tesseract':

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Upscaling
        gray = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        config = "--oem 3 --psm 12"

        data = pytesseract.image_to_data(
            gray,
            lang="eng",
            config=config,
            output_type=Output.DICT
        )

        scale = 2

        for i in range(len(data['text'])):

            text = data['text'][i].strip()
            conf = float(data['conf'][i])

            if not text or conf < 0:
                continue

            x = data['left'][i]
            y = data['top'][i]
            w = data['width'][i]
            h = data['height'][i]

            box = [
                x / scale,
                y / scale,
                (x + w) / scale,
                (y + h) / scale
            ]

            results.append(
                OcrResult(
                    text=text,
                    confidence=conf / 100.0,
                    box=box
                )
            )

    # if method == 'tesseract':
    #     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #     gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    #     blur = cv2.GaussianBlur(gray, (5, 5), 0)
    #     _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    #     data = pytesseract.image_to_data(Image.fromarray(binary),output_type=Output.DICT)
    #
    #     #data = pytesseract.image_to_data(img, output_type=Output.DICT)
    #
    #     for i in range(len(data['text'])):
    #         text = data['text'][i].strip()
    #         conf = float(data['conf'][i])
    #
    #         if not text or conf < 0:
    #             continue
    #
    #         x, y = data['left'][i], data['top'][i]
    #         w, h = data['width'][i], data['height'][i]
    #         box = [x, y, x + w, y + h]
    #
    #         results.append(
    #             OcrResult(text=text, confidence=conf / 100.0, box=box)
    #         )

    elif method == 'easyocr':
        reader = get_easyocr_reader(lang)

        for box, text, conf in reader.readtext(to_bgr_array(img)):
            results.append(
                OcrResult(
                    text=text,
                    confidence=float(conf),
                    box=box[0] + box[2],
                )
            )

    elif method == 'paddleocr':
        ocr = get_paddleocr_reader(lang)
        raw = ocr.predict(to_bgr_array(img))

        for page in raw:
            texts = page['rec_texts']
            scores = page['rec_scores']
            polys = page['rec_polys']

            for text, score, poly in zip(texts, scores, polys):
                results.append(
                    OcrResult(
                        text=text,
                        confidence=float(score),
                        box=list(np.hstack((poly[0], poly[2]))),
                    )
                )





    elif method == 'paddleocrvl':

        ocr = get_paddleocrVL_reader(lang)

        raw = ocr.predict(to_bgr_array(img))

        for page in raw:

            page_data = page.json

            # Wynik PaddleOCR-VL jest opakowany w klucz "res"

            page_data = page_data.get("res", page_data)

            parsing_results = page_data.get("parsing_res_list", [])

            for block in parsing_results:

                text = block.get("block_content", "")

                if not text or not text.strip():
                    continue

                bbox = block.get("block_bbox")

                if bbox is None:
                    continue

                bbox = np.asarray(bbox, dtype=float).reshape(-1)

                if len(bbox) != 4:
                    continue

                x1, y1, x2, y2 = bbox

                box = [

                    float(min(x1, x2)),

                    float(min(y1, y2)),

                    float(max(x1, x2)),

                    float(max(y1, y2))

                ]

                results.append(

                    OcrResult(

                        text=text.strip(),

                        confidence=1.0,

                        box=box

                    )

                )


    else:
        raise ValueError(f"Unsupported OCR method: {method}")

    return results


# Funkcja wykonywana w osobnym procesie
def _worker_ocr(img, method, lang):
    start = time.perf_counter()

    results = _run_ocr_local(img, method, lang)

    elapsed = time.perf_counter() - start

    return results, elapsed


# Osobny proces dla każdej metody wymagającej izolacji
_WORKERS = {
    "easyocr": ProcessPoolExecutor(max_workers=1),
    "paddleocr": ProcessPoolExecutor(max_workers=1),
}

_OCR_LOCK = threading.Lock()


def run_ocr_timed(img, method, lang='en'):
    method = method.lower()

    # Zapobiega jednoczesnemu wykonywaniu różnych metod OCR
    with _OCR_LOCK:
        if method in _WORKERS:
            future = _WORKERS[method].submit(
                _worker_ocr,
                to_bgr_array(img),
                method,
                lang,
            )

            return future.result()

        # Tesseract działa bezpośrednio w głównym procesie
        start = time.perf_counter()

        results = _run_ocr_local(img, method, lang)

        elapsed = time.perf_counter() - start

        return results, elapsed


def run_ocr(img, method, lang='en'):
    results, _ = run_ocr_timed(img, method, lang)
    return results


def shutdown_ocr():
    for worker in _WORKERS.values():
        worker.shutdown(wait=True)


def ocr_text(results: list[OcrResult]) -> str:
    return " ".join(r.text for r in results)


def ocr_mean_confidence(results: list[OcrResult]) -> float:
    if not results:
        return 0.0
    return sum(r.confidence for r in results) / len(results)
