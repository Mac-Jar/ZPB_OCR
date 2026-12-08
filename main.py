import numpy as np
from PIL import Image
import cv2
import json
import time
import subprocess
import tempfile
import json
import atexit
import sys
from pathlib import Path
from ocr import run_ocr, run_ocr_timed, shutdown_ocr
from plots import plot_metrics_seperate, plot_metrics, plot_example
from eval import (
    evaluate_ocr_vs_ground_truth,
    evaluate_document
)

TESTING_DATASET_IMAGE_PATH = "./dataset/testing_data/images/"
TESTING_DATASET_ANNOTATION_PATH = "./dataset/testing_data/annotations/"
TRAINING_DATASET_IMAGE_PATH = "./dataset/training_data/images/"
TRAINING_DATASET_ANNOTATION_PATH = "./dataset/training_data/annotations/"

CHOSEN_METHODS = ["easyocr", "tesseract", "paddleocr","paddleocrVL"]

def load_image(image_path):
    return cv2.imread(image_path)


def resize(img, size_ratio: float):
    return cv2.resize(
        img,
        (
            max(1, int(img.shape[1] * size_ratio)),
            max(1, int(img.shape[0] * size_ratio)),
        ),
    )


class SuperResolutionWorker:

    def __init__(self):
        worker_path = Path(__file__).resolve().parent / "super_resolution_worker.py"

        self.process = subprocess.Popen(
            [sys.executable, str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            cwd=str(worker_path.parent)
        )

        # Czekamy na załadowanie modelu.
        response = json.loads(self.process.stdout.readline())

        if response.get("status") != "ready":
            raise RuntimeError("Nie udało się uruchomić Real-ESRGAN.")

        print("Real-ESRGAN initialized in separate process.")

    def upscale(self, input_path, output_path):

        request = {
            "input": str(input_path),
            "output": str(output_path)
        }

        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()

        response_line = self.process.stdout.readline()

        if not response_line:
            raise RuntimeError("Proces Real-ESRGAN został nieoczekiwanie zakończony.")

        response = json.loads(response_line)

        if response.get("status") != "ok":
            raise RuntimeError(
                f"Real-ESRGAN error: {response.get('message')}"
            )

    def close(self):

        if self.process.poll() is None:
            self.process.stdin.write(
                json.dumps({"command": "stop"}) + "\n"
            )
            self.process.stdin.flush()

            self.process.stdout.readline()
            self.process.wait()
sr_worker = None


def get_sr_worker():
    global sr_worker

    if sr_worker is None:
        sr_worker = SuperResolutionWorker()

    return sr_worker


def close_sr_worker():
    global sr_worker

    if sr_worker is not None:
        sr_worker.close()
        sr_worker = None


atexit.register(close_sr_worker)

def super_resolve(img):
    worker = get_sr_worker()

    with tempfile.TemporaryDirectory() as temp_dir:

        input_path = Path(temp_dir) / "input.png"
        output_path = Path(temp_dir) / "output.png"

        cv2.imwrite(str(input_path), img)

        worker.upscale(input_path, output_path)

        result = cv2.imread(str(output_path))

        if result is None:
            raise RuntimeError("Nie udało się odczytać obrazu po Super-Resolution.")

        return result

def scale_boxes(boxes_list, scale_x, scale_y):
    scaled_boxes = []

    for box in boxes_list:
        scaled_box = box.copy()

        if isinstance(box["box"][0], (int, float)):
            scaled_box["box"] = [
                int(coord * (scale_x if i % 2 == 0 else scale_y))
                for i, coord in enumerate(box["box"])
            ]
        else:
            scaled_box["box"] = [
                [int(point[0] * scale_x), int(point[1] * scale_y)]
                for point in box["box"]
            ]

        scaled_boxes.append(scaled_box)

    return scaled_boxes


def convert_to_jpg(img, quality: int):
    success, img = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        raise Exception("Failed to convert image to JPEG")
    return cv2.imdecode(img, cv2.IMREAD_COLOR)


def add_noise_to_img(img, mean=0, std=100):
    gaussian_noise = np.random.normal(mean, std, img.shape)
    noisy_img = img.astype(np.float32) + gaussian_noise
    return np.clip(noisy_img, 0, 255).astype(np.uint8)


def pipeline_jpg(img, jpg_quality: int, verbose: bool = False):
    img_jpg = convert_to_jpg(img, jpg_quality)
    if verbose:
        cv2.imshow(f"Compressed, quality={jpg_quality}", img_jpg)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return [(method, run_ocr(img_jpg, method=method)) for method in CHOSEN_METHODS]


def pipeline_resolution(img, size_ratio: float, verbose: bool = False):
    img_res = resize(img, size_ratio)
    if verbose:
        cv2.imshow(f"Resized, ratio={size_ratio}", img_res)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return [(method, run_ocr(img_res, method=method)) for method in CHOSEN_METHODS]


def pipeline_noise(img, noise_mean: float, noise_std: float, verbose: bool = False):
    img_noise = add_noise_to_img(img, noise_mean, noise_std)
    if verbose:
        cv2.imshow(f"Noise, std={noise_std}", img_noise)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return [(method, run_ocr(img_noise, method=method)) for method in CHOSEN_METHODS]


def pipeline_super_resolution(img, sr_ratio: float, verbose: bool = False):
    img_sr = super_resolve(resize(img, sr_ratio))
    if verbose:
        cv2.imshow(f"Super resolution, input ratio={sr_ratio}", img_sr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return [(method, run_ocr(img_sr, method=method)) for method in CHOSEN_METHODS]


def pipeline_all(limit=10, plot_limit=None):

    jpg_quals = [100, 75, 50, 25]
    size_ratios = [1, 1.5, 0.75, 0.5,0.33]
    noise_stds = [0, 50, 100]
    sr_ratios = [1, 0.75, 0.5, 0.33]

    img_filepaths = sorted(
        Path(TRAINING_DATASET_IMAGE_PATH).glob("*.png")
    )

    # Ograniczenie liczby przetwarzanych obrazów
    if limit is not None:
        img_filepaths = img_filepaths[:limit]

    # Ograniczenie liczby generowanych wykresów
    if plot_limit is None:
        plot_limit = len(img_filepaths)
    else:
        plot_limit = max(0, min(plot_limit, len(img_filepaths)))

    if not img_filepaths:
        print("Brak obrazów do przetworzenia.")
        return []

    # ---------------------------------------------------------
    # WARM-UP
    # ---------------------------------------------------------

    print("\nWarming up OCR engines...")

    warmup_img = load_image(str(img_filepaths[0]))

    for method in CHOSEN_METHODS:
        _, warmup_time = run_ocr_timed(warmup_img, method)
        print(f"{method:12} | Warm-up: {warmup_time:.3f} s")

    warmup_start = time.perf_counter()
    super_resolve(warmup_img[:64, :64])

    print(
        f"Real-ESRGAN | Warm-up: "
        f"{time.perf_counter() - warmup_start:.3f} s"
    )

    print("Warm-up finished.\n")

    # ---------------------------------------------------------
    # ZMIENNE DO ZAPISYWANIA WYNIKÓW
    # ---------------------------------------------------------

    results = []

    experiment_times = {
        "jpeg": 0.0,
        "resolution": 0.0,
        "noise": 0.0,
        "super_resolution": 0.0,
    }

    processed_images = len(img_filepaths)

    whole_experiment_start = time.perf_counter()

    # ---------------------------------------------------------
    # POMOCNICZA FUNKCJA EWALUACJI I ZAPISU WYNIKÓW
    # ---------------------------------------------------------

    def evaluate_and_store(
        img_test,
        image_file,
        experiment,
        ocr_results,
        ground_truth,
        plot_name,
        should_plot,
        jpg_quality=None,
        size_ratio=None,
        noise_std=None,
        sr_ratio=None,
        sr_time=None,
    ):

        evaluations = {}

        for method, (out, ocr_time) in ocr_results.items():

            # Ewaluacja poszczególnych pól
            field_evaluation = evaluate_ocr_vs_ground_truth(
                out,
                ground_truth
            )

            # Ewaluacja całego dokumentu
            document_evaluation = evaluate_document(
                out,
                ground_truth
            )

            # Wyniki per-field są wykorzystywane przez plot_example()
            evaluations[method] = field_evaluation

            # Zapis wszystkich wyników
            results.append(
                {
                    "experiment": experiment,
                    "jpg_quality": jpg_quality,
                    "size_ratio": size_ratio,
                    "noise_std": noise_std,
                    "sr_ratio": sr_ratio,

                    "image": image_file.name,
                    "method": method,

                    "ocr_time": ocr_time,
                    "sr_time": sr_time,

                    # Metryki per-field
                    "average_cer": field_evaluation["average_cer"],
                    "average_wer": field_evaluation["average_wer"],

                    # Metryki całego dokumentu
                    "document_cer": document_evaluation["cer"],
                    "document_wer": document_evaluation["wer"],

                    # Dodatkowe informacje
                    "matched_records_count": field_evaluation[
                        "matched_records_count"
                    ],
                    "document_gt_records": document_evaluation[
                        "gt_records"
                    ],
                    "document_ocr_blocks": document_evaluation[
                        "ocr_blocks"
                    ],

                    "details": field_evaluation["details"],
                }
            )

            print(
                f"{method:12} | "
                f"Field CER: {field_evaluation['average_cer']:.4f} | "
                f"Field WER: {field_evaluation['average_wer']:.4f} | "
                f"Document CER: {document_evaluation['cer']:.4f} | "
                f"Document WER: {document_evaluation['wer']:.4f} | "
                f"Time: {ocr_time:.3f} s"
            )

        # Wykres przykładowego obrazu
        if should_plot:
            plot_example(
                img_test,
                evaluations,
                plot_name
            )

        return evaluations

    # =========================================================
    # 1. JPEG
    # =========================================================

    experiment_start = time.perf_counter()

    for image_index, f in enumerate(img_filepaths):

        img = load_image(str(f))

        annotation_path = (
            Path(TRAINING_DATASET_ANNOTATION_PATH)
            / f"{f.stem}.json"
        )

        with open(annotation_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        boxes_list = data.get("form", [])

        for jpg_quality in jpg_quals:

            print(
                f"\nJPEG: {f.name}, quality: {jpg_quality}"
            )

            img_test = convert_to_jpg(img, jpg_quality)

            ocr_results = {}

            for method in CHOSEN_METHODS:

                out, ocr_time = run_ocr_timed(
                    img_test,
                    method
                )

                ocr_results[method] = (out, ocr_time)

            evaluate_and_store(
                img_test=img_test,
                image_file=f,
                experiment="jpeg",
                ocr_results=ocr_results,
                ground_truth=boxes_list,
                plot_name=f"{f.stem}_jpg{jpg_quality}",
                should_plot=image_index < plot_limit,
                jpg_quality=jpg_quality,
            )

    experiment_times["jpeg"] = (
        time.perf_counter() - experiment_start
    )

    # =========================================================
    # 2. RESOLUTION
    # =========================================================

    experiment_start = time.perf_counter()

    for image_index, f in enumerate(img_filepaths):

        img = load_image(str(f))

        annotation_path = (
            Path(TRAINING_DATASET_ANNOTATION_PATH)
            / f"{f.stem}.json"
        )

        with open(annotation_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        boxes_list = data.get("form", [])

        for size_ratio in size_ratios:

            print(
                f"\nRESOLUTION: {f.name}, scale: {size_ratio}"
            )

            img_test = resize(img, size_ratio)

            # Rzeczywista skala obrazu po zmianie rozdzielczości
            scale_x = img_test.shape[1] / img.shape[1]
            scale_y = img_test.shape[0] / img.shape[0]

            # Przeskalowanie ramek GT do rozmiaru obrazu OCR
            scaled_boxes = scale_boxes(
                boxes_list,
                scale_x,
                scale_y
            )

            ocr_results = {}

            for method in CHOSEN_METHODS:

                out, ocr_time = run_ocr_timed(
                    img_test,
                    method
                )

                ocr_results[method] = (out, ocr_time)

            evaluate_and_store(
                img_test=img_test,
                image_file=f,
                experiment="resolution",
                ocr_results=ocr_results,
                ground_truth=scaled_boxes,
                plot_name=f"{f.stem}_resolution{size_ratio}",
                should_plot=image_index < plot_limit,
                size_ratio=size_ratio,
            )

    experiment_times["resolution"] = (
        time.perf_counter() - experiment_start
    )

    # =========================================================
    # 3. NOISE
    # =========================================================

    experiment_start = time.perf_counter()

    for image_index, f in enumerate(img_filepaths):

        img = load_image(str(f))

        annotation_path = (
            Path(TRAINING_DATASET_ANNOTATION_PATH)
            / f"{f.stem}.json"
        )

        with open(annotation_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        boxes_list = data.get("form", [])

        for noise_std in noise_stds:

            print(
                f"\nNOISE: {f.name}, std: {noise_std}"
            )

            img_test = add_noise_to_img(
                img,
                0,
                noise_std
            )

            ocr_results = {}

            for method in CHOSEN_METHODS:

                out, ocr_time = run_ocr_timed(
                    img_test,
                    method
                )

                ocr_results[method] = (out, ocr_time)

            evaluate_and_store(
                img_test=img_test,
                image_file=f,
                experiment="noise",
                ocr_results=ocr_results,
                ground_truth=boxes_list,
                plot_name=f"{f.stem}_noise{noise_std}",
                should_plot=image_index < plot_limit,
                noise_std=noise_std,
            )

    experiment_times["noise"] = (
        time.perf_counter() - experiment_start
    )

    # =========================================================
    # 4. SUPER RESOLUTION
    # =========================================================

    experiment_start = time.perf_counter()

    for image_index, f in enumerate(img_filepaths):

        img = load_image(str(f))

        annotation_path = (
            Path(TRAINING_DATASET_ANNOTATION_PATH)
            / f"{f.stem}.json"
        )

        with open(annotation_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        boxes_list = data.get("form", [])

        for sr_ratio in sr_ratios:

            print(
                f"\nSUPER RESOLUTION: {f.name}, "
                f"input scale: {sr_ratio}"
            )

            img_low = resize(img, sr_ratio)

            sr_start = time.perf_counter()

            img_test = super_resolve(img_low)

            sr_time = time.perf_counter() - sr_start

            print(
                f"Output size: "
                f"{img_test.shape[1]}x{img_test.shape[0]} | "
                f"Upscale time: {sr_time:.3f} s"
            )

            # Rzeczywista skala wyjściowego obrazu SR
            scale_x = img_test.shape[1] / img.shape[1]
            scale_y = img_test.shape[0] / img.shape[0]

            scaled_boxes = scale_boxes(
                boxes_list,
                scale_x,
                scale_y
            )

            ocr_results = {}

            for method in CHOSEN_METHODS:

                out, ocr_time = run_ocr_timed(
                    img_test,
                    method
                )

                ocr_results[method] = (out, ocr_time)

            evaluate_and_store(
                img_test=img_test,
                image_file=f,
                experiment="super_resolution",
                ocr_results=ocr_results,
                ground_truth=scaled_boxes,
                plot_name=f"{f.stem}_sr{sr_ratio}",
                should_plot=image_index < plot_limit,
                sr_ratio=sr_ratio,
                sr_time=sr_time,
            )

    experiment_times["super_resolution"] = (
        time.perf_counter() - experiment_start
    )

    # =========================================================
    # PODSUMOWANIE WYNIKÓW EKSPERYMENTÓW
    # =========================================================

    print("\n" + "=" * 110)
    print("AVERAGE EXPERIMENT RESULTS")
    print("=" * 110)

    experiments = [
        ("jpeg", "JPEG QUALITY", "jpg_quality", jpg_quals),
        ("resolution", "RESOLUTION", "size_ratio", size_ratios),
        ("noise", "NOISE", "noise_std", noise_stds),
        (
            "super_resolution",
            "SUPER RESOLUTION",
            "sr_ratio",
            sr_ratios
        ),
    ]

    for experiment, experiment_name, parameter, values in experiments:

        print(f"\n{'=' * 35}")
        print(f"EXPERIMENT: {experiment_name}")
        print(f"{'=' * 35}")

        for value in values:

            print(f"\n{parameter}: {value}")

            for method in CHOSEN_METHODS:

                matching = [
                    r for r in results
                    if r["experiment"] == experiment
                    and r[parameter] == value
                    and r["method"] == method
                ]

                if not matching:
                    continue

                avg_cer = np.mean([
                    r["average_cer"] for r in matching
                ])

                avg_wer = np.mean([
                    r["average_wer"] for r in matching
                ])

                avg_document_cer = np.mean([
                    r["document_cer"] for r in matching
                ])

                avg_document_wer = np.mean([
                    r["document_wer"] for r in matching
                ])

                avg_time = np.mean([
                    r["ocr_time"] for r in matching
                ])

                print(
                    f"{method:12} | "
                    f"Field CER: {avg_cer:.4f} | "
                    f"Field WER: {avg_wer:.4f} | "
                    f"Document CER: {avg_document_cer:.4f} | "
                    f"Document WER: {avg_document_wer:.4f} | "
                    f"Average OCR time: {avg_time:.3f} s | "
                    f"Images: {len(matching)}"
                )

            # Czas działania Real-ESRGAN
            if experiment == "super_resolution":

                sr_times = [
                    r["sr_time"]
                    for r in results
                    if r["experiment"] == experiment
                    and r[parameter] == value
                    and r["method"] == CHOSEN_METHODS[0]
                ]

                if sr_times:
                    print(
                        f"Average upscale time: "
                        f"{np.mean(sr_times):.3f} s"
                    )

        print(
            f"\nTotal experiment time: "
            f"{experiment_times[experiment]:.2f} s"
        )

        if processed_images:
            print(
                f"Average experiment time per image: "
                f"{experiment_times[experiment] / processed_images:.2f} s"
            )

    # =========================================================
    # PODSUMOWANIE CZASU OCR
    # =========================================================

    whole_experiment_end = time.perf_counter()

    print("\n" + "=" * 90)
    print("OCR TIME SUMMARY")
    print("=" * 90)

    total_ocr_time = sum(
        r["ocr_time"] for r in results
    )

    total_ocr_calls = len(results)

    total_experiment_time = sum(
        experiment_times.values()
    )

    print(f"Total OCR time: {total_ocr_time:.2f} s")

    if total_ocr_calls:
        print(
            f"Average single OCR time: "
            f"{total_ocr_time / total_ocr_calls:.3f} s"
        )

    print(
        f"Total wall-clock time: "
        f"{whole_experiment_end - whole_experiment_start:.2f} s"
    )

    print(
        f"Sum of experiment times: "
        f"{total_experiment_time:.2f} s"
    )

    print("\nAVERAGE OCR TIME BY METHOD:")

    for method in CHOSEN_METHODS:

        method_times = [
            r["ocr_time"]
            for r in results
            if r["method"] == method
        ]

        if method_times:
            print(
                f"{method:<15} "
                f"Average: {np.mean(method_times):.3f} s | "
                f"Total: {np.sum(method_times):.2f} s | "
                f"Calls: {len(method_times)}"
            )

    # =========================================================
    # WYKRESY
    # =========================================================

    if results:
        plot_metrics(results)
        plot_metrics_seperate(results)

    close_sr_worker()

    return results

# def pipeline_all(limit: int = 10):
#     tot_img_filepaths = [f for f in Path(TRAINING_DATASET_IMAGE_PATH).glob("*.png")]
#     # print(f"Łączna liczba obrazów w zbiorze: {len(tot_img_filepaths)}")
#     tot_label_filepaths = [f for f in Path(TRAINING_DATASET_ANNOTATION_PATH).glob("*.json")]
#
#
#     img_filepaths = tot_img_filepaths[:limit]
#     label_filepaths = tot_label_filepaths[:limit]
#     # print(img_filepaths)
#     # print(label_filepaths)
#     # exit()
#     # print(f"Przetwarzanie {len(img_filepaths)} obrazów")
#
#     jpg_quals = [100,90, 10, 20]
#     size_ratios = [1,0.1, 0.3, 0.5, 1.5]
#     noise_stds = [0, 50, 100, 200]
#     # print(f"Całkowita liczba zaszumionych obrazów : {len(tot_img_filepaths)  * len(noise_stds)}")
#     # print(f"Parametry szumu  std {noise_stds}, srednia 0")
#     # print(f"Całkowita liczba przeskalowanych obrazów : {len(tot_img_filepaths) * len(size_ratios)}")
#     # print(f"Parametry skalowania {size_ratios}")
#     # print(f"Całkowita liczba skompresowanych obrazów : {len(tot_img_filepaths) * len(jpg_quals)}")
#     # print(f"Parametry jakosci jpg {jpg_quals}")
#
#     import json
#
#     # suma = 0
#     # for f in tot_label_filepaths:
#     # # Wczytanie pliku JSON z dysku (podaj swoją nazwę pliku, np. "dane.json")
#     #     with open(f, "r", encoding="utf-8") as file:
#     #         data = json.load(file)
#
#     #     # Pobranie listy obiektów z klucza "form"
#     #     boxes_list = data.get("form", [])
#
#     #     # Obliczenie liczby boxów
#     #     number_of_boxes = len(boxes_list)
#     #     suma += number_of_boxes
#     #     # print(f"Liczba boxów w pliku {f}: {number_of_boxes}")
#
#     # print(f"całkowita liczba boxów : {suma}")
#     # exit()
#     # tot_label_filepaths.sort(key=lambda x: x.name)
#     # img_filepaths.sort(key=lambda x: x.name)
#     # print(img_filepaths[:5])
#     # print(tot_label_filepaths[:5])
#     # exit()
#     for f in img_filepaths[:1]:
#         img = load_image(f)
#         # out = []
#         for jpg_qual in jpg_quals:
#             out = pipeline_jpg(img, jpg_qual)
#             # print(type(out))
#             # print(out)
#             # print(out[0])
#             # print(f.name)
#             annotation_path = (Path(TRAINING_DATASET_ANNOTATION_PATH+f.name[:-3]+"json"))
#             with open(annotation_path, "r", encoding="utf-8") as file:
#                 data = json.load(file)
#                 boxes_list = data.get("form", [])
#                 # print(boxes_list)
#                 # print(boxes_list[0])
#                 print("easyOCR:","JPG Quality:",jpg_qual,evaluate_ocr_vs_ground_truth(out[0][1], boxes_list))
#                 print("Tesseract:","JPG Quality:",jpg_qual,evaluate_ocr_vs_ground_truth(out[1][1], boxes_list))
#                 print("Paddle:","JPG Quality:",jpg_qual,evaluate_ocr_vs_ground_truth(out[2][1], boxes_list))
#
#             # exit()
#         # for size_ratio in size_ratios:
#         #     pipeline_resolution(img, size_ratio)
#
#         # for noise_std in noise_stds:
#         #     pipeline_noise(img, 0, noise_std)
#
if __name__ == "__main__":
    try:
        pipeline_all(limit=2)
    finally:
        shutdown_ocr()
