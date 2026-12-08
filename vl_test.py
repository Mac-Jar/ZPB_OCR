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
from plots import plot_metrics_seperate, plot_metrics, plot_example2
from eval import (
    evaluate_ocr_vs_ground_truth,
    evaluate_document
)

TESTING_DATASET_IMAGE_PATH = "./dataset/testing_data/images/"
TESTING_DATASET_ANNOTATION_PATH = "./dataset/testing_data/annotations/"
TRAINING_DATASET_IMAGE_PATH = "./dataset/training_data/images/"
TRAINING_DATASET_ANNOTATION_PATH = "./dataset/training_data/annotations/"

CHOSEN_METHODS = ["paddleocr","paddleocrVL"]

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


def pipeline_all(limit=1, plot_limit=None):

    jpg_quals = [100, 75, 50, 25]
    size_ratios = [1, 1.5, 0.75, 0.5, 0.33]
    noise_stds = [0, 50, 100]
    sr_ratios = [1, 0.75, 0.5, 0.33]

    img_filepaths = sorted(
        Path(TRAINING_DATASET_IMAGE_PATH).glob("*.png")
    )

    # Ograniczenie liczby obrazów
    if limit is not None:
        img_filepaths = img_filepaths[:limit]
    img_filepaths = [img_filepaths[1]]
    # Ograniczenie liczby wykresów
    if plot_limit is None:
        plot_limit = len(img_filepaths)
    else:
        plot_limit = max(0, min(plot_limit, len(img_filepaths)))

    if not img_filepaths:
        print("Brak obrazów do przetworzenia.")
        return []

    # =========================================================
    # WARM-UP
    # =========================================================

    print("\nWarming up PaddleOCR-VL...")

    warmup_img = load_image(str(img_filepaths[0]))

    _, warmup_time = run_ocr_timed(
        warmup_img,
        "paddleocrVL"
    )

    print(f"PaddleOCR-VL | Warm-up: {warmup_time:.3f} s")

    warmup_start = time.perf_counter()

    super_resolve(warmup_img[:64, :64])

    print(
        f"Real-ESRGAN | Warm-up: "
        f"{time.perf_counter() - warmup_start:.3f} s"
    )

    print("Warm-up finished.\n")

    # =========================================================
    # ZMIENNE DO ZAPISYWANIA WYNIKÓW
    # =========================================================

    results = []

    experiment_times = {
        "jpeg": 0.0,
        "resolution": 0.0,
        "noise": 0.0,
        "super_resolution": 0.0,
    }

    processed_images = len(img_filepaths)

    whole_experiment_start = time.perf_counter()

    # =========================================================
    # POMOCNICZA FUNKCJA EWALUACJI
    # =========================================================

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
        ocr_boxes = {}

        for method, (out, ocr_time) in ocr_results.items():

            # Zachowanie oryginalnych wyników OCR wraz z ramkami
            ocr_boxes[method] = out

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

            evaluations[method] = field_evaluation

            results.append({
                "experiment": experiment,
                "jpg_quality": jpg_quality,
                "size_ratio": size_ratio,
                "noise_std": noise_std,
                "sr_ratio": sr_ratio,

                "image": image_file.name,
                "method": method,

                "ocr_time": ocr_time,
                "sr_time": sr_time,

                "average_cer": field_evaluation["average_cer"],
                "average_wer": field_evaluation["average_wer"],

                "document_cer": document_evaluation["cer"],
                "document_wer": document_evaluation["wer"],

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
            })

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
            plot_example2(
                img_test,
                evaluations,
                plot_name,
                ocr_boxes=ocr_boxes
            )

        return evaluations

    # =========================================================
    # FUNKCJA POMOCNICZA DO URUCHAMIANIA OCR
    # =========================================================

    def run_selected_ocr(img_test):

        ocr_results = {}

        out, ocr_time = run_ocr_timed(
            img_test,
            "paddleocrVL"
        )

        ocr_results["paddleocrVL"] = (out, ocr_time)

        return ocr_results

    # =========================================================
    # GŁÓWNA PĘTLA EKSPERYMENTÓW
    # =========================================================

    try:

        for image_index, f in enumerate(img_filepaths):

            print("\n" + "=" * 100)
            print(f"PROCESSING IMAGE: {f.name}")
            print("=" * 100)

            img = load_image(str(f))

            if img is None:
                print(f"Nie udało się odczytać obrazu: {f}")
                continue

            annotation_path = (
                Path(TRAINING_DATASET_ANNOTATION_PATH)
                / f"{f.stem}.json"
            )

            with open(annotation_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            boxes_list = data.get("form", [])

            should_plot = image_index < plot_limit

            # =================================================
            # 1. JPEG
            # =================================================

            experiment_start = time.perf_counter()

            for jpg_quality in jpg_quals:

                print(
                    f"\nJPEG: {f.name}, quality: {jpg_quality}"
                )

                img_test = convert_to_jpg(img, jpg_quality)

                ocr_results = run_selected_ocr(img_test)

                evaluate_and_store(
                    img_test=img_test,
                    image_file=f,
                    experiment="jpeg",
                    ocr_results=ocr_results,
                    ground_truth=boxes_list,
                    plot_name=f"{f.stem}_jpg{jpg_quality}",
                    should_plot=should_plot,
                    jpg_quality=jpg_quality,
                )

            experiment_times["jpeg"] = (
                time.perf_counter() - experiment_start
            )

            # =================================================
            # 2. RESOLUTION
            # =================================================

            experiment_start = time.perf_counter()

            for size_ratio in size_ratios:

                print(
                    f"\nRESOLUTION: {f.name}, scale: {size_ratio}"
                )

                img_test = resize(img, size_ratio)

                scale_x = img_test.shape[1] / img.shape[1]
                scale_y = img_test.shape[0] / img.shape[0]

                scaled_boxes = scale_boxes(
                    boxes_list,
                    scale_x,
                    scale_y
                )

                ocr_results = run_selected_ocr(img_test)

                evaluate_and_store(
                    img_test=img_test,
                    image_file=f,
                    experiment="resolution",
                    ocr_results=ocr_results,
                    ground_truth=scaled_boxes,
                    plot_name=f"{f.stem}_resolution{size_ratio}",
                    should_plot=should_plot,
                    size_ratio=size_ratio,
                )

            experiment_times["resolution"] = (
                time.perf_counter() - experiment_start
            )

            # =================================================
            # 3. NOISE
            # =================================================

            experiment_start = time.perf_counter()

            for noise_std in noise_stds:

                print(
                    f"\nNOISE: {f.name}, std: {noise_std}"
                )

                img_test = add_noise_to_img(
                    img,
                    0,
                    noise_std
                )

                ocr_results = run_selected_ocr(img_test)

                evaluate_and_store(
                    img_test=img_test,
                    image_file=f,
                    experiment="noise",
                    ocr_results=ocr_results,
                    ground_truth=boxes_list,
                    plot_name=f"{f.stem}_noise{noise_std}",
                    should_plot=should_plot,
                    noise_std=noise_std,
                )

            experiment_times["noise"] = (
                time.perf_counter() - experiment_start
            )

            # =================================================
            # 4. SUPER RESOLUTION
            # =================================================

            experiment_start = time.perf_counter()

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

                scale_x = img_test.shape[1] / img.shape[1]
                scale_y = img_test.shape[0] / img.shape[0]

                scaled_boxes = scale_boxes(
                    boxes_list,
                    scale_x,
                    scale_y
                )

                ocr_results = run_selected_ocr(img_test)

                evaluate_and_store(
                    img_test=img_test,
                    image_file=f,
                    experiment="super_resolution",
                    ocr_results=ocr_results,
                    ground_truth=scaled_boxes,
                    plot_name=f"{f.stem}_sr{sr_ratio}",
                    should_plot=should_plot,
                    sr_ratio=sr_ratio,
                    sr_time=sr_time,
                )

            experiment_times["super_resolution"] = (
                time.perf_counter() - experiment_start
            )

    finally:
        close_sr_worker()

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

            matching = [
                r for r in results
                if r["experiment"] == experiment
                and r[parameter] == value
                and r["method"] == "paddleocrVL"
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
                f"paddleocrVL  | "
                f"Field CER: {avg_cer:.4f} | "
                f"Field WER: {avg_wer:.4f} | "
                f"Document CER: {avg_document_cer:.4f} | "
                f"Document WER: {avg_document_wer:.4f} | "
                f"Average OCR time: {avg_time:.3f} s | "
                f"Images: {len(matching)}"
            )

            if experiment == "super_resolution":

                sr_times = [
                    r["sr_time"] for r in matching
                    if r["sr_time"] is not None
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

    method_times = [
        r["ocr_time"] for r in results
    ]

    if method_times:
        print(
            f"{'paddleocrVL':<15} "
            f"Average: {np.mean(method_times):.3f} s | "
            f"Total: {np.sum(method_times):.2f} s | "
            f"Calls: {len(method_times)}"
        )

    # =========================================================
    # WYKRESY METRYK
    # =========================================================

    if results:
        plot_metrics(results)
        plot_metrics_seperate(results)

    return results

if __name__ == "__main__":
    try:
        pipeline_all(limit=2, plot_limit=1)
    finally:
        shutdown_ocr()