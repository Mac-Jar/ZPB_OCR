import numpy as np
import sys
import json
from contextlib import redirect_stdout
from PIL import Image


# Importujemy Real-ESRGAN w osobnym procesie.
# Ewentualne komunikaty biblioteki przekierowujemy na stderr,
# żeby stdout służył wyłącznie do komunikacji z main.py.
with redirect_stdout(sys.stderr):
    from super_resolution import upscale



def process_image(input_path, output_path):
    with Image.open(input_path) as image:
        image = image.convert("RGB")

        with redirect_stdout(sys.stderr):
            result = upscale(image)

        # upscale() zwraca numpy.ndarray, a nie PIL.Image.
        if isinstance(result, np.ndarray):
            result = Image.fromarray(result)

        result.save(output_path)



print(json.dumps({"status": "ready"}), flush=True)


# Proces działa przez cały czas i przyjmuje kolejne obrazy.
for line in sys.stdin:
    try:
        request = json.loads(line)

        if request.get("command") == "stop":
            print(json.dumps({"status": "stopped"}), flush=True)
            break

        input_path = request["input"]
        output_path = request["output"]

        process_image(input_path, output_path)

        print(json.dumps({"status": "ok"}), flush=True)

    except Exception as e:
        print(
            json.dumps({
                "status": "error",
                "message": str(e)
            }),
            flush=True
        )
