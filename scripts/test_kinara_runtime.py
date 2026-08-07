import argparse

import numpy as np

from frigate_detector_kinara.runtime.backend.dvapi_backend import DvapiBackend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.1.10")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--sdk-root", default="/opt/kinara")
    parser.add_argument(
        "--model",
        default="/opt/kinara/models/model.dvm",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    args = parser.parse_args()

    backend = DvapiBackend(
        host=args.host,
        port=args.port,
        sdk_root=args.sdk_root,
    )

    try:
        backend.load_model(args.model)

        tensor = np.zeros(
            (3, args.height, args.width),
            dtype=np.int8,
        )

        outputs = backend.infer(tensor)

        print("KINARA RUNTIME OK")
        print(f"outputs: {len(outputs)}")

        for index, output in enumerate(outputs):
            print(
                f"{index}: shape={output.shape} "
                f"dtype={output.dtype}"
            )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
