"""Validate the Kinara runtime environment."""

from __future__ import annotations

import argparse
from pathlib import Path

from frigate_detector_kinara.runtime.backend.dvapi_backend import DvapiBackend


def ok(message: str) -> None:
    print(f"[ OK ] {message}")


def fail(message: str) -> None:
    print(f"[FAIL] {message}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.1.10")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--sdk-root", default="/opt/kinara")
    parser.add_argument(
        "--model",
        default="/opt/kinara/models/model.dvm",
    )
    args = parser.parse_args()

    sdk_root = Path(args.sdk_root)

    required = [
        sdk_root / "art/linux/x86/include/dvapi.py",
        sdk_root / "art/linux/x86/lib/libaraclient_x86_64.so",
        Path(args.model),
    ]

    failed = False

    for path in required:
        if path.is_file():
            ok(str(path))
        else:
            fail(f"missing: {path}")
            failed = True

    if failed:
        return 1

    backend = DvapiBackend(
        host=args.host,
        port=args.port,
        sdk_root=sdk_root,
    )

    try:
        dvapi = backend._load_sdk()
        ok("DVAPI import")

        session = backend._create_session(dvapi)
        ok(f"connection to {args.host}:{args.port}")

        try:
            status, endpoints = session.get_endpoint_list()

            if (
                status != dvapi.dv_status_code.DV_SUCCESS
                or not endpoints
            ):
                fail(
                    "no active Kinara endpoint "
                    f"(status={status})"
                )
                return 1

            ok(f"Kinara endpoints: {len(endpoints)}")
        finally:
            session.close()

    except Exception as exc:
        fail(f"{type(exc).__name__}: {exc}")
        return 1

    print()
    print("KINARA ENVIRONMENT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
