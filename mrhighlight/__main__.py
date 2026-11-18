from .cli import main

if __name__ == "__main__":  # guard: required for multiprocessing on Windows (tune)
    raise SystemExit(main())
