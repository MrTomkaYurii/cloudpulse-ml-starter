"""Лекція 3: чому чужий .pkl небезпечний і як його зупиняє skops. Команда нешкідлива: лише друкує рядок."""
import pickle
import pickletools
from pathlib import Path

import skops.io as sio

from bikepulse.registry import UnsafeModelError, load_model


class FakeModel:
    """Прикидається моделлю. Під час читання файлу Python сам викличе print(...)."""

    def __reduce__(self):
        return (print, ("  !!! цей рядок надрукував файл моделі, а не наша програма",))


def main() -> None:
    folder = Path("unsafe_demo")
    folder.mkdir(exist_ok=True)
    pkl, skp = folder / "model.pkl", folder / "model.skops"
    pkl.write_bytes(pickle.dumps(FakeModel()))
    sio.dump({"model": print}, skp)

    print("1. Що всередині model.pkl (читаємо, не виконуємо):")
    for op, arg, _ in pickletools.genops(pkl.read_bytes()):
        if op.name in {"SHORT_BINUNICODE", "STACK_GLOBAL", "REDUCE"}:
            print(f"   {op.name:18s}{str(arg or '')[:48]}")
    print("2. pickle.load:")
    with pkl.open("rb") as f:
        pickle.load(f)
    print("3. skops, той самий задум:")
    try:
        load_model(skp)
    except UnsafeModelError as e:
        print(f"   зупинено до завантаження. {e}")


if __name__ == "__main__":
    main()
