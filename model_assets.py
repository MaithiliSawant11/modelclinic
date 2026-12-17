"""Read verified model weights from the checked-out repository."""
from hashlib import sha256
import json
import lzma
from pathlib import Path

MODELS = Path(__file__).resolve().parent / "models"


def model_source(name):
    """Prefer a local training export, otherwise decode the bundled model in memory."""
    local = MODELS / f"{name}.onnx"
    if local.is_file():
        return str(local)
    try:
        manifest = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))[name]
        decoder = lzma.LZMADecompressor()
        output = bytearray()
        for part in manifest["parts"]:
            output.extend(decoder.decompress((MODELS / "weights" / part).read_bytes()))
        if not decoder.eof or decoder.unused_data or sha256(output).hexdigest() != manifest["sha256"]:
            raise ValueError("Model checksum mismatch")
        return bytes(output)
    except (OSError, ValueError, EOFError, lzma.LZMAError, KeyError) as exc:
        raise ValueError(f"Could not verify {name} weights. Restore the full models folder from GitHub.") from exc
