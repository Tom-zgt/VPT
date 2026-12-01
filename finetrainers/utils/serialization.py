import os
import shutil
import uuid
from typing import Any, Dict, Optional

import safetensors.torch


def safetensors_torch_save_function(weights: Dict[str, Any], filename: str, metadata: Optional[Dict[str, str]] = None):
    if metadata is None:
        metadata = {}
    metadata["format"] = "pt"

    # Stage safetensors write via a local temp file so network/FUSE filesystems without mmap/ftruncate
    # do not fail with `SafetensorError: Function not implemented (os error 38)`.
    target_dir = os.path.dirname(os.path.abspath(filename))
    os.makedirs(target_dir, exist_ok=True)

    staging_dir = os.environ.get("FINETRAINERS_SAFETENSORS_STAGE_DIR", "/tmp")
    os.makedirs(staging_dir, exist_ok=True)
    tmp_path = os.path.join(
        staging_dir, f".safetensors_stage_{uuid.uuid4().hex}_{os.path.basename(filename)}"
    )
    try:
        safetensors.torch.save_file(weights, tmp_path, metadata)
        try:
            os.replace(tmp_path, filename)
        except OSError:
            shutil.copyfile(tmp_path, filename)
            os.remove(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
