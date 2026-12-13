from __future__ import annotations

import hashlib
import io
import json
import os
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ..data import CLASSES
from ..images import RENDER_VERSION, render

SCHEMA_VERSION = 2


def identifier(value: str, name="identifier") -> str:
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",value):
        raise ValueError(f"{name}: use 1-64 letters, digits, underscores or hyphens")
    return value


class DatasetStore:
    """PNG is installed first; JSON is the commit marker. An interrupted save may
    leave an orphan PNG, which audit detects and never counts as a usable sample.
    """

    def __init__(self, root):
        self.root = Path(root)

    def save(self, drawing, label: str, writer: str, session: str, provenance: dict):
        if label not in CLASSES:
            raise ValueError("Invalid class")
        identifier(writer,"writer")
        identifier(session,"session")
        if str(uuid.UUID(drawing.sample_id)) != drawing.sample_id:
            raise ValueError("sample_id must be a canonical UUID")
        if not drawing.quality_ok:
            raise ValueError("A sample that failed quality checks cannot be saved")
        folder = self.root/label
        folder.mkdir(parents=True,exist_ok=True)
        base = folder/drawing.sample_id
        image_path, metadata_path = base.with_suffix(".png"),base.with_suffix(".json")
        reservation = self.root/f".{drawing.sample_id}.lock"
        # Exclusive reservation protects against another instance saving the same UUID.
        lock = reservation.open("x",encoding="utf-8")
        temporary = []
        installed_png = False
        committed = False
        try:
            lock.write("airwrite dataset commit in progress\n")
            lock.flush()
            if any((self.root/c/f"{drawing.sample_id}{suffix}").exists()
                   for c in CLASSES for suffix in (".png",".json")):
                raise FileExistsError(f"Sample {drawing.sample_id} already exists")
            image_buffer = io.BytesIO()
            render(drawing.strokes).save(image_buffer,format="PNG")
            image_bytes = image_buffer.getvalue()
            metadata = {
                "schema_version":SCHEMA_VERSION,"id":drawing.sample_id,"label":label,
                "writer":writer,"session":session,"source":"air",
                "synthetic":bool(provenance.get("synthetic",False)),
                "created_at_utc":datetime.now(timezone.utc).isoformat(),
                "track_id":drawing.target_id,"frame_size":list(drawing.frame_size),
                "coordinate_system":"x_pixel/frame_height,y_pixel/frame_height",
                "duration":drawing.duration,"strokes":drawing.strokes,
                "raw_strokes_x_y_t":drawing.raw_strokes,
                "quality":dict(drawing.quality),"dropped_jumps":drawing.dropped_jumps,
                "render_version":RENDER_VERSION,
                "image":{"file":image_path.name,"width":224,"height":224,"mode":"L",
                         "sha256":hashlib.sha256(image_bytes).hexdigest()},
                "provenance":dict(provenance)
            }
            json_bytes = (json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8")
            for destination,payload in ((image_path,image_bytes),(metadata_path,json_bytes)):
                staging = folder/f".{drawing.sample_id}-{uuid.uuid4().hex}.tmp"
                temporary.append(staging)
                with staging.open("xb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(staging,destination)
                if destination == image_path:
                    installed_png = True
                else:
                    committed = True
            return metadata_path
        finally:
            lock.close()
            for path in temporary:
                path.unlink(missing_ok=True)
            if installed_png and not committed:
                image_path.unlink(missing_ok=True)
            reservation.unlink(missing_ok=True)

    def counts(self, writer=None, session=None):
        counts = Counter({label:0 for label in CLASSES})
        for path in self.root.glob("*/*.json"):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                if writer is not None and row.get("writer") != writer:
                    continue
                if session is not None and row.get("session") != session:
                    continue
                if row.get("schema_version") == SCHEMA_VERSION and row.get("label") in counts and path.with_suffix(".png").is_file():
                    counts[row["label"]] += 1
            except (OSError,ValueError,TypeError):
                continue
        return dict(counts)
