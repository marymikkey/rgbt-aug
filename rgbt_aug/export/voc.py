"""Pascal VOC XML export and import.

Conventions:
- one file per frame and modality: <pair_id>_rgb.xml, <pair_id>_ir.xml;
- VOC pixel coordinates are 1-based and inclusive. The canonical half-open box
  [x1, x2) covers 0-based pixels x1..x2-1, i.e. 1-based x1+1..x2, so
  xmin = x1 + 1, xmax = x2 (same for y). Coordinates are written as floats with
  4 decimals so that the round trip stays within 1e-3 px;
- difficult = 1 for objects visible only in IR (set by the caller on the RGB copy);
- attributes VOC has no field for (track_id) go to an <extra> block instead of
  being dropped.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

from ..types import Box, Sample

PREC = 4


def _fmt(v: float) -> str:
    return f"{v:.{PREC}f}"


def write_voc(sample: Sample, modality: str, out_dir: Path, image_name: str) -> Path:
    img = sample.image(modality)
    h, w = img.shape[:2]
    depth = 1 if img.ndim == 2 else img.shape[2]

    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = modality
    ET.SubElement(root, "filename").text = image_name
    ET.SubElement(root, "pair_id").text = sample.pair_id
    ET.SubElement(root, "modality").text = modality
    size = ET.SubElement(root, "size")
    for k, v in (("width", w), ("height", h), ("depth", depth)):
        ET.SubElement(size, k).text = str(v)

    for b in sample.boxes[modality]:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = b.cls
        ET.SubElement(obj, "truncated").text = str(int(b.truncated))
        ET.SubElement(obj, "occluded").text = str(int(b.occluded))
        ET.SubElement(obj, "difficult").text = str(int(b.difficult))
        bb = ET.SubElement(obj, "bndbox")
        ET.SubElement(bb, "xmin").text = _fmt(b.x1 + 1)
        ET.SubElement(bb, "ymin").text = _fmt(b.y1 + 1)
        ET.SubElement(bb, "xmax").text = _fmt(b.x2)
        ET.SubElement(bb, "ymax").text = _fmt(b.y2)
        if b.track_id is not None:
            extra = ET.SubElement(obj, "extra")
            ET.SubElement(extra, "track_id").text = str(b.track_id)

    ET.indent(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{sample.pair_id}_{modality}.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def read_voc(path: Path, one_based: bool = True) -> tuple[dict, list[Box]]:
    """Read a VOC file into canonical boxes.

    one_based=False is for sources that store 0-based half-open coordinates.
    """
    root = ET.parse(path).getroot()
    meta = {
        "filename": root.findtext("filename"),
        "pair_id": root.findtext("pair_id"),
        "modality": root.findtext("modality"),
        "width": int(root.findtext("size/width")),
        "height": int(root.findtext("size/height")),
    }
    off = 1.0 if one_based else 0.0
    boxes = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        track = obj.findtext("extra/track_id")
        boxes.append(Box(
            x1=float(bb.findtext("xmin")) - off,
            y1=float(bb.findtext("ymin")) - off,
            x2=float(bb.findtext("xmax")),
            y2=float(bb.findtext("ymax")),
            cls=obj.findtext("name").strip(),
            truncated=int(obj.findtext("truncated") or 0),
            occluded=int(obj.findtext("occluded") or 0),
            difficult=int(obj.findtext("difficult") or 0),
            track_id=int(track) if track is not None else None,
        ))
    return meta, boxes
