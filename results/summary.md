| Mode | Modality | mAP@0.5 | mAP@0.5:0.95 | Recall | Recall S | Recall M | Recall L |
|---|---|---|---|---|---|---|---|
| full | rgbt | 0.9148 | 0.5280 | 0.8830 | nan | 0.4383 | 0.9054 |
| geometry | rgbt | 0.9058 | 0.5227 | 0.8339 | nan | 0.1738 | 0.8670 |
| none | rgbt | 0.7322 | 0.4127 | 0.6972 | nan | 0.1209 | 0.7261 |

| Augmented set | Samples | Boxes kept | Boxes dropped | Drop rate |
|---|---|---|---|---|
| aug_geometry | 10251 | 56592 | 3602 | 0.0598 |
| aug_full | 10251 | 56592 | 3602 | 0.0598 |

Export check:
- llvip: 42437 boxes, max error 0.00e+00 px
- aug: 56592 boxes, max error 0.00e+00 px
- metric difference after export: mAP50 0.00e+00, mAP50-95 0.00e+00
