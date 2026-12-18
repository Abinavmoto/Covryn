# Detection benchmark data

Run this from the repository root with Python 3.10 or newer. It uses only the
standard library.

```bash
python benchmarks/detection/download_coco32.py
```

The script fetches 32 JPEGs (5.3 MiB total) into `data/coco32/val2017/`.
Use `--output-dir PATH` to choose another image directory. Repeating the command
verifies the manifest and each JPEG by SHA-256, reuses valid files and downloads
only missing ones. If a checksum fails, move the named file out of the cache and
run the command again. Keep the photos local. The repository ignores `data/`.

## Sample and scope

[instances_val32.json](instances_val32.json) has **187 labeled objects across
48 categories**. It is a small check for comparing detector settings on the same
inputs. People account for 75 of the boxes, and many classes appear only once.
These stills cannot measure track identity retention or support a claim of
accuracy on the full COCO validation set.

To reproduce the selection from the [COCO 2017 annotations](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip),
use `annotations/instances_val2017.json` with SHA-256
`e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`.

1. Exclude images with any `iscrowd=1` annotation. Keep images with license ID 4.
2. Sort by numeric image ID and take the first 32 before running any detector.
3. Keep all annotations for those images in source order, omitting only
   `segmentation`. Keep the original `info`, `licenses` and `categories` arrays
   or objects. Add `download_url` and `sha256` to each selected image.

Each COCO `bbox` is `[left, top, width, height]` in original image pixels.
COCO's category IDs have gaps. For models using the standard 80-class COCO
order, map zero-based class index `i` to `manifest["categories"][i]["id"]`.

## Attribution

The [COCO Consortium](https://cocodataset.org/dataset/termsofuse.htm) licenses
the source annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The changes to the annotations are described above. Photographers retain rights
to the images. COCO lists all 32 selected photos under
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The manifest includes
the Flickr image URLs. Check the source and credit the individual photographer
if you redistribute a photo.
