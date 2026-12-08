# Command-line interface

```bash
ichvol reconstruct \
  --front front.png --left left.png --head head.png \
  --dpi 96 --algo intersect
# volume: 12.34 cm3  |  voxels: 198432
```

| Flag | Default | Description |
| --- | --- | --- |
| `--front` | required | Frontal (y–z) view image |
| `--left` | required | Left/coronal (x–z) view image |
| `--head` | required | Axial/top (x–y) view image |
| `--dpi` | required | Dots per inch of the source images (> 0) |
| `--algo` | `intersect` | `intersect` or `scuptor` |
| `--threshold` | `128` | Binarisation threshold (0–255) |

Exit codes: `0` success, `1` invalid input (e.g. unreadable image, size
mismatch), `2` bad command-line usage. `ichvol --version` prints the version.
