# GaussianBlur

Smooths high-frequency noise before thresholding.

## Minimal JSON

```json
--8<-- "docs/snippets/gaussian_blur.json"
```

## Key options

| Option | Role |
|--------|------|
| `kSize` | Odd kernel `[w, h]` |
| `sigmaX` | Gaussian sigma (0 = OpenCV default from kernel) |

## Try it

```bash
uv run main.py -i samples/3-answer-key/bonus-marking -o outputs/bonus-marking
```

## Pitfalls

- Large kernels blur adjacent bubbles together — keep `kSize` small relative to `bubbleDimensions`.
