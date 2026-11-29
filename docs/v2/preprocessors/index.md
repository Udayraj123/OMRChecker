# Preprocessors

Preprocessors run in the order listed in `template.json` → `preProcessors`. Put orientation and page finders before contrast / blur when possible; CropOnMarkers / CropPage should leave the sheet at `templateDimensions`.

## Order and debug

| Tip | Detail |
|-----|--------|
| Start simple | One crop step, then add blur / contrast only if marks are noisy |
| Debug levels | `outputs.show_image_level` in `config.json` writes intermediate images |
| Diff flags | `outputs.show_preprocessors_diff.<Name>` highlights that step's change |

Generated index: [preprocessors.md](../reference/preprocessors.md).

## Guides

| Processor | When to use | Sample |
|-----------|-------------|--------|
| [CropPage](CropPage.md) | Plain page edges, no printed markers | `samples/community/UPSC-mock` |
| [CropOnMarkers](CropOnMarkers.md) | Printed markers, dots or timeline lines | `samples/1-mobile-camera` |
| [AutoRotate](AutoRotate.md) | Sheet may be upside-down / 90° wrong | `samples/2-omr-marker` |
| [FeatureBasedAlignment](FeatureBasedAlignment.md) | Align to a clean reference photo | `samples/experimental/3-feature-based-alignment` |
| [Contrast](Contrast.md) | Faint pencil or washed scans | `samples/community/JoyChopra1298` |
| [Levels](Levels.md) | Stretch mid-tones before thresholding | `samples/experimental/3-feature-based-alignment` |
| [GaussianBlur](GaussianBlur.md) | Speckle noise | `samples/3-answer-key/bonus-marking` |
| [MedianBlur](MedianBlur.md) | Salt-and-pepper noise | (snippet only) |
