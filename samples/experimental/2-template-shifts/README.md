## Observation
The OMR layout is slightly different on colored thick papers vs on xeroxed thin papers. The shift becomes noticible in case of OMR with large number of questions.

We overlapped a colored OMR sheet with a xerox copy of the same OMR sheet(both printed on A4 papers) and observed that there is a great amount of layout sheet as we reach the bottom of the OMR.

Link to an explainer with a real life example: [Google Drive](https://drive.google.com/drive/folders/1GpZTmpEhEjSALJEMjHwDafzWKgEoCTOI?usp=sharing)

## Reasons for shifts in Template layout:
Listing out a few reasons for the above observation:

### Printer margin setting
The margin settings for different printers may be different for the same OMR layout. Thus causing the print to become elongated either horizontally, vertically or both ways. This can also

### The Fan-out effect
The fan-out effect is usually observed in a sheet fed offset press. Depending on how the papers are made, their dimensions have a tendency to change when they are exposed to moisture or water.

The standard office papers(80 gsm) can easily capture moisture and change shape e.g. in case they get stored for multiple days in a place where the weather is highly humid.

Below are some examples of the GSM ranges:

- 74gsm to 90gsm – This is the basic standard office paper, used in your laser printers.
- 100gsm to 120gsm – This is stationary paper used for standard letterheads, complimentary slips.
- 130 to 170gsm – Mostly used for leaflets, posters, single-sided flyers, and brochures.

## Solution

- It is recommended to scan each types of prints into different folders and use a separate template.json layout for each of the folders. The same is presented in this sample folder.

## Optional block-shift corrector (`alignment/`)

`alignment/template.json` includes bubble `Booklet_No` and OCR `OCR_Booklet_No` (needs the `easyocr` extra). Classical `alignment/config.json` keeps `block_shift_corrector` off so sample snapshots stay torch-free.

To run with a trained checkpoint (weights are gitignored as `*.pt`):

```bash
uv run python scripts/train_block_shift_corrector.py \
  --sample-dir samples/experimental/2-template-shifts/alignment
cp outputs/ml/block_shift_corrector/model.pt \
  samples/experimental/2-template-shifts/alignment/block_shift.pt

# CLI always loads config.json — swap in the sibling enablement config:
cp samples/experimental/2-template-shifts/alignment/config.block_shift.json \
  samples/experimental/2-template-shifts/alignment/config.json
uv run main.py -i samples/experimental/2-template-shifts/alignment \
  -o outputs/experimental/2-template-shifts/alignment-ml
# restore classical config.json from git when done
```

Or copy an existing review checkpoint to `alignment/block_shift.pt` instead of retraining.

Checkpoint quality varies by train steps and curriculum; after a good holdout train,
`Booklet_No` on `omr-2.jpeg` should move toward the handwritten digits (e.g. `1573944`).
Use `scripts/review_block_shift_cross_sample.py` layouts to judge null vs ML before relying on a run.

## References

- [Paper dimensional stability in sheet-fed offset printing](https://www.diva-portal.org/smash/get/diva2:517895/FULLTEXT01.pdf)
- An analysis of a few ["Interesting" bubble sheets](https://imgur.com/a/10qwL)
