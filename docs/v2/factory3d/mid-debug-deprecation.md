# Mid-debug images: `append_save_image` vs `record_preview_step`

Status: **converged**. Factory mid-steps reuse `append_save_image` call sites.

## Today

| API                                             | Role                                                                                                                          |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `DebugImages.append_save_image(title, keys, …)` | Disk / save-stack authority filtered by `save_image_level` and per-call `keys`                                                |
| `ImageTemplatePreprocessor.append_save_image`   | Forwards to `DebugImages`, and when any `key >= STEPS` (or `factory_preview_steps` opts in), also calls `record_preview_step` |
| `ImageTemplatePreprocessor.record_preview_step` | Factory-only stash — **exception path only** for mats that never enter save stacks                                            |

Gate for factory export: `should_export_preview_steps` (`show_image_level >= DebugLevel.STEPS` **or** per-pp `factory_preview_steps`).

## Converged rules

1. **One call site for new frames.** Processors (CropPage included) use `append_save_image` with keys that include `STEPS` (4+) when the frame is useful in factory3d — no separate `record_preview_step` at the call site.
2. **Keep `record_preview_step` for exceptions.** Mats that must not hit save stacks (huge, ephemeral, or privacy-sensitive) call it directly.
3. **Do not remove `DebugImages.append_save_image`.** It owns CSV/debug folder stacks; factory is a side channel.
4. **Per-preprocessor opt-in:** `outputs.factory_preview_steps` maps processor class names (or `"*"`) to `true` so factory mid-steps export without raising global `show_image_level`. Global level ≥ STEPS still enables every processor.
5. **Utils reuse:** factory write path uses `downscale_for_preview` (long edge 160), not `ImageUtils.get_padded_hstack`. Hstack stays for interactive `show_stack` only; 3d paints separate thumbs.

### `factory_preview_steps` example

```json
{
  "outputs": {
    "show_image_level": 0,
    "factory_preview_steps": {
      "CropPage": true,
      "FeatureBasedAlignment": true
    }
  }
}
```

## Not deprecated

- `InteractionUtils.show` / `show_preprocessors_diff` — human GUI, unrelated to factory emit.
