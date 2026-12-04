def normalized_2d_position_pages(
    torch_module,
    *,
    patches,
    pos_embed,
    source_rows: int,
    source_cols: int,
    image_sizes,
    patch_size: int,
    content_sizes=None,
    content_normalized: bool = False,
):
    from pathlib import Path
    import importlib.util
    mod_path = Path(r"C:\Users\pmand\Documents\Codex\qtensor-ocr\models\openthai22_markdown_raw\hf_prefix_geometry.py")
    spec = importlib.util.spec_from_file_location("hf_prefix_geometry", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._normalized_2d_position_pages(
        torch_module,
        patches=patches,
        pos_embed=pos_embed,
        source_rows=source_rows,
        source_cols=source_cols,
        image_sizes=image_sizes,
        patch_size=patch_size,
        content_sizes=content_sizes,
        content_normalized=content_normalized,
    )
