"""Read one line without giving the VLM a different image canvas."""

from PIL import Image

from . import printed_words


def keep_rows(image):
    """Keep the full width of every detected band, blanking all other rows."""
    rgb = image.convert("RGB")
    for (_, top, _, bottom), _, _ in printed_words.panels(rgb):
        canvas = Image.new("RGB", rgb.size, "white")
        canvas.paste(rgb.crop((0, top, rgb.width, bottom)), (0, top))
        yield canvas
