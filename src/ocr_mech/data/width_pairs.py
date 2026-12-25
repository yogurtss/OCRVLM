"""Synthetic tables differing in the presence of a final column."""
from PIL import Image, ImageDraw

from .context_pairs import font


def width_pair(n, family, ruled):
    """Keep the canvas, title, header prefix and all previous cells fixed."""
    pitch = 75
    width = (n + 1) * pitch + 24
    title = ("Measurements", "试验记录", "Inventory", "年度汇总")[family]
    labels = [("ID", "项目", "Item", "编号")[family]] + [
        ("V", "组", "A", "列")[family] + str(i) for i in range(1, n+1)
    ]
    imgs = []
    for count in (n, n+1):
        image = Image.new("RGB", (width, 234), "white")
        draw = ImageDraw.Draw(image)
        end = 12 + count * pitch
        draw.text((width//2, 29), title, fill="black", font=font(21), anchor="mm")
        for i in range(6):
            y = 46 + i * 35
            if ruled or i in (0, 1, 5):
                draw.line((12, y, end, y), fill="black", width=2)
        for j in range(count):
            x = 12 + j * pitch
            for i in range(5):
                txt = labels[j] if not i else str(10 + (j*7 + 11*i + family) % 89)
                draw.text((x+pitch//2, 63+i*35), txt, font=font(19), anchor="mm", fill="black")
        if ruled:
            for j in range(count+1):
                x = 12 + j * pitch
                draw.line((x, 46, x, 221), fill="black")
        imgs.append(image)
    return imgs, "<fcel>"+title, "".join("<fcel>"+s for s in labels[:n])
