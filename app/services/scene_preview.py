from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from app.schemas.scene_plan import SceneObject3D


GREY_PALETTE = {
    "wall": ((214, 214, 214), (170, 170, 170), (232, 232, 232)),
    "floor": ((200, 200, 200), (160, 160, 160), (220, 220, 220)),
    "wall_cabinet": ((176, 176, 176), (96, 96, 96), (214, 214, 214)),
    "base_cabinet": ((148, 148, 148), (72, 72, 72), (196, 196, 196)),
    "tall_cabinet": ((156, 156, 156), (80, 80, 80), (200, 200, 200)),
    "corner_cabinet": ((150, 150, 150), (76, 76, 76), (192, 192, 192)),
    "countertop": ((188, 188, 188), (110, 110, 110), (222, 222, 222)),
    "cooktop": ((92, 92, 92), (48, 48, 48), (130, 130, 130)),
    "sink": ((110, 110, 110), (64, 64, 64), (150, 150, 150)),
    "oven": ((80, 80, 80), (42, 42, 42), (120, 120, 120)),
    "microwave": ((86, 86, 86), (48, 48, 48), (124, 124, 124)),
    "hood": ((120, 120, 120), (70, 70, 70), (160, 160, 160)),
    "open_shelf": ((198, 198, 198), (120, 120, 120), (226, 226, 226)),
    "shelf": ((198, 198, 198), (120, 120, 120), (226, 226, 226)),
    "toe_kick": ((96, 96, 96), (50, 50, 50), (130, 130, 130)),
    "drawer": ((140, 140, 140), (70, 70, 70), (184, 184, 184)),
    "faucet": ((70, 70, 70), (36, 36, 36), (110, 110, 110)),
    "refrigerator": ((132, 132, 132), (64, 64, 64), (176, 176, 176)),
    "door": ((168, 168, 168), (88, 88, 88), (206, 206, 206)),
    "window": ((190, 200, 210), (110, 120, 130), (220, 228, 236)),
    "unknown": ((176, 168, 160), (110, 100, 90), (210, 202, 194)),
    "decorative_panel": ((170, 170, 170), (90, 90, 90), (210, 210, 210)),
    "default": ((156, 156, 156), (82, 82, 82), (198, 198, 198)),
}

# Cabinet/oblique projection: the wall (small z) recedes up and to the right.
# Front faces stay rectangular; depth creates parallelogram top/side/bottom faces.
ISO_RECESS_X = 0.52
ISO_RECESS_Y = 0.30


def render_greybox_preview(objects: list[SceneObject3D], *, width: int, height: int) -> Image.Image:
    return render_isometric_preview(objects, width=width, height=height)


def render_isometric_preview(objects: list[SceneObject3D], *, width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    visible = _renderable(objects)
    if not visible:
        draw.text((24, 24), "Empty scene", fill=(80, 80, 80))
        return image

    content = [obj for obj in visible if obj.role not in {"wall"}] or visible
    z_ref = max((obj.position_3d.z + obj.size_3d.z for obj in content), default=0.0)
    corners = [_iso_point(px, py, pz, z_ref) for obj in content for px, py, pz in _box_corners(obj)]
    min_x = min(pt[0] for pt in corners)
    min_y = min(pt[1] for pt in corners)
    max_x = max(pt[0] for pt in corners)
    max_y = max(pt[1] for pt in corners)
    margin = 56
    scale = min((width - 2 * margin) / max(max_x - min_x, 1.0), (height - 2 * margin) / max(max_y - min_y, 1.0))
    origin_x = margin - min_x * scale
    origin_y = height - margin + min_y * scale
    ordered = sorted(
        [obj for obj in visible if obj.role != "wall"],
        key=lambda obj: (obj.role == "front", obj.position_3d.z, obj.position_3d.y, obj.position_3d.x),
    )
    for obj in ordered:
        _draw_box(draw, obj, origin_x, origin_y, scale, z_ref)
    _title(draw, width, "Grey-box isometric preview (depth check)")
    return image


def render_front_preview(objects: list[SceneObject3D], *, width: int, height: int, debug: bool = False) -> Image.Image:
    image = Image.new("RGB", (width, height), (248, 248, 248))
    draw = ImageDraw.Draw(image)
    visible = [obj for obj in _renderable(objects) if obj.role != "floor"]
    if not visible:
        draw.text((24, 24), "Empty scene", fill=(80, 80, 80))
        return image

    max_x = max(obj.position_3d.x + obj.size_3d.x for obj in visible)
    max_y = max(obj.position_3d.y + obj.size_3d.y for obj in visible)
    margin = 48
    scale = min((width - 2 * margin) / max(max_x, 1.0), (height - 2 * margin) / max(max_y, 1.0))
    origin_x = margin
    origin_y = height - margin
    ordered = sorted(
        [obj for obj in visible if obj.role != "front"],
        key=lambda obj: (obj.role != "wall", obj.position_3d.y, obj.position_3d.x),
    )
    for obj in ordered:
        _draw_front(draw, obj, origin_x, origin_y, scale, debug=debug)
    for door in sorted((obj for obj in visible if obj.role == "front"), key=lambda obj: (obj.position_3d.y, obj.position_3d.x)):
        _draw_front_detail(draw, door, origin_x, origin_y, scale)
    _title(draw, width, "Grey-box front elevation (compare to original 2D)")
    if debug:
        _draw_debug_legend(draw, width, height)
    return image


def render_side_preview(objects: list[SceneObject3D], *, width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height), (248, 248, 248))
    draw = ImageDraw.Draw(image)
    visible = [obj for obj in _renderable(objects) if obj.role not in {"floor"}]
    if not visible:
        draw.text((24, 24), "Empty scene", fill=(80, 80, 80))
        return image
    max_z = max(obj.position_3d.z + obj.size_3d.z for obj in visible)
    max_y = max(obj.position_3d.y + obj.size_3d.y for obj in visible)
    margin = 48
    scale = min((width - 2 * margin) / max(max_z, 1.0), (height - 2 * margin) / max(max_y, 1.0))
    origin_x = margin
    origin_y = height - margin
    ordered = sorted(visible, key=lambda obj: (obj.role == "wall", obj.position_3d.x, obj.position_3d.z))
    for obj in ordered:
        x0 = int(round(origin_x + obj.position_3d.z * scale))
        y1 = int(round(origin_y - obj.position_3d.y * scale))
        x1 = int(round(origin_x + (obj.position_3d.z + obj.size_3d.z) * scale))
        y0 = int(round(origin_y - (obj.position_3d.y + obj.size_3d.y) * scale))
        front, _, _ = _palette(obj)
        draw.rectangle(_ordered_xy(x0, y0, x1, y1), fill=front, outline=(70, 70, 70))
    _title(draw, width, "Grey-box side / depth elevation")
    return image


def iso_project(x: float, y: float, z: float, z_ref: float) -> tuple[float, float]:
    recede = z_ref - z
    return x + ISO_RECESS_X * recede, y + ISO_RECESS_Y * recede


def _iso_point(x: float, y: float, z: float, z_ref: float) -> tuple[float, float]:
    return iso_project(x, y, z, z_ref)


def _box_corners(obj: SceneObject3D) -> list[tuple[float, float, float]]:
    x, y, z = obj.position_3d.x, obj.position_3d.y, obj.position_3d.z
    w, h, d = obj.size_3d.x, obj.size_3d.y, obj.size_3d.z
    corners = [
        (x, y, z),
        (x + w, y, z),
        (x, y + h, z),
        (x + w, y + h, z),
        (x, y, z + d),
        (x + w, y, z + d),
        (x, y + h, z + d),
        (x + w, y + h, z + d),
    ]
    if obj.primitive.kind == "corner_carcass":
        for sub in obj.primitive.subdivisions:
            sx = x + sub.origin.x
            sy = y + sub.origin.y
            sz = z + sub.origin.z
            corners.extend(
                [
                    (sx, sy, sz),
                    (sx + sub.size.x, sy, sz),
                    (sx, sy + sub.size.y, sz),
                    (sx + sub.size.x, sy + sub.size.y, sz),
                    (sx, sy, sz + sub.size.z),
                    (sx + sub.size.x, sy, sz + sub.size.z),
                    (sx, sy + sub.size.y, sz + sub.size.z),
                    (sx + sub.size.x, sy + sub.size.y, sz + sub.size.z),
                ]
            )
    return corners


def _renderable(objects: list[SceneObject3D]) -> list[SceneObject3D]:
    return [
        obj
        for obj in objects
        if obj.visible
        and obj.role not in {"scene_root", "group"}
        and not str(obj.id).startswith("structural_region_")
    ]


def _title(draw: ImageDraw.ImageDraw, width: int, text: str) -> None:
    draw.rectangle((0, 0, width, 36), fill=(236, 236, 236))
    draw.text((12, 10), text, fill=(70, 70, 70))


def _draw_debug_legend(draw: ImageDraw.ImageDraw, width: int, height: int) -> None:
    draw.rectangle((12, height - 28, width - 12, height - 8), fill=(236, 236, 236))
    draw.text((18, height - 26), "debug: id / type / zone / run_id", fill=(70, 70, 70))


def _project(x: float, y: float, z: float, origin_x: float, origin_y: float, scale: float, z_ref: float) -> tuple[int, int]:
    ix, iy = iso_project(x, y, z, z_ref)
    sx = origin_x + ix * scale
    sy = origin_y - iy * scale
    return int(round(sx)), int(round(sy))


def _palette(obj: SceneObject3D) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    return GREY_PALETTE.get(obj.type, GREY_PALETTE["default"])


def _quad_area(points: list[tuple[int, int]]) -> float:
    area = 0.0
    for index, (x0, y0) in enumerate(points):
        x1, y1 = points[(index + 1) % len(points)]
        area += x0 * y1 - x1 * y0
    return abs(area) / 2.0


def _draw_quad(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]], fill: tuple[int, int, int], outline: tuple[int, int, int]) -> None:
    if len(points) < 4 or _quad_area(points) < 2.0:
        return
    draw.polygon(points, fill=fill, outline=outline)


def _draw_box(draw: ImageDraw.ImageDraw, obj: SceneObject3D, origin_x: float, origin_y: float, scale: float, z_ref: float) -> None:
    x, y, z = obj.position_3d.x, obj.position_3d.y, obj.position_3d.z
    w, h, d = obj.size_3d.x, obj.size_3d.y, obj.size_3d.z
    p = lambda px, py, pz: _project(px, py, pz, origin_x, origin_y, scale, z_ref)
    front, side, top = _palette(obj)
    bottom = tuple(max(channel - 28, 0) for channel in side)
    outline = (55, 55, 55)
    if obj.role == "floor":
        _draw_quad(draw, [p(x, y + h, z), p(x + w, y + h, z), p(x + w, y + h, z + d), p(x, y + h, z + d)], top, outline)
        return
    # Back/underside first, then receding faces, then the rectangular front.
    _draw_quad(draw, [p(x, y, z), p(x + w, y, z), p(x + w, y, z + d), p(x, y, z + d)], bottom, outline)
    _draw_quad(draw, [p(x + w, y, z), p(x + w, y + h, z), p(x + w, y + h, z + d), p(x + w, y, z + d)], side, outline)
    _draw_quad(draw, [p(x, y + h, z), p(x + w, y + h, z), p(x + w, y + h, z + d), p(x, y + h, z + d)], top, outline)
    _draw_quad(draw, [p(x, y, z + d), p(x + w, y, z + d), p(x + w, y + h, z + d), p(x, y + h, z + d)], front, outline)
    if obj.primitive.kind == "corner_carcass":
        _draw_corner_return(draw, obj, p, front, side, top, outline)
    _draw_primitive_details(draw, obj, p, x, y, z, w, h, d)
    _label(draw, obj.id, p(x + w / 2, y + h / 2, z + d), skip=obj.role in {"wall", "floor", "front"})


def _draw_front_detail(draw: ImageDraw.ImageDraw, obj: SceneObject3D, origin_x: float, origin_y: float, scale: float) -> None:
    x0 = int(round(origin_x + obj.position_3d.x * scale))
    y1 = int(round(origin_y - obj.position_3d.y * scale))
    x1 = int(round(origin_x + (obj.position_3d.x + obj.size_3d.x) * scale))
    y0 = int(round(origin_y - (obj.position_3d.y + obj.size_3d.y) * scale))
    inset = 1 if min(abs(x1 - x0), abs(y1 - y0)) > 8 else 0
    draw.rectangle(_ordered_xy(x0 + inset, y0 + inset, x1 - inset, y1 - inset), outline=(70, 70, 70))
    if obj.type in {"open_shelf", "shelf"}:
        mid = (y0 + y1) // 2
        draw.line((x0 + inset, mid, x1 - inset, mid), fill=(90, 90, 90), width=1)


def _draw_corner_return(draw, obj: SceneObject3D, p, front, side, top, outline) -> None:
    x, y, z = obj.position_3d.x, obj.position_3d.y, obj.position_3d.z
    for sub in obj.primitive.subdivisions:
        sx = x + sub.origin.x
        sy = y + sub.origin.y
        sz = z + sub.origin.z
        sw, sh, sd = sub.size.x, sub.size.y, sub.size.z
        _draw_quad(draw, [p(sx + sw, sy, sz), p(sx + sw, sy + sh, sz), p(sx + sw, sy + sh, sz + sd), p(sx + sw, sy, sz + sd)], side, outline)
        _draw_quad(draw, [p(sx, sy + sh, sz), p(sx + sw, sy + sh, sz), p(sx + sw, sy + sh, sz + sd), p(sx, sy + sh, sz + sd)], top, outline)
        _draw_quad(draw, [p(sx, sy, sz + sd), p(sx + sw, sy, sz + sd), p(sx + sw, sy + sh, sz + sd), p(sx, sy + sh, sz + sd)], front, outline)


def _draw_front(draw: ImageDraw.ImageDraw, obj: SceneObject3D, origin_x: float, origin_y: float, scale: float, debug: bool = False) -> None:
    x0 = int(round(origin_x + obj.position_3d.x * scale))
    y1 = int(round(origin_y - obj.position_3d.y * scale))
    x1 = int(round(origin_x + (obj.position_3d.x + obj.size_3d.x) * scale))
    y0 = int(round(origin_y - (obj.position_3d.y + obj.size_3d.y) * scale))
    front, _, _ = _palette(obj)
    draw.rectangle(_ordered_xy(x0, y0, x1, y1), fill=front, outline=(70, 70, 70))
    if obj.primitive.kind == "shelf_frame":
        inset = max(2, int((x1 - x0) * 0.08))
        draw.rectangle((x0 + inset, y0 + inset, x1 - inset, y1 - inset), outline=(90, 90, 90))
        draw.line((x0 + inset, y0, x0 + inset, y1), fill=(90, 90, 90), width=2)
        draw.line((x1 - inset, y0, x1 - inset, y1), fill=(90, 90, 90), width=2)
    for sub in obj.primitive.subdivisions:
        if sub.origin.x > 1:
            vx = int(round(origin_x + (obj.position_3d.x + sub.origin.x) * scale))
            draw.line((vx, y0, vx, y1), fill=(70, 70, 70), width=1)
            continue
        sy = int(round(origin_y - (obj.position_3d.y + sub.origin.y + sub.size.y) * scale))
        draw.line((x0, sy, x1, sy), fill=(90, 90, 90), width=1)
    _label(draw, obj.id if not debug else f"{obj.id}:{obj.type}:{obj.reconstruction_status or ''}", ((x0 + x1) // 2, (y0 + y1) // 2), skip=obj.role in {"wall", "floor", "front"})
    if debug and obj.role not in {"wall", "floor", "front", "group"}:
        extra = " ".join(part for part in (obj.type, obj.architecture_role, obj.reconstruction_status, obj.run_id, obj.suppression_reason) if part)
        if extra:
            draw.text((x0 + 4, y0 + 4), extra[:28], fill=(50, 50, 50))


def _draw_primitive_details(draw, obj, p, x, y, z, w, h, d) -> None:
    if obj.primitive.kind == "shelf_frame":
        inset = min(w, h) * 0.08
        draw.polygon(
            [p(x + inset, y + inset, z + d), p(x + w - inset, y + inset, z + d), p(x + w - inset, y + h - inset, z + d), p(x + inset, y + h - inset, z + d)],
            outline=(90, 90, 90),
        )
    if obj.type == "corner_cabinet":
        draw.line([p(x, y, z + d), p(x + w, y + h, z + d)], fill=(90, 90, 90), width=1)
    for sub in obj.primitive.subdivisions:
        if sub.origin.x > 1:
            sx = x + sub.origin.x
            draw.line([p(sx, y, z + d), p(sx, y + h, z + d)], fill=(70, 70, 70), width=1)
            continue
        sy1 = y + sub.origin.y + sub.size.y
        draw.line([p(x, sy1, z + d), p(x + w, sy1, z + d)], fill=(90, 90, 90), width=1)


def _label(draw: ImageDraw.ImageDraw, text: str, point: tuple[int, int], skip: bool = False) -> None:
    if skip:
        return
    short = text.split("__")[-1] if "__" in text else text
    label = short if len(short) <= 22 else short[:19] + "..."
    cx, cy = point
    try:
        font = ImageFont.load_default()
        draw.text((cx - 20, cy - 6), label, fill=(40, 40, 40), font=font)
    except Exception:
        draw.text((cx - 20, cy - 6), label, fill=(40, 40, 40))


def _ordered_xy(x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
    left, right = (x0, x1) if x0 <= x1 else (x1, x0)
    top, bottom = (y0, y1) if y0 <= y1 else (y1, y0)
    if right <= left:
        right = left + 1
    if bottom <= top:
        bottom = top + 1
    return left, top, right, bottom
