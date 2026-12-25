"""Rank page hypotheses on a bounded working image, independent of annotations."""
import cv2
import numpy as np


def order_points(points):
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(pts).all():
        raise ValueError("Coordonnées invalides.")
    hull = cv2.convexHull(pts, clockwise=False).reshape(-1, 2)
    if len(hull) != 4 or cv2.contourArea(hull) < 1:
        raise ValueError("Quatre coins convexes distincts sont nécessaires.")
    first = np.lexsort((hull[:, 1], hull.sum(axis=1)))[0]
    return np.roll(hull, -first, axis=0)


def polygons(mask):
    minimum = mask.size * .035
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:15]:
        if cv2.contourArea(contour) < minimum:
            break
        # Fit four supporting lines even when an obstacle splits a side.
        box = cv2.boxPoints(cv2.minAreaRect(contour))
        if (box >= 0).all() and (box < mask.shape[::-1]).all() and cv2.contourArea(box) > minimum:
            yield order_points(box)
        for curve in (contour, cv2.convexHull(contour)):
            length = cv2.arcLength(curve, True)
            for epsilon in (.012, .025, .045, .065):
                poly = cv2.approxPolyDP(curve, epsilon * length, True)
                if len(poly) == 4 and cv2.isContourConvex(poly):
                    yield order_points(poly)
                    break


def evidence(quad, distance, image):
    h, w = distance.shape
    area = cv2.contourArea(quad) / (w * h)
    if not .04 <= area <= .97:
        return
    sides = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < .11 * min(h, w) or lengths.max() > 4 * lengths.min():
        return
    unit = sides / lengths[:, None]
    angles = np.abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1))
    if angles.max() > .86:
        return
    samples = quad[:, None] + sides[:, None] * np.linspace(.06, .94, 48)[None, :, None]
    normal = np.stack((-unit[:, 1], unit[:, 0]), axis=1)[:, None]
    offset = max(2, min(h, w) * .022)
    indices = np.rint(samples[None] + np.array([0, offset, -offset])[:, None, None, None] * normal).astype(int)
    x, y = indices.transpose(3, 0, 1, 2)
    x[0] = x[0].clip(0, w-1)
    y[0] = y[0].clip(0, h-1)
    border = (x[2] < 0) | (x[2] >= w) | (y[2] < 0) | (y[2] >= h)
    if border.mean() > .32:
        return
    inside, outside = image[y[1:].clip(0, h-1), x[1:].clip(0, w-1)].astype(float)
    contrast = np.linalg.norm(inside - outside, axis=2)
    support = (distance[y[0], x[0]] <= max(2, min(h, w) * .015)).mean(axis=1)
    center = np.linalg.norm(quad.mean(axis=0) / [w, h] - .5)
    # Prefer broad, light page margins over dark printed objects or text blocks.
    margin = np.median(inside.mean(axis=2))
    # Chroma changes persist across boundaries even under uneven illumination.
    delta = inside - outside
    color_step = np.abs(np.median(delta[:, :, 0] - delta[:, :, 2], axis=1))
    color_support = np.minimum(color_step / 12, 1)
    score = (support.mean() + .45 * support.min() + .5 * np.minimum(contrast / 38, 1).mean()
             + 1.4 * np.sqrt(area) - .6 * angles.mean() - 1.25 * center - border.mean()
             + .65 * margin / 255 + .65 * color_support.mean() + .55 * color_support.min())
    uncertain = (area < .08 or support.min() < .45 or support.mean() < .72 or border.any()
                 or angles.max() > .65 or np.median(contrast) < 10)
    return score, bool(uncertain)


def ranked(image, edges):
    height, width = image.shape[:2]
    if min(height, width) < 32 or edges.shape != (height, width):
        raise ValueError("Image trop petite ou dimensions incohérentes.")
    scale = min(1., 800 / max(width, height))
    frame = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    smooth = cv2.GaussianBlur(frame, (5, 5), 0)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    chroma = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)[:, :, 2]
    fine = cv2.Canny(gray, 12, 36) | cv2.Canny(chroma, 6, 18)
    primary = cv2.resize(edges, (w, h), interpolation=cv2.INTER_AREA)
    distance = cv2.distanceTransform(np.uint8(fine == 0), cv2.DIST_L2, 3)
    closed = cv2.morphologyEx(fine, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    masks = [primary, fine, closed, threshold]
    for channel in (gray, chroma):
        lo, hi = np.percentile(channel, (5, 95))
        for level in np.unique(np.linspace(lo, hi, 10).astype(int)):
            mask = cv2.threshold(channel, int(level), 255, cv2.THRESH_BINARY)[1]
            masks.append(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    # Bridge narrow occlusions in both light and dark chromatic regions.
    radius = max(3, int(min(h, w) * .045))
    bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1,) * 2)
    for channel in (chroma, gray):
        for level in np.unique(np.percentile(channel, [5, 8, 10, 12, 14, 16, 20, 25, 75, 85, 92]).astype(int)):
            mask = cv2.threshold(channel, int(level), 255, cv2.THRESH_BINARY)[1]
            if cv2.countNonZero(mask) > mask.size / 2:
                mask = cv2.bitwise_not(mask)
            clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            masks.append(cv2.morphologyEx(clean, cv2.MORPH_CLOSE, bridge))
    best = None
    seen = set()
    for mask in masks:
        for quad in polygons(mask):
            key = tuple(quad.ravel())
            if key in seen:
                continue
            seen.add(key)
            result = evidence(quad, distance, smooth)
            if result and (best is None or result[0] > best[0]):
                best = (*result, quad)
    if best is None or best[0] < .85:
        return None
    score, uncertain, quad = best
    method = "Uncertain contours" if uncertain or score < 1.45 else "Ranked contours"
    diagnostics = {key: cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                   for key, mask in zip(("enhanced_edges", "closed_edges", "threshold"), (fine, closed, threshold))}
    return quad * np.float32([width / w, height / h]), method, diagnostics
