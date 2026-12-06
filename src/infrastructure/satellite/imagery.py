"""Sentinel-2 catalog access and reproducible field-scale raster processing."""
from dataclasses import dataclass
import io
import math
from collections import defaultdict, deque
from urllib.parse import urlsplit

import httpx
import numpy as np
import rasterio
from PIL import Image
from rasterio.features import geometry_mask
from rasterio.transform import Affine, array_bounds, from_bounds, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, transform_bounds, transform_geom, reproject
from shapely.geometry import mapping, shape

SEARCH = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-c1-l2a"
VERSION = "s2-c1-scl-v1"
MIN_COVERAGE = 0.7
MIN_PIXELS = 9
METRICS = {"ndvi": (10, "nir", "red"), "ndmi": (20, "nir08", "swir16")}
CLOUD_SCL_CLASSES = (3, 8, 9, 10)
ASSET_HOSTS = {
    "e84-earth-search-sentinel-data.s3.amazonaws.com",
    "e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com",
    "sentinel-cogs.s3.us-west-2.amazonaws.com",
    "sentinel-cogs.s3.amazonaws.com",
}


@dataclass(frozen=True)
class MaskConfig:
    """Configurable, versioned Sentinel-2 SCL mask and cloud-edge dilation settings."""

    clear_scl_classes: tuple[int, ...] = (4, 5, 6)
    include_dark_pixels: bool = False
    include_unclassified: bool = False
    dilate_cloud_pixels: int = 1

    @property
    def effective_clear_classes(self) -> tuple[int, ...]:
        classes = list(self.clear_scl_classes)
        if self.include_dark_pixels and 2 not in classes:
            classes.append(2)
        if self.include_unclassified and 7 not in classes:
            classes.append(7)
        return tuple(sorted(set(classes)))

    @property
    def version(self) -> str:
        code = "".join(str(item) for item in self.effective_clear_classes)
        return f"scl-{code}-dilate{max(0, int(self.dilate_cloud_pixels))}"


DEFAULT_MASK_CONFIG = MaskConfig()


def validate_boundary(geometry):
    if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise ValueError("Use a GeoJSON Polygon or MultiPolygon")
    try:
        polygon = shape(geometry)
        west, south, east, north = polygon.bounds
    except (TypeError, ValueError, KeyError, AttributeError, IndexError) as exc:
        raise ValueError("Invalid field geometry") from exc
    if polygon.is_empty or not polygon.is_valid or polygon.has_z:
        raise ValueError("Use a valid two-dimensional field boundary")
    if not (-180 <= west < east <= 180 and -80 <= south < north <= 84):
        raise ValueError("Field coordinates must be longitude/latitude within UTM coverage")
    if east - west > 0.2 or north - south > 0.2:
        raise ValueError("The pilot supports field extents up to 0.2 degrees per axis")
    center = polygon.centroid
    zone = min(60, int((center.x + 180) / 6) + 1)
    crs = f"EPSG:{(32600 if center.y >= 0 else 32700) + zone}"
    projected = transform_geom("EPSG:4326", crs, mapping(polygon))
    projected_shape = shape(projected)
    if projected_shape.area <= 0:
        raise ValueError("Field boundary area must be positive")
    if projected_shape.area > 50_000_000:
        raise ValueError("The pilot supports boundaries up to 5,000 hectares")
    return mapping(polygon), crs, round(projected_shape.area / 10_000, 3)


def assess_parcel_geometry(geometry):
    """Validate boundary and flag small or narrow parcels across 10m/20m Sentinel-2 grids."""
    normalized, crs, area_ha = validate_boundary(geometry)
    projected = transform_geom("EPSG:4326", crs, normalized)
    projected_shape = shape(projected)
    eligible_pixels = {}
    strictly_interior = {}
    for metric, (resolution, _, _) in METRICS.items():
        grid = make_grid(projected, crs, resolution)
        dimensions = (grid["height"], grid["width"])
        interior = geometry_mask([projected], out_shape=dimensions, transform=grid["transform"], invert=True)
        eligible_pixels[metric] = int(interior.sum())
        eroded = ~_dilate_mask(~interior, 1)
        strictly_interior[metric] = int(eroded.sum())

    perimeter = projected_shape.length
    compactness = (4 * math.pi * projected_shape.area / (perimeter ** 2)) if perimeter > 0 else 0.0
    flags = []
    warnings = []
    if eligible_pixels["ndvi"] < MIN_PIXELS:
        flags.append("insufficient_ndvi_pixels")
        warnings.append(
            f"Only {eligible_pixels['ndvi']} interior 10 m pixels; at least {MIN_PIXELS} are required for NDVI."
        )
    if eligible_pixels["ndmi"] < MIN_PIXELS:
        flags.append("insufficient_ndmi_pixels")
        warnings.append(
            f"Only {eligible_pixels['ndmi']} interior 20 m pixels; at least {MIN_PIXELS} are required for NDMI."
        )
    if area_ha < 0.5 or eligible_pixels["ndvi"] < 25:
        flags.append("small_parcel")
        warnings.append("Small parcel area limits pixel sample size under partial cloud cover.")
    if compactness < 0.2 or (eligible_pixels["ndmi"] > 0 and strictly_interior["ndmi"] == 0):
        flags.append("narrow_parcel")
        warnings.append("Narrow geometry leaves few unmixed interior 20 m pixels away from field edges.")

    return {
        "geometry": normalized,
        "crs": crs,
        "area_ha": area_ha,
        "eligible_pixels": eligible_pixels,
        "strictly_interior_pixels": strictly_interior,
        "compactness": round(compactness, 3),
        "flags": flags,
        "warnings": warnings,
    }


def discover(geometry, start, end):
    payload = {"collections": [COLLECTION], "intersects": geometry,
               "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 100}
    groups = defaultdict(list)
    method, url = "POST", SEARCH
    with httpx.Client(timeout=30) as client:
        for _ in range(30):
            response = client.request(method, url, **({"json": payload} if method == "POST" else {}))
            response.raise_for_status()
            page = response.json()
            for item in page["features"]:
                props = item["properties"]
                key = props.get("s2:datatake_id") or props["datetime"]
                groups[key].append(item)
            next_link = next((link for link in page.get("links", []) if link["rel"] == "next"), None)
            if next_link is None:
                return groups
            url = next_link["href"]
            if urlsplit(url).scheme != "https" or urlsplit(url).netloc != urlsplit(SEARCH).netloc:
                raise ValueError("Unexpected catalog pagination URL")
            method = next_link.get("method", "GET")
            body = next_link.get("body", {})
            payload = {**payload, **body} if next_link.get("merge") else body
    raise ValueError("Catalog page limit exceeded")


def read_band_from_dataset(source, asset, grid, categorical=False):
    """Warp a single-band rasterio dataset onto the target metric grid and apply reflectance scaling."""
    source_nodata = source.nodata if source.nodata is not None else 0
    with WarpedVRT(
        source, **grid, dtype="float32", src_nodata=source_nodata, nodata=np.nan,
        resampling=Resampling.nearest if categorical else Resampling.bilinear,
    ) as vrt:
        values = vrt.read(1)
    if categorical:
        return values
    bands = asset.get("raster:bands") or [{}]
    band = bands[0] if isinstance(bands[0], dict) else {}
    default_scale = source.scales[0] if source.scales else 1.0
    default_offset = source.offsets[0] if source.offsets else 0.0
    scale = band.get("scale", default_scale)
    offset = band.get("offset", default_offset)
    if scale is None or scale == 1:
        raise ValueError("Surface reflectance scaling is missing")
    offset_value = 0.0 if offset is None else float(offset)
    return values * float(scale) + offset_value


def read_band(asset, grid, categorical=False):
    href = asset["href"]
    target = urlsplit(href)
    if target.scheme != "https" or target.netloc not in ASSET_HOSTS:
        if target.scheme == "s3" and target.netloc == "e84-earth-search-sentinel-data":
            href = f"https://{target.netloc}.s3.us-west-2.amazonaws.com{target.path}"
        else:
            raise ValueError("Unexpected Sentinel-2 asset host")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT=25,
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open(href) as source:
            return read_band_from_dataset(source, asset, grid, categorical=categorical)


def _dilate_mask(mask, radius):
    if radius <= 0:
        return mask
    result = mask.astype(bool, copy=True)
    for _ in range(radius):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        result = (
            padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
            | padded[1:-1, :-2] | padded[1:-1, 1:-1] | padded[1:-1, 2:]
            | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
        )
    return result


def make_grid(projected, crs, resolution):
    west, south, east, north = shape(projected).bounds
    left = math.floor(west / resolution) * resolution
    top = math.ceil(north / resolution) * resolution
    return {"transform": from_origin(left, top, resolution, resolution),
            "width": math.ceil((east - left) / resolution),
            "height": math.ceil((top - south) / resolution), "crs": crs}


def statistics(values, eligible):
    valid = values[np.isfinite(values)]
    coverage = len(valid) / eligible if eligible else 0
    return {"median": float(np.median(valid)) if len(valid) else None,
            "p10": float(np.percentile(valid, 10)) if len(valid) else None,
            "p90": float(np.percentile(valid, 90)) if len(valid) else None,
            "valid_pixels": len(valid), "eligible_pixels": eligible,
            "coverage": coverage, "usable": coverage >= MIN_COVERAGE and len(valid) >= MIN_PIXELS}


def process(geometry, crs, items, mask_config: MaskConfig = DEFAULT_MASK_CONFIG):
    projected = transform_geom("EPSG:4326", crs, geometry)
    arrays, metrics, bounds = {}, {}, {}
    ordered = sorted(items, key=lambda item: (item["properties"].get("eo:cloud_cover", 100), item["id"]))
    clear_classes = mask_config.effective_clear_classes
    for metric, (resolution, positive, negative) in METRICS.items():
        grid = make_grid(projected, crs, resolution)
        dimensions = (grid["height"], grid["width"])
        interior = geometry_mask([projected], out_shape=dimensions, transform=grid["transform"], invert=True)
        eligible = int(interior.sum())
        values = np.full(dimensions, np.nan, dtype="float32")
        rgb = np.full((*dimensions, 3), np.nan, dtype="float32") if metric == "ndvi" else None
        for item in ordered:
            assets = item["assets"]
            if "scl" not in assets or positive not in assets or negative not in assets:
                continue
            scl = read_band(assets["scl"], grid, categorical=True)
            cloud_buffer = _dilate_mask(np.isin(scl, CLOUD_SCL_CLASSES), mask_config.dilate_cloud_pixels)
            clear = interior & np.isin(scl, clear_classes) & ~cloud_buffer
            fill = clear & ~np.isfinite(values)
            if not fill.any():
                continue
            a, b = (read_band(assets[key], grid) for key in (positive, negative))
            denominator = a + b
            valid = fill & np.isfinite(denominator) & (denominator > 1e-6) & (a >= 0) & (b >= 0)
            values[valid] = ((a[valid] - b[valid]) / denominator[valid]).clip(-1, 1)
            if rgb is not None and valid.any() and "green" in assets and "blue" in assets:
                rgb[valid] = np.stack([b, read_band(assets["green"], grid),
                                       read_band(assets["blue"], grid)], axis=-1)[valid]
        arrays[metric] = values
        arrays[f"{metric}_transform"] = np.array(grid["transform"][:6], dtype="float64")
        if rgb is not None:
            arrays["rgb"] = rgb
        metrics[metric] = {
            **statistics(values, eligible),
            "resolution_m": resolution,
            "mask_version": mask_config.version,
            "grid": {
                "crs": crs,
                "resolution_m": resolution,
                "width": grid["width"],
                "height": grid["height"],
                "transform": list(grid["transform"][:6]),
            },
        }
        bounds[metric] = transform_bounds(crs, "EPSG:4326", *array_bounds(*dimensions, grid["transform"]))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, crs=np.array(crs), **arrays)
    return metrics, bounds, buffer.getvalue()


def compare(before, after, eligible, metric="ndvi"):
    with np.load(io.BytesIO(before)) as old, np.load(io.BytesIO(after)) as new:
        delta = new[metric] - old[metric]
    return statistics(delta, eligible), delta


def analyze_change_patches(delta, resolution_m, threshold=-0.10, min_patch_pixels=4):
    """Measure affected area and connected-component patch size for vegetation/moisture declines."""
    valid_mask = np.isfinite(delta)
    valid_count = int(valid_mask.sum())
    declined = valid_mask & (delta <= threshold)
    affected_pixels = int(declined.sum())
    height, width = delta.shape[:2]
    visited = np.zeros((height, width), dtype=bool)
    largest_patch = 0
    coherent_patches = 0
    for row in range(height):
        for col in range(width):
            if not declined[row, col] or visited[row, col]:
                continue
            size = 0
            queue = deque([(row, col)])
            visited[row, col] = True
            while queue:
                r, c = queue.popleft()
                size += 1
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < height and 0 <= nc < width and declined[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            queue.append((nr, nc))
            if size > largest_patch:
                largest_patch = size
            if size >= min_patch_pixels:
                coherent_patches += 1
    pixel_area_ha = (resolution_m ** 2) / 10_000.0
    return {
        "threshold": threshold,
        "affected_pixels": affected_pixels,
        "affected_area_ha": round(affected_pixels * pixel_area_ha, 4),
        "affected_fraction": round(affected_pixels / valid_count, 4) if valid_count else 0.0,
        "largest_patch_pixels": largest_patch,
        "coherent_patches": coherent_patches,
    }


def map_preview(raster, layer, values=None):
    metric = "ndmi" if layer == "ndmi" else "ndvi"
    with np.load(io.BytesIO(raster)) as data:
        if values is None:
            values = data[layer]
        source = Affine(*data[f"{metric}_transform"])
        crs = str(data["crs"].item())
    height, width = values.shape[:2]
    bounds = transform_bounds(crs, "EPSG:3857", *array_bounds(height, width, source))
    destination = from_bounds(*bounds, width, height)
    channels = np.moveaxis(values, -1, 0) if layer == "rgb" else values[np.newaxis]
    warped = np.full(channels.shape, np.nan, dtype="float32")
    reproject(channels, warped, src_transform=source, src_crs=crs, src_nodata=np.nan,
              dst_transform=destination, dst_crs="EPSG:3857", dst_nodata=np.nan,
              resampling=Resampling.nearest)
    return preview(np.moveaxis(warped, 0, -1) if layer == "rgb" else warped[0], layer)


def preview(values, layer):
    if layer == "rgb":
        valid = np.isfinite(values).all(axis=-1)
        rgb = (np.nan_to_num(values).clip(0, 0.3) / 0.3 * 255).astype("uint8")
    else:
        valid = np.isfinite(values)
        low, high = (-0.35, 0.35) if layer == "change" else (-1, 1)
        fraction = (np.nan_to_num(values).clip(low, high) - low) / (high - low)
        palette = ((170, 52, 42), (254, 244, 200), (26, 121, 81))
        stops = [0, 0.5, 1]
        rgb = np.stack([np.interp(fraction, stops, channel) for channel in zip(*palette)], axis=-1).astype("uint8")
    output = io.BytesIO()
    Image.fromarray(np.dstack([rgb, valid.astype("uint8") * 255])).save(output, format="PNG")
    return output.getvalue()
