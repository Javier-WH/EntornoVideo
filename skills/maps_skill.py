from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class MapGenerationError(RuntimeError):
    pass


@dataclass
class MapResult:
    path: Path
    renderer: str
    region: str


def load_maps_config(config: dict[str, Any] | None) -> dict[str, Any]:
    return config or {}


def _region_extent(maps_config: dict[str, Any], map_spec: dict[str, Any]) -> tuple[list[float], str]:
    regions = maps_config.get("regions") or {}
    region_name = str(map_spec.get("region") or "world")
    if map_spec.get("extent"):
        return [float(v) for v in map_spec["extent"]], region_name
    region = regions.get(region_name)
    if region and region.get("extent"):
        return [float(v) for v in region["extent"]], region_name
    center = map_spec.get("center")
    zoom = map_spec.get("zoom")
    if isinstance(center, (list, tuple)) and len(center) == 2 and zoom:
        center_lat, center_lon = float(center[0]), float(center[1])
        width = max(12.0, 360.0 / (2 ** float(zoom)) * 1.5)
        height = width / 1.75
        extent = [
            max(-180.0, center_lon - width / 2),
            min(180.0, center_lon + width / 2),
            max(-70.0, center_lat - height / 2),
            min(80.0, center_lat + height / 2),
        ]
        return extent, region_name
    region = regions.get("world") or {}
    extent = region.get("extent") or [-180, 180, -60, 85]
    return [float(v) for v in extent], region_name


def _labels(map_spec: dict[str, Any]) -> list[dict[str, Any]]:
    labels = []
    for source_key in ("labels", "highlights", "milestones", "landmarks"):
        for item in map_spec.get(source_key) or []:
            if not isinstance(item, dict):
                continue
            lat = item.get("lat", item.get("latitude"))
            lon = item.get("lon", item.get("lng", item.get("longitude")))
            if lat is None or lon is None:
                continue
            label = dict(item)
            label["lat"] = float(lat)
            label["lon"] = float(lon)
            label["name"] = str(item.get("name") or item.get("label") or "Hito")
            labels.append(label)
    unique: dict[tuple[str, float, float], dict[str, Any]] = {}
    for label in labels:
        unique[(label["name"], label["lat"], label["lon"])] = label
    return list(unique.values())


def _point_lat_lon(point: Any) -> tuple[float, float] | None:
    if isinstance(point, dict):
        lat = point.get("lat", point.get("latitude"))
        lon = point.get("lon", point.get("lng", point.get("longitude")))
    elif isinstance(point, (list, tuple)) and len(point) >= 2:
        lat, lon = point[0], point[1]
    else:
        return None
    if lat is None or lon is None:
        return None
    return float(lat), float(lon)


def _arc_points(start: tuple[float, float], end: tuple[float, float], segments: int = 48) -> list[tuple[float, float]]:
    lat1, lon1 = start
    lat2, lon2 = end
    mid_lat = (lat1 + lat2) / 2
    mid_lon = (lon1 + lon2) / 2
    dx = lon2 - lon1
    dy = lat2 - lat1
    distance = max(0.001, math.sqrt(dx * dx + dy * dy))
    offset = distance * 0.12
    control_lat = mid_lat + dx / distance * offset
    control_lon = mid_lon - dy / distance * offset
    points = []
    for step in range(segments + 1):
        u = step / segments
        lat = (1 - u) ** 2 * lat1 + 2 * (1 - u) * u * control_lat + u**2 * lat2
        lon = (1 - u) ** 2 * lon1 + 2 * (1 - u) * u * control_lon + u**2 * lon2
        points.append((lat, lon))
    return points


def _routes(map_spec: dict[str, Any]) -> list[dict[str, Any]]:
    routes = []
    for item in map_spec.get("routes") or []:
        if not isinstance(item, dict):
            continue
        points = []
        for point in item.get("points") or []:
            parsed = _point_lat_lon(point)
            if parsed is not None:
                points.append(parsed)
        if not points and item.get("from") is not None and item.get("to") is not None:
            start = _point_lat_lon(item.get("from"))
            end = _point_lat_lon(item.get("to"))
            if start is not None and end is not None:
                points = [start, end]
        style_name = str(item.get("style") or "").lower()
        if len(points) == 2 and "arc" in style_name:
            points = _arc_points(points[0], points[1])
        if len(points) >= 2:
            routes.append({
                "name": str(item.get("name") or item.get("label") or "Ruta"),
                "points": points,
                "color": item.get("color"),
                "style": style_name,
            })
    return routes


def _new_figure(output_config: dict[str, Any], style: dict[str, Any]):
    width = int(output_config.get("width", 1344))
    height = int(output_config.get("height", 768))
    dpi = int(output_config.get("dpi", 160))
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=style.get("background", "#0d1520"))
    return fig, width, height, dpi


def _style_for_spec(maps_config: dict[str, Any], map_spec: dict[str, Any]) -> dict[str, Any]:
    style = dict(maps_config.get("style") or {})
    theme = str(map_spec.get("theme") or "").lower()
    if theme in {"clean_cartographic_light", "light", "cartographic_light"}:
        style.update({
            "background": style.get("light_background", "#f7f3e8"),
            "ocean": style.get("light_ocean", "#cfe5ef"),
            "land": style.get("light_land", "#efe4c8"),
            "border": style.get("light_border", "#8f9aa1"),
            "coastline": style.get("light_coastline", "#617883"),
            "grid": style.get("light_grid", "#b7c4ca"),
            "route": style.get("light_route", "#c47f22"),
            "marker": style.get("light_marker", "#b93135"),
            "marker_edge": "#ffffff",
            "label": style.get("light_label", "#26343c"),
            "title": style.get("light_title", "#26343c"),
            "subtitle": style.get("light_subtitle", "#5b6b72"),
        })
    return style


def _marker_color(item: dict[str, Any], style: dict[str, Any]) -> str:
    style_name = str(item.get("style") or "").lower()
    named = {
        "marker_crimson": "#b93135",
        "marker_gold": "#d99a22",
        "marker_blue": "#2878b5",
        "marker_green": "#3f8f5f",
    }
    return item.get("color") or named.get(style_name) or style.get("marker", "#d95040")


def _finish(fig, ax, output_path: Path, title: str | None, subtitle: str | None, style: dict[str, Any], dpi: int) -> None:
    if title:
        ax.set_title(title, color=style.get("title", "#f5f1e8"), fontsize=int(style.get("title_size", 18)), pad=14)
    if subtitle:
        ax.text(
            0.5,
            0.025,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color=style.get("subtitle", "#aab8c2"),
            fontsize=max(8, int(style.get("label_size", 10)) - 1),
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top = 0.88 if title else 0.96
    bottom = 0.09 if subtitle else 0.04
    fig.subplots_adjust(left=0.03, right=0.97, top=top, bottom=bottom)
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)


def _draw_cartopy(map_spec: dict[str, Any], output_path: Path, maps_config: dict[str, Any]) -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    output_config = maps_config.get("output") or {}
    style = _style_for_spec(maps_config, map_spec)
    extent, _ = _region_extent(maps_config, map_spec)
    fig, _, _, dpi = _new_figure(output_config, style)
    projection = ccrs.PlateCarree()
    ax = fig.add_subplot(1, 1, 1, projection=projection)
    ax.set_facecolor(style.get("ocean", "#13283a"))
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    resolution = "50m" if max(extent[1] - extent[0], extent[3] - extent[2]) > 35 else "10m"
    land = cfeature.NaturalEarthFeature("physical", "land", resolution, facecolor=style.get("land", "#d8ceb8"), edgecolor="none")
    ocean = cfeature.NaturalEarthFeature("physical", "ocean", resolution, facecolor=style.get("ocean", "#13283a"), edgecolor="none")
    borders = cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", resolution, facecolor="none", edgecolor=style.get("border", "#6f7f86"))
    ax.add_feature(ocean, zorder=0)
    ax.add_feature(land, zorder=1)
    ax.add_feature(borders, linewidth=0.55, zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale(resolution), linewidth=0.7, edgecolor=style.get("coastline", "#8fa4ad"), zorder=3)
    gridlines = ax.gridlines(draw_labels=False, linewidth=0.35, color=style.get("grid", "#334b5d"), alpha=0.65, linestyle="--")
    gridlines.zorder = 4

    data_crs = ccrs.PlateCarree()
    for route in _routes(map_spec):
        lats = [p[0] for p in route["points"]]
        lons = [p[1] for p in route["points"]]
        dashed = "dashed" in route.get("style", "")
        ax.plot(
            lons,
            lats,
            color=route.get("color") or style.get("route", "#f2b134"),
            linewidth=float(style.get("route_width", 2.8)),
            linestyle="--" if dashed else "-",
            transform=data_crs,
            zorder=6,
            solid_capstyle="round",
        )
        if route.get("name"):
            mid = len(route["points"]) // 2
            ax.text(
                route["points"][mid][1],
                route["points"][mid][0],
                " " + route["name"],
                color=style.get("label", "#f5f1e8"),
                fontsize=max(7, float(style.get("label_size", 10)) - 2),
                transform=data_crs,
                zorder=6,
            )
    for item in _labels(map_spec):
        ax.scatter(
            [item["lon"]],
            [item["lat"]],
            s=58,
            color=_marker_color(item, style),
            edgecolor=style.get("marker_edge", "#ffffff"),
            linewidth=1.1,
            transform=data_crs,
            zorder=7,
        )
        label_text = item["name"]
        if item.get("year"):
            label_text = f"{label_text}\n{item['year']}"
        ax.text(
            item["lon"] + (extent[1] - extent[0]) * 0.008,
            item["lat"] + (extent[3] - extent[2]) * 0.012,
            label_text,
            color=item.get("label_color") or style.get("label", "#f5f1e8"),
            fontsize=float(item.get("font_size") or style.get("label_size", 10)),
            weight="bold",
            transform=data_crs,
            zorder=8,
            path_effects=[],
        )
    _finish(fig, ax, output_path, map_spec.get("title"), map_spec.get("subtitle"), style, dpi)


def _draw_fallback(map_spec: dict[str, Any], output_path: Path, maps_config: dict[str, Any]) -> None:
    output_config = maps_config.get("output") or {}
    style = _style_for_spec(maps_config, map_spec)
    extent, _ = _region_extent(maps_config, map_spec)
    min_lon, max_lon, min_lat, max_lat = extent
    fig, _, _, dpi = _new_figure(output_config, style)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_facecolor(style.get("ocean", "#13283a"))
    ax.set_xlim(min_lon, max_lon)
    ax.set_ylim(min_lat, max_lat)
    ax.set_xlabel("Longitud", color=style.get("subtitle", "#aab8c2"))
    ax.set_ylabel("Latitud", color=style.get("subtitle", "#aab8c2"))
    ax.tick_params(colors=style.get("subtitle", "#aab8c2"), labelsize=8)
    ax.grid(color=style.get("grid", "#334b5d"), linestyle="--", linewidth=0.45, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_color(style.get("border", "#6f7f86"))

    for route in _routes(map_spec):
        ax.plot(
            [p[1] for p in route["points"]],
            [p[0] for p in route["points"]],
            color=route.get("color") or style.get("route", "#f2b134"),
            linewidth=float(style.get("route_width", 2.8)),
            linestyle="--" if "dashed" in route.get("style", "") else "-",
        )
    for item in _labels(map_spec):
        ax.scatter([item["lon"]], [item["lat"]], s=60, color=_marker_color(item, style), edgecolor=style.get("marker_edge", "#ffffff"))
        ax.text(item["lon"], item["lat"], " " + item["name"], color=style.get("label", "#f5f1e8"), fontsize=float(style.get("label_size", 10)), weight="bold")
    ax.text(
        0.5,
        0.965,
        "Mapa esquemático (cartopy no disponible)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        color=style.get("subtitle", "#aab8c2"),
        fontsize=8,
    )
    _finish(fig, ax, output_path, map_spec.get("title"), map_spec.get("subtitle"), style, dpi)


def generate_map(map_spec: dict[str, Any] | None, output_path: str | Path, maps_config: dict[str, Any]) -> MapResult:
    output_path = Path(output_path)
    spec = dict(map_spec or {})
    _, region = _region_extent(maps_config, spec)
    try:
        _draw_cartopy(spec, output_path, maps_config)
        return MapResult(path=output_path, renderer="cartopy", region=region)
    except Exception:
        try:
            _draw_fallback(spec, output_path, maps_config)
        except Exception as exc:
            raise MapGenerationError(f"No se pudo generar el mapa {output_path}: {exc}") from exc
        return MapResult(path=output_path, renderer="matplotlib_fallback", region=region)
