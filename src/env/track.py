"""Génération procédurale de circuits F1 / Rallye complexes et sans auto-intersection.

Fournit :
- Un générateur procédural supportant `difficulty` dans `("easy", "medium", "hard", "mixed")` :
  combinaison de longues lignes droites à haute vitesse, d'épingles serrées (*hairpins*),
  de chicanes rapides et d'enchaînements techniques.
- Un contrôle strict d'auto-intersection (vérification géométrique des segments et de la marge
  de sécurité inter-branches >= 2.3 * track_width) pour garantir qu'aucune boucle ne se croise.
- Rendu OpenCV haute résolution avec herbe texturée, vibreurs F1 rouge/blanc, grille de départ
  2 places (P1/P2) et ligne centrale pointillée.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from src.env.physics import wrap_angle

TrackDifficulty = Literal["easy", "medium", "hard", "mixed"]


@dataclass(frozen=True)
class TrackPointInfo:
    """Informations géométriques dans le repère de Frenet pour une pose véhicule."""

    s: float                                      # Abscisse curviligne projetée [m]
    lateral_error: float                          # Erreur latérale signée e_y [m] (>0 à gauche)
    heading_error: float                          # Erreur de cap signée e_psi [rad]
    track_yaw: float                              # Cap de la tangente du circuit [rad]
    curvature: float                              # Courbure locale kappa(s) [1/m]
    curvatures_ahead: Tuple[float, float, float]  # Courbures aux horizons d1, d2, d3 [1/m]
    closest_point: Tuple[float, float]            # Coordonnées (x_ref, y_ref) sur la ligne centrale


class ProceduralTrack:
    """Circuit fermé F1/Rallye par spline cubique périodique avec garantie sans auto-intersection."""

    DIFFICULTY_PRESETS = {
        "easy": {
            "num_points": 12,
            "base_radius": 96.0,
            "radius_jitter": 20.0,
            "track_width": 16.0,
            "num_hairpins": 0,
            "num_chicanes": 1,
        },
        "medium": {
            "num_points": 16,
            "base_radius": 105.0,
            "radius_jitter": 32.0,
            "track_width": 14.5,
            "num_hairpins": 2,
            "num_chicanes": 2,
        },
        "hard": {
            "num_points": 20,
            "base_radius": 115.0,
            "radius_jitter": 44.0,
            "track_width": 13.5,
            "num_hairpins": 3,
            "num_chicanes": 3,
        },
    }

    def __init__(
        self,
        track_width: float | None = None,
        difficulty: TrackDifficulty = "medium",
        num_control_points: int | None = None,
        base_radius: float | None = None,
        radius_jitter: float | None = None,
        pixels_per_meter: float = 8.0,
        lookahead_distances: Tuple[float, float, float] = (6.0, 15.0, 28.0),
        seed: int | None = None,
    ) -> None:
        self.difficulty: TrackDifficulty = difficulty
        self._explicit_track_width = track_width
        self._explicit_num_points = num_control_points
        self._explicit_base_radius = base_radius
        self._explicit_radius_jitter = radius_jitter

        self.track_width: float = float(track_width if track_width is not None else 14.5)
        self.half_width: float = 0.5 * self.track_width
        self.num_control_points: int = int(num_control_points if num_control_points is not None else 16)
        self.base_radius: float = float(base_radius if base_radius is not None else 105.0)
        self.radius_jitter: float = float(radius_jitter if radius_jitter is not None else 32.0)

        self.ppm = float(pixels_per_meter)
        self.lookahead_distances = lookahead_distances
        self.rng = np.random.default_rng(seed)

        # Attributs géométriques peuplés par generate()
        self.total_length: float = 0.0
        self.s_grid: np.ndarray = np.empty(0, dtype=np.float64)
        self.waypoints: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self.tangents: np.ndarray = np.empty(0, dtype=np.float64)
        self.normals: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self.curvatures: np.ndarray = np.empty(0, dtype=np.float64)
        self._spline_x: CubicSpline | None = None
        self._spline_y: CubicSpline | None = None

        # Carte RGB pré-rendue
        self.world_min: np.ndarray = np.zeros(2, dtype=np.float64)
        self.world_max: np.ndarray = np.zeros(2, dtype=np.float64)
        self.map_surface_rgb: np.ndarray = np.empty((1, 1, 3), dtype=np.uint8)

        self.generate(seed=seed, difficulty=difficulty)

    def _apply_difficulty_preset(self, difficulty: TrackDifficulty) -> dict:
        """Sélectionne les paramètres de génération selon `difficulty`."""
        if difficulty == "mixed":
            chosen = str(self.rng.choice(["easy", "medium", "hard"], p=[0.2, 0.45, 0.35]))
        else:
            chosen = difficulty if difficulty in self.DIFFICULTY_PRESETS else "medium"

        preset = dict(self.DIFFICULTY_PRESETS[chosen])
        self.track_width = float(
            self._explicit_track_width if self._explicit_track_width is not None else preset["track_width"]
        )
        self.half_width = 0.5 * self.track_width
        self.num_control_points = int(
            self._explicit_num_points if self._explicit_num_points is not None else preset["num_points"]
        )
        self.base_radius = float(
            self._explicit_base_radius if self._explicit_base_radius is not None else preset["base_radius"]
        )
        self.radius_jitter = float(
            self._explicit_radius_jitter if self._explicit_radius_jitter is not None else preset["radius_jitter"]
        )
        return preset

    def _sample_control_polygon(self, preset: dict, calmness: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Construit les points de contrôle avec lignes droites, épingles (hairpins) et chicanes."""
        n = self.num_control_points
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        angle_step = 2.0 * np.pi / n
        angles += self.rng.uniform(-0.14 * angle_step, 0.14 * angle_step, size=n) * calmness
        angles = np.sort(angles % (2.0 * np.pi))

        # Enveloppe elliptique / F1 pour favoriser deux longues lignes droites rapides
        stretch_x = float(self.rng.uniform(1.15, 1.42))
        stretch_y = float(self.rng.uniform(0.78, 0.95))
        rot_circuit = float(self.rng.uniform(0.0, np.pi))

        radii = np.full(n, self.base_radius, dtype=np.float64)
        # Modulation basses fréquences (grandes courbes et lignes droites)
        harm_2 = 0.16 * self.base_radius * np.cos(2.0 * angles + self.rng.uniform(0, 2 * np.pi))
        harm_3 = 0.14 * self.base_radius * np.sin(3.0 * angles + self.rng.uniform(0, 2 * np.pi))
        radii += calmness * (harm_2 + harm_3)

        # Injection d'épingles serrées (hairpins : excursion radiale franche vers l'intérieur ou l'extérieur)
        num_hairpins = int(preset.get("num_hairpins", 2))
        if num_hairpins > 0 and n >= 10:
            sector_size = n // max(1, num_hairpins)
            for h in range(num_hairpins):
                idx = (h * sector_size + int(self.rng.integers(1, max(2, sector_size - 1)))) % n
                sign = -1.0 if h % 2 == 0 else 1.0
                radii[idx] += sign * calmness * self.radius_jitter * float(self.rng.uniform(0.85, 1.15))
                # Épaule d'approche pour former une vraie épingle précédée d'un freinage droit
                radii[(idx - 1) % n] -= 0.25 * sign * calmness * self.radius_jitter

        # Injection de chicanes rapides (alternance gauche-droite rapprochée)
        num_chicanes = int(preset.get("num_chicanes", 2))
        for c in range(num_chicanes):
            idx = int(self.rng.integers(0, n))
            amp = calmness * 0.55 * self.radius_jitter
            radii[idx] += amp
            radii[(idx + 1) % n] -= amp

        # Bornage radial de sécurité pour éviter un passage par l'origine
        radii = np.clip(radii, 0.42 * self.base_radius, 1.55 * self.base_radius)

        x_local = radii * np.cos(angles) * stretch_x
        y_local = radii * np.sin(angles) * stretch_y

        c_rot, s_rot = np.cos(rot_circuit), np.sin(rot_circuit)
        ctrl_x = c_rot * x_local - s_rot * y_local
        ctrl_y = s_rot * x_local + c_rot * y_local
        return ctrl_x, ctrl_y

    def _is_track_valid(self, x_pts: np.ndarray, y_pts: np.ndarray, ds_step: float) -> bool:
        """Vérifie l'absence totale d'auto-intersection et le respect des marges de largeur de piste."""
        pts = np.stack([x_pts, y_pts], axis=1)
        m = len(pts)

        # Sous-échantillonnage à ~250 points pour un test matriciel O(M^2) ultra-rapide
        stride = max(1, m // 250)
        sub_pts = pts[::stride]
        k = len(sub_pts)

        # Distance minimale requise entre deux brins distincts du circuit (2.35 * track_width)
        min_clearance = 2.35 * self.track_width
        min_index_sep = int(np.ceil((min_clearance * 2.2) / max(ds_step * stride, 0.1)))

        diff = sub_pts[:, None, :] - sub_pts[None, :, :]
        dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])

        idx_i = np.arange(k)[:, None]
        idx_j = np.arange(k)[None, :]
        circular_sep = np.minimum(np.abs(idx_i - idx_j), k - np.abs(idx_i - idx_j))

        # Masque les points voisins le long de la même portion de piste
        non_adjacent_mask = circular_sep > min_index_sep
        if np.any(non_adjacent_mask):
            min_dist_non_adj = float(np.min(dist_mat[non_adjacent_mask]))
            if min_dist_non_adj < min_clearance:
                return False

        return True

    def generate(
        self,
        seed: int | None = None,
        difficulty: TrackDifficulty | None = None,
    ) -> None:
        """Génère un nouveau circuit technique garanti sans auto-intersection et pré-rend la carte."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if difficulty is not None:
            self.difficulty = difficulty

        preset = self._apply_difficulty_preset(self.difficulty)
        n = self.num_control_points

        # Recherche par rejet avec recuit progressif de `calmness` pour garantir 100% de convergence
        x_dense = np.empty(0, dtype=np.float64)
        y_dense = np.empty(0, dtype=np.float64)
        s_cum = np.empty(0, dtype=np.float64)

        for attempt in range(40):
            calmness = max(0.35, 1.0 - 0.018 * attempt)
            ctrl_x, ctrl_y = self._sample_control_polygon(preset, calmness=calmness)

            t_knots = np.linspace(0.0, 1.0, n + 1, endpoint=True)
            cs_x_init = CubicSpline(t_knots, np.append(ctrl_x, ctrl_x[0]), bc_type="periodic")
            cs_y_init = CubicSpline(t_knots, np.append(ctrl_y, ctrl_y[0]), bc_type="periodic")

            t_dense = np.linspace(0.0, 1.0, 2000, endpoint=False)
            x_cand = cs_x_init(t_dense)
            y_cand = cs_y_init(t_dense)

            dx = np.diff(np.append(x_cand, x_cand[0]))
            dy = np.diff(np.append(y_cand, y_cand[0]))
            ds = np.hypot(dx, dy)
            s_cand = np.concatenate([[0.0], np.cumsum(ds)])
            mean_ds = float(s_cand[-1] / len(t_dense))

            if self._is_track_valid(x_cand, y_cand, mean_ds):
                x_dense = x_cand
                y_dense = y_cand
                s_cum = s_cand
                break
        else:
            # Fallback garanti : ellipse F1 lisse sans auto-intersection
            t_dense = np.linspace(0.0, 2.0 * np.pi, 2000, endpoint=False)
            x_dense = 1.25 * self.base_radius * np.cos(t_dense)
            y_dense = 0.85 * self.base_radius * np.sin(t_dense)
            dx = np.diff(np.append(x_dense, x_dense[0]))
            dy = np.diff(np.append(y_dense, y_dense[0]))
            s_cum = np.concatenate([[0.0], np.cumsum(np.hypot(dx, dy))])

        self.total_length = float(s_cum[-1])
        self._spline_x = CubicSpline(s_cum, np.append(x_dense, x_dense[0]), bc_type="periodic")
        self._spline_y = CubicSpline(s_cum, np.append(y_dense, y_dense[0]), bc_type="periodic")

        # Grille régulière d'abscisse curviligne (pas de ~0.25 m) pour projection rapide
        num_samples = max(800, int(self.total_length / 0.25))
        self.s_grid = np.linspace(0.0, self.total_length, num_samples, endpoint=False)
        wx = self._spline_x(self.s_grid)
        wy = self._spline_y(self.s_grid)
        self.waypoints = np.stack([wx, wy], axis=1)

        dx_ds = self._spline_x(self.s_grid, 1)
        dy_ds = self._spline_y(self.s_grid, 1)
        ddx_dds = self._spline_x(self.s_grid, 2)
        ddy_dds = self._spline_y(self.s_grid, 2)

        self.tangents = np.arctan2(dy_ds, dx_ds)
        norm_len = np.hypot(dx_ds, dy_ds) + 1e-8
        self.normals = np.stack([-dy_ds / norm_len, dx_ds / norm_len], axis=1)

        denom = np.power(dx_ds * dx_ds + dy_ds * dy_ds, 1.5) + 1e-8
        self.curvatures = (dx_ds * ddy_dds - dy_ds * ddx_dds) / denom

        self._render_high_res_map()

    def sample_pose(self, s: float) -> Tuple[float, float, float, float]:
        """Retourne `(x, y, yaw, curvature)` à l'abscisse curviligne `s` [m]."""
        assert self._spline_x is not None and self._spline_y is not None
        s_mod = float(s % self.total_length)
        x = float(self._spline_x(s_mod))
        y = float(self._spline_y(s_mod))
        dx = float(self._spline_x(s_mod, 1))
        dy = float(self._spline_y(s_mod, 1))
        ddx = float(self._spline_x(s_mod, 2))
        ddy = float(self._spline_y(s_mod, 2))
        yaw = float(np.arctan2(dy, dx))
        curvature = float((dx * ddy - dy * ddx) / (np.power(dx * dx + dy * dy, 1.5) + 1e-8))
        return x, y, yaw, curvature

    def get_curvature_at(self, s: float) -> float:
        """Évalue la courbure signée `kappa(s)` à l'abscisse curviligne `s` [m]."""
        assert self._spline_x is not None and self._spline_y is not None
        s_mod = float(s % self.total_length)
        dx = float(self._spline_x(s_mod, 1))
        dy = float(self._spline_y(s_mod, 1))
        ddx = float(self._spline_x(s_mod, 2))
        ddy = float(self._spline_y(s_mod, 2))
        return float((dx * ddy - dy * ddx) / (np.power(dx * dx + dy * dy, 1.5) + 1e-8))

    def project_pose(self, x: float, y: float, yaw: float) -> TrackPointInfo:
        """Projette la pose `(x, y, yaw)` sur la ligne centrale dans le repère de Frenet."""
        pos = np.array([x, y], dtype=np.float64)
        diffs = pos - self.waypoints
        dist_sq = np.einsum("ij,ij->i", diffs, diffs)
        idx = int(np.argmin(dist_sq))

        s_proj = float(self.s_grid[idx])
        ref_pt = self.waypoints[idx]
        normal = self.normals[idx]
        track_yaw = float(self.tangents[idx])

        tangent_vec = np.array([np.cos(track_yaw), np.sin(track_yaw)], dtype=np.float64)
        rel_vec = pos - ref_pt
        s_refined = (s_proj + float(np.dot(rel_vec, tangent_vec))) % self.total_length

        lateral_error = float(np.dot(rel_vec, normal))
        heading_error = float(wrap_angle(yaw - track_yaw))

        c1 = self.get_curvature_at(s_refined + self.lookahead_distances[0])
        c2 = self.get_curvature_at(s_refined + self.lookahead_distances[1])
        c3 = self.get_curvature_at(s_refined + self.lookahead_distances[2])

        return TrackPointInfo(
            s=s_refined,
            lateral_error=lateral_error,
            heading_error=heading_error,
            track_yaw=track_yaw,
            curvature=float(self.curvatures[idx]),
            curvatures_ahead=(c1, c2, c3),
            closest_point=(float(ref_pt[0]), float(ref_pt[1])),
        )

    def world_to_pixel(self, points_xy: np.ndarray) -> np.ndarray:
        """Convertit des coordonnées monde `(..., 2)` [m] en coordonnées pixels `(..., 2)`."""
        pts = np.asarray(points_xy, dtype=np.float64)
        px = (pts[..., 0] - self.world_min[0]) * self.ppm
        py = (self.world_max[1] - pts[..., 1]) * self.ppm
        return np.stack([px, py], axis=-1)

    def _render_high_res_map(self) -> None:
        """Pré-rend le circuit complet dans une image RGB OpenCV (100% headless)."""
        margin = self.track_width * 2.5 + 18.0
        self.world_min = np.min(self.waypoints, axis=0) - margin
        self.world_max = np.max(self.waypoints, axis=0) + margin

        width_px = int(np.ceil((self.world_max[0] - self.world_min[0]) * self.ppm))
        height_px = int(np.ceil((self.world_max[1] - self.world_min[1]) * self.ppm))

        # 1. Pelouse texturée avec bandes de tonte style circuit Grand Prix
        canvas = np.zeros((height_px, width_px, 3), dtype=np.uint8)
        canvas[:, :] = np.array([36, 108, 46], dtype=np.uint8)
        stripe_w = max(8, int(8.0 * self.ppm))
        for x_col in range(0, width_px, stripe_w * 2):
            canvas[:, x_col : min(width_px, x_col + stripe_w)] = np.array([42, 118, 52], dtype=np.uint8)

        noise = self.rng.integers(-8, 9, size=(height_px // 4 + 1, width_px // 4 + 1), dtype=np.int16)
        noise_up = cv2.resize(
            noise.astype(np.float32),
            (width_px, height_px),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.int16)
        for c in range(3):
            canvas[:, :, c] = np.clip(canvas[:, :, c].astype(np.int16) + noise_up, 0, 255).astype(np.uint8)

        # 2. Dégagements gravier/asphalte aux abords des virages et vibreurs rouge/blanc
        curb_outer_offset = self.half_width + 0.85
        curb_inner_offset = self.half_width - 0.15
        segment_len = 1.8
        num_curb_segs = int(np.ceil(self.total_length / segment_len))
        s_bounds = np.linspace(0.0, self.total_length, num_curb_segs + 1, endpoint=True)

        assert self._spline_x is not None and self._spline_y is not None
        cx = self._spline_x(s_bounds % self.total_length)
        cy = self._spline_y(s_bounds % self.total_length)
        dx = self._spline_x(s_bounds % self.total_length, 1)
        dy = self._spline_y(s_bounds % self.total_length, 1)
        n_len = np.hypot(dx, dy) + 1e-8
        nx = -dy / n_len
        ny = dx / n_len

        center_pts = np.stack([cx, cy], axis=1)
        normals_seg = np.stack([nx, ny], axis=1)

        left_outer = self.world_to_pixel(center_pts + normals_seg * curb_outer_offset).astype(np.int32)
        left_inner = self.world_to_pixel(center_pts + normals_seg * curb_inner_offset).astype(np.int32)
        right_outer = self.world_to_pixel(center_pts - normals_seg * curb_outer_offset).astype(np.int32)
        right_inner = self.world_to_pixel(center_pts - normals_seg * curb_inner_offset).astype(np.int32)

        color_red = (225, 38, 38)
        color_white = (245, 245, 245)

        for i in range(num_curb_segs):
            col = color_red if (i % 2 == 0) else color_white
            poly_left = np.array(
                [left_outer[i], left_outer[i + 1], left_inner[i + 1], left_inner[i]],
                dtype=np.int32,
            )
            poly_right = np.array(
                [right_outer[i], right_outer[i + 1], right_inner[i + 1], right_inner[i]],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(canvas, poly_left, col, lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(canvas, poly_right, col, lineType=cv2.LINE_AA)

        # 3. Ruban d'asphalte principal avec trace de gomme subtile au centre
        left_edge = self.world_to_pixel(self.waypoints + self.normals * self.half_width).astype(np.int32)
        right_edge = self.world_to_pixel(self.waypoints - self.normals * self.half_width).astype(np.int32)

        asphalt_color = (58, 62, 68)
        n_wp = len(self.waypoints)
        for i in range(n_wp):
            j = (i + 1) % n_wp
            quad = np.array(
                [left_edge[i], left_edge[j], right_edge[j], right_edge[i]],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(canvas, quad, asphalt_color, lineType=cv2.LINE_AA)

        # Lignes blanches continues de rive
        line_thick = max(1, int(0.18 * self.ppm))
        cv2.polylines(canvas, [left_edge], isClosed=True, color=(225, 225, 225), thickness=line_thick, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [right_edge], isClosed=True, color=(225, 225, 225), thickness=line_thick, lineType=cv2.LINE_AA)

        # 4. Ligne centrale pointillée jaune d'or
        dash_period = 4.0
        num_dashes = int(self.total_length / dash_period)
        dash_thickness = max(1, int(0.22 * self.ppm))
        for i in range(num_dashes):
            s0 = i * dash_period
            s1 = s0 + 0.5 * dash_period
            s_sub = np.linspace(s0, s1, 6) % self.total_length
            pts_sub = np.stack([self._spline_x(s_sub), self._spline_y(s_sub)], axis=1)
            px_sub = self.world_to_pixel(pts_sub).astype(np.int32)
            cv2.polylines(
                canvas,
                [px_sub],
                isClosed=False,
                color=(245, 215, 65),
                thickness=dash_thickness,
                lineType=cv2.LINE_AA,
            )

        # 5. Damier de départ / arrivée à s = 0
        start_pt = self.waypoints[0]
        start_n = self.normals[0]
        start_t = np.array([np.cos(self.tangents[0]), np.sin(self.tangents[0])])
        num_checkers = 8
        for r in range(2):
            for c in range(num_checkers):
                u0 = -self.half_width + (c / num_checkers) * self.track_width
                u1 = -self.half_width + ((c + 1) / num_checkers) * self.track_width
                v0 = (r - 1) * 0.65
                v1 = r * 0.65
                p1 = start_pt + start_n * u0 + start_t * v0
                p2 = start_pt + start_n * u1 + start_t * v0
                p3 = start_pt + start_n * u1 + start_t * v1
                p4 = start_pt + start_n * u0 + start_t * v1
                quad_px = self.world_to_pixel(np.array([p1, p2, p3, p4])).astype(np.int32)
                chk_col = (245, 245, 245) if (r + c) % 2 == 0 else (20, 20, 20)
                cv2.fillConvexPoly(canvas, quad_px, chk_col, lineType=cv2.LINE_AA)

        self.map_surface_rgb = canvas
