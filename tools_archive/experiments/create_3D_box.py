#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
生成带槽长方体（体素布尔减运算版，支持“指定在哪个面开槽”）

核心点：
- “切面位置”仍然用 x=cx / y=cy / z=cz 来描述
- 但每一刀必须显式指定：从哪些“具体表面”(xmin/xmax/ymin/ymax/zmin/zmax)往里切 slot_depth
  例如：在 x=0 处，只在顶面 zmax 开槽 -> Cut(pos=0.0, faces=("zmax",))

说明：
- cuts_perp_x：切面垂直 X（即 x=pos 的薄片），可从 (ymin,ymax,zmin,zmax) 这些面切入
- cuts_perp_y：切面垂直 Y（即 y=pos 的薄片），可从 (xmin,xmax,zmin,zmax) 这些面切入
- cuts_perp_z：切面垂直 Z（即 z=pos 的薄片），可从 (xmin,xmax,ymin,ymax) 这些面切入
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Literal, Dict


Face = Literal["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]


@dataclass(frozen=True)
class Cut:
    pos: float
    faces: Tuple[Face, ...]


@dataclass
class Config:
    # 长方体范围 (x_min, x_max, y_min, y_max, z_min, z_max)
    bounds: tuple = (-1.0, 1.0, -1.0, 1.0, -0.5, 0.5)

    # 槽参数
    slot_width: float = 0.15
    slot_depth: float = 0.4  # 从指定表面向内切多深

    # 切槽：每刀 = Cut(pos, faces)
    cuts_perp_x: List[Cut] = field(default_factory=list)
    cuts_perp_y: List[Cut] = field(default_factory=list)
    cuts_perp_z: List[Cut] = field(default_factory=list)

    # 网格分辨率 (nx, ny, nz)
    resolution: tuple = (100, 100, 50)


class VoxelMeshGenerator:
    def __init__(self, config: Config):
        self.cfg = config
        self.xmin, self.xmax, self.ymin, self.ymax, self.zmin, self.zmax = self.cfg.bounds
        self.nx, self.ny, self.nz = self.cfg.resolution

        if not (self.xmax > self.xmin and self.ymax > self.ymin and self.zmax > self.zmin):
            raise ValueError(f"bounds 非法：{self.cfg.bounds}")
        if self.nx <= 0 or self.ny <= 0 or self.nz <= 0:
            raise ValueError(f"resolution 非法：{self.cfg.resolution}")
        if self.cfg.slot_width <= 0:
            raise ValueError("slot_width 必须 > 0")
        if self.cfg.slot_depth < 0:
            raise ValueError("slot_depth 必须 >= 0")

        # 体素步长（每个 voxel 的尺寸）
        self.dx = (self.xmax - self.xmin) / self.nx
        self.dy = (self.ymax - self.ymin) / self.ny
        self.dz = (self.zmax - self.zmin) / self.nz

        self._validate_cuts()

    def _validate_cuts(self):
        allowed_x = {"ymin", "ymax", "zmin", "zmax"}
        allowed_y = {"xmin", "xmax", "zmin", "zmax"}
        allowed_z = {"xmin", "xmax", "ymin", "ymax"}

        def check(axis_name: str, cuts: List[Cut], allowed: set):
            for c in cuts:
                if not c.faces:
                    raise ValueError(f"{axis_name} 的 Cut.faces 不能为空：{c}")
                bad = set(c.faces) - allowed
                if bad:
                    raise ValueError(
                        f"{axis_name} 的 faces 不允许包含 {sorted(bad)}，"
                        f"只允许 {sorted(allowed)}。收到：{c}"
                    )

        check("cuts_perp_x", self.cfg.cuts_perp_x, allowed_x)
        check("cuts_perp_y", self.cfg.cuts_perp_y, allowed_y)
        check("cuts_perp_z", self.cfg.cuts_perp_z, allowed_z)

    def generate(self):
        """
        生成 inside_grid(bool) 并提取表面网格
        """
        print(f"Initializing grid {self.nx}x{self.ny}x{self.nz} ...")

        # voxel center 坐标
        x_range = np.linspace(self.xmin + self.dx / 2, self.xmax - self.dx / 2, self.nx)
        y_range = np.linspace(self.ymin + self.dy / 2, self.ymax - self.dy / 2, self.ny)
        z_range = np.linspace(self.zmin + self.dz / 2, self.zmax - self.dz / 2, self.nz)

        xv, yv, zv = np.meshgrid(x_range, y_range, z_range, indexing="ij")

        # 到“具体某个面”的距离（点都在盒子内部，所以这些是非负距离）
        dist_face: Dict[str, np.ndarray] = {
            "xmin": xv - self.xmin,
            "xmax": self.xmax - xv,
            "ymin": yv - self.ymin,
            "ymax": self.ymax - yv,
            "zmin": zv - self.zmin,
            "zmax": self.zmax - zv,
        }

        removed_mask = np.zeros((self.nx, self.ny, self.nz), dtype=bool)

        half_w = self.cfg.slot_width / 2.0
        depth = self.cfg.slot_depth

        def mask_from_faces(faces: Tuple[Face, ...]) -> np.ndarray:
            """哪些点处于“靠近指定面(depth以内)”"""
            if depth <= 0:
                return np.zeros_like(removed_mask)
            m = np.zeros_like(removed_mask)
            for fc in faces:
                m |= (dist_face[fc] < depth)
            return m

        # --- X 切槽：x=pos 的薄片，只在指定 faces 上开槽 ---
        for cut in self.cfg.cuts_perp_x:
            in_plane = (np.abs(xv - cut.pos) < half_w)
            face_m = mask_from_faces(cut.faces)
            removed_mask |= (in_plane & face_m)

        # --- Y 切槽：y=pos ---
        for cut in self.cfg.cuts_perp_y:
            in_plane = (np.abs(yv - cut.pos) < half_w)
            face_m = mask_from_faces(cut.faces)
            removed_mask |= (in_plane & face_m)

        # --- Z 切槽：z=pos ---
        for cut in self.cfg.cuts_perp_z:
            in_plane = (np.abs(zv - cut.pos) < half_w)
            face_m = mask_from_faces(cut.faces)
            removed_mask |= (in_plane & face_m)

        inside = ~removed_mask
        return self._extract_mesh(inside)

    def _extract_mesh(self, inside_grid: np.ndarray):
        """体素表面提取（6邻域检查）"""
        print("Extracting surface mesh...")
        vertices = []
        vert_dict = {}
        faces = []

        def get_vert_idx(ix: int, iy: int, iz: int) -> int:
            key = (ix, iy, iz)
            if key in vert_dict:
                return vert_dict[key]
            idx = len(vertices)
            vx = self.xmin + ix * self.dx
            vy = self.ymin + iy * self.dy
            vz = self.zmin + iz * self.dz
            vertices.append((vx, vy, vz))
            vert_dict[key] = idx
            return idx

        padded = np.pad(inside_grid, 1, mode="constant", constant_values=0)
        nx, ny, nz = self.nx, self.ny, self.nz

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if not inside_grid[i, j, k]:
                        continue

                    # +X
                    if not padded[i + 2, j + 1, k + 1]:
                        v0 = get_vert_idx(i + 1, j, k)
                        v1 = get_vert_idx(i + 1, j + 1, k)
                        v2 = get_vert_idx(i + 1, j + 1, k + 1)
                        v3 = get_vert_idx(i + 1, j, k + 1)
                        faces.extend([(v0, v1, v2), (v0, v2, v3)])
                    # -X
                    if not padded[i, j + 1, k + 1]:
                        v0 = get_vert_idx(i, j, k)
                        v1 = get_vert_idx(i, j, k + 1)
                        v2 = get_vert_idx(i, j + 1, k + 1)
                        v3 = get_vert_idx(i, j + 1, k)
                        faces.extend([(v0, v1, v2), (v0, v2, v3)])

                    # +Y
                    if not padded[i + 1, j + 2, k + 1]:
                        v0 = get_vert_idx(i, j + 1, k)
                        v1 = get_vert_idx(i, j + 1, k + 1)
                        v2 = get_vert_idx(i + 1, j + 1, k + 1)
                        v3 = get_vert_idx(i + 1, j + 1, k)
                        faces.extend([(v0, v1, v2), (v0, v2, v3)])
                    # -Y
                    if not padded[i + 1, j, k + 1]:
                        v0 = get_vert_idx(i, j, k)
                        v1 = get_vert_idx(i + 1, j, k)
                        v2 = get_vert_idx(i + 1, j, k + 1)
                        v3 = get_vert_idx(i, j, k + 1)
                        faces.extend([(v0, v1, v2), (v0, v2, v3)])

                    # +Z
                    if not padded[i + 1, j + 1, k + 2]:
                        v0 = get_vert_idx(i, j, k + 1)
                        v1 = get_vert_idx(i + 1, j, k + 1)
                        v2 = get_vert_idx(i + 1, j + 1, k + 1)
                        v3 = get_vert_idx(i, j + 1, k + 1)
                        faces.extend([(v0, v1, v2), (v0, v2, v3)])
                    # -Z
                    if not padded[i + 1, j + 1, k]:
                        v0 = get_vert_idx(i, j, k)
                        v1 = get_vert_idx(i, j + 1, k)
                        v2 = get_vert_idx(i + 1, j + 1, k)
                        v3 = get_vert_idx(i + 1, j, k)
                        faces.extend([(v0, v1, v2), (v0, v2, v3)])

        return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)

    @staticmethod
    def save_ply(filename: str, vertices: np.ndarray, faces: np.ndarray):
        print(f"Saving {len(vertices)} vertices and {len(faces)} faces to {filename} ...")
        with open(filename, "w", encoding="utf-8") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(vertices)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")
            for v in vertices:
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for tri in faces:
                f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")
        print("Done.")


if __name__ == "__main__":
    # 示例：你要的“在 x=0 处切，但只在某个面开槽”
    # 这里演示：在 x=0 的切面，只在顶面 zmax 开槽（不会在 y 两侧、zmin 底面出现槽）
    my_config = Config(
        bounds=(-1.0, 1.0, -0.8, 0.8, -0.8, 0.8),
        slot_width=0.10,
        slot_depth=0.80,

        # 关键：faces 决定“在哪个面开槽”
        cuts_perp_x=[
            Cut(pos=0.0, faces=("zmax",)),  # 顶面开槽
            # Cut(pos=0.5, faces=("zmax",)),
            # Cut(pos=-0.5, faces=("zmax",)),
        ],
        cuts_perp_y=[],
        cuts_perp_z=[],

        resolution=(100, 100, 50),
    )

    gen = VoxelMeshGenerator(my_config)
    verts, tris = gen.generate()
    gen.save_ply("solidworks_style_cut.ply", verts, tris)
