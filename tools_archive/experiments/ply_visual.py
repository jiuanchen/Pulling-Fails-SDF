import trimesh
import numpy as np
import os

# 1. 加载 ply 文件
mesh_path = "../external_data/medshapenet/stldownload/tumoredkidney/tumoredkidney/000116_tumoredKidney.stl"
mesh = trimesh.load(mesh_path)

# 创建输出目录
output_dir = "split_meshes"
os.makedirs(output_dir, exist_ok=True)

def enhance_mesh_visibility(mesh_obj):

    enhanced_mesh = mesh_obj.copy()
    enhanced_mesh.invert()
    vertex_colors = np.zeros(len(enhanced_mesh.vertices), dtype=[('red', np.uint8), 
                                                               ('green', np.uint8), 
                                                               ('blue', np.uint8), 
                                                               ('alpha', np.uint8)])
    
    min_x = enhanced_mesh.vertices[:, 0].min()
    max_x = enhanced_mesh.vertices[:, 0].max()
    normalized_x = (enhanced_mesh.vertices[:, 0] - min_x) / (max_x - min_x)
    
    vertex_colors['red'] = (normalized_x * 255).astype(np.uint8)
    # 蓝色分量：从255到0
    vertex_colors['blue'] = ((1 - normalized_x) * 255).astype(np.uint8)
    # 绿色分量：固定值
    vertex_colors['green'] = np.zeros_like(vertex_colors['red'])
    # 完全不透明
    vertex_colors['alpha'] = np.full_like(vertex_colors['red'], 255)
    
    enhanced_mesh.visual.vertex_colors = vertex_colors
    
    return enhanced_mesh

def split_mesh_along_axis(axis_index, mesh_obj):
    """
    沿指定轴切割网格并返回两个子网格
    :param axis_index: 0=X, 1=Y, 2=Z
    :param mesh_obj: 原始网格对象
    :return: (left_mesh, right_mesh)
    """
    # 获取轴坐标
    axis_coords = mesh_obj.vertices[:, axis_index]
    median_val = np.median(axis_coords)
    
    # 创建掩码
    mask = axis_coords < median_val
    
    # 分割面
    left_faces = []
    right_faces = []
    for face in mesh_obj.faces:
        if np.all(mask[face]):
            left_faces.append(face)
        elif np.all(~mask[face]):
            right_faces.append(face)
    
    # 创建子网格
    left_mesh = trimesh.Trimesh(
        vertices=mesh_obj.vertices.copy(),
        faces=left_faces,
        process=False
    )
    
    right_mesh = trimesh.Trimesh(
        vertices=mesh_obj.vertices.copy(),
        faces=right_faces,
        process=False
    )
    
    # 增强网格可见性
    left_mesh = enhance_mesh_visibility(left_mesh)
    right_mesh = enhance_mesh_visibility(right_mesh)
    
    return left_mesh, right_mesh

# 2. 沿X轴切割
x_left, x_right = split_mesh_along_axis(0, mesh)

# 3. 沿Y轴切割
y_left, y_right = split_mesh_along_axis(1, mesh)

# 4. 沿Z轴切割
z_left, z_right = split_mesh_along_axis(2, mesh)

# 5. 导出所有六个部分
export_format = "ply"  # PLY格式支持顶点颜色

# X轴部分
x_left.export(os.path.join(output_dir, f"x_left.{export_format}"))
x_right.export(os.path.join(output_dir, f"x_right.{export_format}"))

# Y轴部分
y_left.export(os.path.join(output_dir, f"y_left.{export_format}"))
y_right.export(os.path.join(output_dir, f"y_right.{export_format}"))

# Z轴部分
z_left.export(os.path.join(output_dir, f"z_left.{export_format}"))
z_right.export(os.path.join(output_dir, f"z_right.{export_format}"))

print(f"所有六个增强版网格已导出到 {output_dir} 目录")
print("在MeshLab中查看时，请确保启用以下设置：")
print("- 启用 'BackFace Culling' 以查看内部结构")
print("- 启用 'Vertex Color' 以查看颜色渐变")