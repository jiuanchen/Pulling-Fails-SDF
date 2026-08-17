import torch
import numpy as np
import math
import yaml

def generate_transformed_grid(ref, rot, trans):
    # grid = torch.einsum('imn, ij -> mnj', ref, rot) #HW3
    grid = torch.einsum('jmn, ij -> mni', ref, rot) #HW3
    grid_trans = grid+trans.unsqueeze(0).unsqueeze(0)
    
    return grid_trans

def encode_position_func(input, levels, inc_input):
    result_list = [input] if inc_input else []
    for i in range(levels):
        temp = 2.0**i * input  # (..., C)
        result_list.append(torch.sin(temp))  # (..., C)
        result_list.append(torch.cos(temp))  # (..., C)

    result_list = torch.cat(result_list, dim=-1)  # (..., C*(2L+1)) The list has (2L+1) elements, with (..., C) shape each.
    return result_list  # (..., C*(2L+1))

def prepare_positional_encoding(
        keys, 
        pose_param_net, 
        poseLearn_Flag,
        pos_enc_levels, 
        pos_enc_inc_in, 
        pos_3d,
        grid_ref,
        center,
        scale,
        device
        ):
    
    pos_enc = []
    for idx, k in enumerate(keys):

        if(poseLearn_Flag):
            rot, trans = pose_param_net(k)
            grid = generate_transformed_grid(grid_ref, rot, trans)
        else:
            grid = pos_3d[idx]

        grid = ((grid - center) / scale).to(torch.float32).to(device)
        encoded = encode_position_func(grid, levels=pos_enc_levels, inc_input=pos_enc_inc_in)
        pos_enc.append(encoded)
    pos_enc = torch.stack(pos_enc, dim=0)

    # print(max_x, max_y, max_z)

    return pos_enc

def save_predictions(fig, ax_img, ax_pred, img, pred, save_path, frame_list):
    ax_pred.cla()
    ax_pred.imshow(pred.detach().squeeze().cpu().numpy(), cmap='gray')
    ax_pred.axis('off')

    ax_img.cla()
    ax_img.imshow(img, cmap='gray')
    ax_img.axis('off')
    fig.canvas.draw()
    image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    frame_list.append(image)



def update_yaml(filename, new_params):
    try:
        with open(filename, 'r') as file:
            existing_data = yaml.load(file, Loader=yaml.FullLoader) or {}
    except FileNotFoundError:
        existing_data = {}
    existing_data.update(new_params)

    with open(filename, 'w') as file:
        yaml.dump(existing_data, file, default_flow_style=False)





def cal_normalization_params(points, zoom = 1.0):

    center = np.mean(points, axis = 0)
    points_centered = points - center
    dists2 = np.sum(points_centered**2, axis=1)
    scale = np.sqrt(np.max(dists2)) / zoom         
    
    return center, scale



def get_params_from_yaml(yamlpath):

    with open(yamlpath, 'r') as file:
        params = yaml.load(file, Loader=yaml.FullLoader)
    
    # center = params['center']
    # scale = params['scale']

    return params


def get_normalization_points(points, center, scale):
    center = np.array(center, dtype=points.dtype)
    if isinstance(scale, np.ndarray) and scale.shape == ():
        scale = scale.item()
    normalized_points = (points - center) / scale
    return normalized_points


def eulerAnglesToRotationMatrix_torch(theta):
    """
    旋转矩阵生成，要求输入一个[theta1, theta2, theta3]的数据，都得是弧度制
    """
    zero = torch.zeros(1, dtype=torch.float32, device=theta.device)
    one = torch.ones(1, dtype=torch.float32, device=theta.device)
    x0 = torch.cat([ one,    zero,   zero])  # (3, 1)
    x1 = torch.cat([ zero,    torch.cos(theta[0:1]),   -torch.sin(theta[0:1])])  # (3, 1)
    x2 = torch.cat([ zero,    torch.sin(theta[0:1]),   torch.cos(theta[0:1])])  # (3, 1)
    x = torch.stack([x0, x1, x2], dim=0)  # (3, 3)
    
    y0 = torch.cat([ torch.cos(theta[1:2]),    zero,   torch.sin(theta[1:2])])  # (3, 1)
    y1 = torch.cat([ zero,    one,   zero])  # (3, 1)
    y2 = torch.cat([ -torch.sin(theta[1:2]),    zero,   torch.cos(theta[1:2])])  # (3, 1)
    y = torch.stack([y0, y1, y2], dim=0)  # (3, 3)
    
    z0 = torch.cat([ torch.cos(theta[2:3]),   -torch.sin(theta[2:3]),   zero])  # (3, 1)
    z1 = torch.cat([ torch.sin(theta[2:3]),   torch.cos(theta[2:3]),   zero])  # (3, 1)
    z2 = torch.cat([ zero,    zero,   one])  # (3, 1)
    z = torch.stack([z0, z1, z2], dim=0)  # (3, 3)
    
    R = torch.matmul(z, torch.matmul( y, x ))
    
    return R


def eulerAnglesToRotationMatrix(theta):
    R_x = np.array([[1,         0,                  0                   ],
                    [0,         math.cos(theta[0]), -math.sin(theta[0]) ],
                    [0,         math.sin(theta[0]), math.cos(theta[0])  ]
                    ])

    R_y = np.array([[math.cos(theta[1]),    0,      math.sin(theta[1])  ],
                    [0,                     1,      0                   ],
                    [-math.sin(theta[1]),   0,      math.cos(theta[1])  ]
                    ])

    R_z = np.array([[math.cos(theta[2]),    -math.sin(theta[2]),    0],
                    [math.sin(theta[2]),    math.cos(theta[2]),     0],
                    [0,                     0,                      1]
                    ])

    R = np.dot(R_z, np.dot( R_y, R_x ))
    return R