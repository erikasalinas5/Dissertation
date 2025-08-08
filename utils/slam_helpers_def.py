import torch
import torch.nn.functional as F
from utils.slam_external import build_rotation


def l1_loss_v1(x, y):
    return torch.abs((x - y)).mean()


def l1_loss_v2(x, y):
    return (torch.abs(x - y).sum(-1)).mean()


def weighted_l2_loss_v1(x, y, w):
    return torch.sqrt(((x - y) ** 2) * w + 1e-20).mean()


def weighted_l2_loss_v2(x, y, w):
    return torch.sqrt(((x - y) ** 2).sum(-1) * w + 1e-20).mean()


def quat_mult(q1, q2):
    w1, x1, y1, z1 = q1.T
    w2, x2, y2, z2 = q2.T
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack([w, x, y, z]).T


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """
    Returns torch.sqrt(torch.max(0, x))
    but with a zero subgradient where x is 0.
    Source: https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/transforms/rotation_conversions.html#matrix_to_quaternion
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to quaternions.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    Source: https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/transforms/rotation_conversions.html#matrix_to_quaternion
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    # we produce the desired quaternion multiplied by each of r, i, j, k
    quat_by_rijk = torch.stack(
        [
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    # We floor here at 0.1 but the exact level is not important; if q_abs is small,
    # the candidate won't be picked.
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))

    # if not for numerical problems, quat_candidates[i] should be same (up to a sign),
    # forall i; we pick the best-conditioned one (with the largest denominator)

    return quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))


# def params2rendervar(params):
#     rendervar = {
#         'means3D': params['means3D'],
#         'colors_precomp': params['rgb_colors'],
#         'rotations': F.normalize(params['unnorm_rotations']),
#         'opacities': torch.sigmoid(params['logit_opacities']),
#         'scales': torch.exp(torch.tile(params['log_scales'], (1, 3))),
#         'means2D': torch.zeros_like(params['means3D'], requires_grad=True, device="cuda") + 0
#     }
#     return rendervar


def transformed_params2rendervar(params, transformed_pts):
    rendervar = {
        'means3D': transformed_pts,
        'rotations': F.normalize(params['unnorm_rotations']),
        'opacities': torch.sigmoid(params['logit_opacities']),
        # 'scales': torch.exp(torch.tile(params['log_scales'], (1, 3))),
        'means2D': torch.zeros_like(params['means3D'], requires_grad=True, device="cuda") + 0
    }
    if params['log_scales'].shape[1] == 1:
        rendervar['colors_precomp'] = params['rgb_colors']
        rendervar['scales'] = torch.exp(torch.tile(params['log_scales'], (1, 3)))
    else:
        rendervar['shs'] = torch.cat((params['rgb_colors'].reshape(params['rgb_colors'].shape[0], 3, -1).transpose(1, 2), params['feature_rest'].reshape(params['rgb_colors'].shape[0], 3, -1).transpose(1, 2)), dim=1)
        rendervar['scales'] = torch.exp(params['log_scales'])
    return rendervar


# def project_points(points_3d, intrinsics):
#     """
#     Function to project 3D points to image plane.
#     params:
#     points_3d: [num_gaussians, 3]
#     intrinsics: [3, 3]
#     out: [num_gaussians, 2]
#     """
#     points_2d = torch.matmul(intrinsics, points_3d.transpose(0, 1))
#     points_2d = points_2d.transpose(0, 1)
#     points_2d = points_2d / points_2d[:, 2:]
#     points_2d = points_2d[:, :2]
#     return points_2d

# def params2silhouette(params):
#     sil_color = torch.zeros_like(params['rgb_colors'])
#     sil_color[:, 0] = 1.0
#     rendervar = {
#         'means3D': params['means3D'],
#         'colors_precomp': sil_color,
#         'rotations': F.normalize(params['unnorm_rotations']),
#         'opacities': torch.sigmoid(params['logit_opacities']),
#         'scales': torch.exp(torch.tile(params['log_scales'], (1, 3))),
#         'means2D': torch.zeros_like(params['means3D'], requires_grad=True, device="cuda") + 0
#     }
#     return rendervar


# def transformed_params2silhouette(params, transformed_pts):
#     sil_color = torch.zeros_like(params['rgb_colors'])
#     sil_color[:, 0] = 1.0
#     rendervar = {
#         'means3D': transformed_pts,
#         'colors_precomp': sil_color,
#         'rotations': F.normalize(params['unnorm_rotations']),
#         'opacities': torch.sigmoid(params['logit_opacities']),
#         'scales': torch.exp(torch.tile(params['log_scales'], (1, 3))),
#         'means2D': torch.zeros_like(params['means3D'], requires_grad=True, device="cuda") + 0
#     }
#     return rendervar


def get_depth_and_silhouette(pts_3D, w2c):
    """
    Function to compute depth and silhouette for each gaussian.
    These are evaluated at gaussian center.
    """
    # Depth of each gaussian center in camera frame
    pts4 = torch.cat((pts_3D, torch.ones_like(pts_3D[:, :1])), dim=-1)
    pts_in_cam = (w2c @ pts4.transpose(0, 1)).transpose(0, 1)
    depth_z = pts_in_cam[:, 2].unsqueeze(-1) # [num_gaussians, 1]
    depth_z_sq = torch.square(depth_z) # [num_gaussians, 1]

    # Depth and Silhouette
    depth_silhouette = torch.zeros((pts_3D.shape[0], 3)).cuda().float()
    depth_silhouette[:, 0] = depth_z.squeeze(-1)
    depth_silhouette[:, 1] = 1.0
    depth_silhouette[:, 2] = depth_z_sq.squeeze(-1)
    
    return depth_silhouette


# def params2depthplussilhouette(params, w2c):
#     rendervar = {
#         'means3D': params['means3D'],
#         'colors_precomp': get_depth_and_silhouette(params['means3D'], w2c),
#         'rotations': F.normalize(params['unnorm_rotations']),
#         'opacities': torch.sigmoid(params['logit_opacities']),
#         'scales': torch.exp(torch.tile(params['log_scales'], (1, 3))),
#         'means2D': torch.zeros_like(params['means3D'], requires_grad=True, device="cuda") + 0
#     }
#     return rendervar


def transformed_params2depthplussilhouette(params, w2c, transformed_pts):
    rendervar = {
        'means3D': transformed_pts,
        'colors_precomp': get_depth_and_silhouette(transformed_pts, w2c),
        'rotations': F.normalize(params['unnorm_rotations']),
        'opacities': torch.sigmoid(params['logit_opacities']),
        # 'scales': torch.exp(torch.tile(params['log_scales'], (1, 3))),
        'means2D': torch.zeros_like(params['means3D'], requires_grad=True, device="cuda") + 0
    }
    if params['log_scales'].shape[1] == 1:
        rendervar['scales'] = torch.exp(torch.tile(params['log_scales'], (1, 3)))
    else:
        rendervar['scales'] = torch.exp(params['log_scales'])
    return rendervar

# FUNCTION FOR DEFORMATION
def gaussian_deformation(xyz, scales, deform_coefs, t, ch_num = 6, basis_num = 17):
        """
        Applies linear combination of learnable Gaussian basis functions to model the surface deformation.

        Args:
            t (torch.Tensor): The input tensor.
            ch_num (int): The number of channels in the deformation tensor. In this work, 10 = 3 (pos) + 3 (scale) + 4 (rot).
            basis_num (int): The number of Gaussian basis functions.

        Returns:
            torch.Tensor: The deformed model tensor.
        """
        N = len(xyz)
        coefs = deform_coefs.reshape(N, ch_num, 3 , basis_num).contiguous() 
        weight, mu, sigma = torch.chunk(coefs,3,-2)                       
        exponent = (t - mu)**2/(sigma**2+1e-4)
        gaussian =  torch.exp(-exponent**2)         
        return (gaussian*weight).sum(-1).squeeze()
    
def deformation( xyz: torch.Tensor, scales: torch.Tensor, deform_coefs:torch.Tensor, time: float, ch_num, basis_num) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply flexible deformation modeling to the Gaussian model. Only the pistions are
    considered deformable in this work.

    Args:
        xyz (torch.Tensor): The current positions of the model vertices. (shape: [N, 3])
        scales (torch.Tensor): The current scales per Gaussian primitive. (shape: [N, 3])
        time (float): The current time.

    Returns:
        tuple: A tuple containing the updated positions, scaling factors, and rotations of the model.
                (xyz: torch.Tensor, scales: torch.Tensor, rotations: torch.Tensor)
    """
    deform = gaussian_deformation(xyz, scales, deform_coefs, time, ch_num, basis_num)

    deform_xyz = deform[:, :3]
    xyz += deform_xyz

    try:
        # when ch_num is 10
        deform_scaling = deform[:, 3:6]
        scales += deform_scaling
        return xyz, scales
    except:
        return xyz, scales


def transform_to_frame(params, variables,
                       time_idx: int,
                       gaussians_grad: bool,
                       camera_grad: bool,
                       deform_grad: dict):
    """
    Transform isotropic Gaussians from canonical/world space to the camera
    space of frame `time_idx`, optionally enabling gradients for Gaussians
    and/or camera pose.

    If the deformable-SLAM tensors (`fdm_centers`, `fdm_scales`, `fdm_beta`)
    are in `params`, the centres are first warped with Flexible Deformation
    Modelling (FDM) before being projected.
    """
    device = params['means3D'].device      # shorthand

    # ────────────────────────────────────────────────────────────
    # 1. camera pose  (identical to your original code)
    # ────────────────────────────────────────────────────────────
    if camera_grad:
        cam_rot  = F.normalize(params['cam_unnorm_rots'][..., time_idx])
        cam_tran = params['cam_trans'][     ..., time_idx]
    else:
        cam_rot  = F.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
        cam_tran = params['cam_trans'][     ..., time_idx].detach()

    rel_w2c          = torch.eye(4, device=device)
    rel_w2c[:3, :3]  = build_rotation(cam_rot)
    rel_w2c[:3,  3]  = cam_tran
    # ────────────────────────────────────────────────────────────
    # 2. centres in **canonical** space  (now possibly deformed)
    # ────────────────────────────────────────────────────────────
    if gaussians_grad:
        pts = params['means3D']
    else:
        pts = params['means3D'].detach()

    if deform_grad['deform_active']:                       # deformable mode
        # Uses helper added earlier
        deformation_point = variables["deformation_table"]
        # print("DEFORM TABLE: ", deformation_point.shape)
        # print("deformation_accum type:", type(variables['deformation_accum']))
        means3D = params['means3D']
        scales = params["log_scales"]
        deform_coefs = params["deformation_coefs"]
        opacity = params["logit_opacities"]
        ori_time = torch.tensor(time_idx).to(means3D.device)

        means3D_deform, scales_deform = deformation(means3D[deformation_point], scales[deformation_point],
            deform_coefs[deformation_point], time_idx, 
            deform_grad['ch_num'], deform_grad['basis_num'])
        opacity_deform = opacity[deformation_point]
        with torch.no_grad():
            deformation_delta = torch.zeros_like(variables['deformation_accum'])
            deformation_delta[deformation_point] = torch.abs(means3D_deform - means3D[deformation_point])
            variables['deformation_accum'] += deformation_delta

        means3D_final = torch.zeros_like(means3D)
        scales_final = torch.zeros_like(scales)
        opacity_final = torch.zeros_like(opacity)
        means3D_final[deformation_point] =  means3D_deform
        scales_final[deformation_point] =  scales_deform
        opacity_final[deformation_point] = opacity_deform
        means3D_final[~deformation_point] = means3D[~deformation_point]
        scales_final[~deformation_point] = scales[~deformation_point]
        opacity_final[~deformation_point] = opacity[~deformation_point]

        scales_final = torch.exp(scales_final)
        ones   = torch.ones(means3D_final.size(0), 1, device=device)
        pts4   = torch.cat((means3D_final, ones), dim=1)          # (N,4)
        transformed_pts = (rel_w2c @ pts4.T).T[:, :3]                 # (N,3)

        return transformed_pts

    # AQUI VOY MODIFICANDO
        if not gaussians_grad:                    # freeze if requested
            pts = pts.detach()
        else:                                         # rigid baseline
            pts = params['means3D'] if gaussians_grad else params['means3D'].detach()

    # ────────────────────────────────────────────────────────────
    # 3. transform to camera coordinates  (unchanged maths)
    # ────────────────────────────────────────────────────────────
    ones   = torch.ones(pts.size(0), 1, device=device)
    pts4   = torch.cat((pts, ones), dim=1)          # (N,4)
    transformed_pts = (rel_w2c @ pts4.T).T[:, :3]                 # (N,3)

    return transformed_pts



def transform_to_frame_eval(params, camrt=None, rel_w2c=None,time_idx=0, deform_grad={}):
    """
    Function to transform Isotropic Gaussians from world frame to camera frame.
    
    Args:
        params: dict of parameters
        time_idx: time index to transform to
        gaussians_grad: enable gradients for Gaussians
        camera_grad: enable gradients for camera pose
    
    Returns:
        transformed_pts: Transformed Centers of Gaussians
    """
    # Get Frame Camera Pose
    if rel_w2c is None:
        cam_rot, cam_tran = camrt
        rel_w2c = torch.eye(4).cuda().float()
        rel_w2c[:3, :3] = build_rotation(cam_rot)
        rel_w2c[:3, 3] = cam_tran

    # Get Centers and norm Rots of Gaussians in World Frame
    pts = params['means3D'].detach()

    if deform_grad['deform_active']:                       # deformable mode
        # Uses helper added earlier
        # print("DEFORM TABLE: ", deformation_point.shape)
        # print("deformation_accum type:", type(variables['deformation_accum']))
        means3D = params['means3D']
        scales = params["log_scales"]
        deform_coefs = params["deformation_coefs"]
        opacity = params["logit_opacities"]
        ori_time = torch.tensor(time_idx).to(means3D.device)

        means3D_deform, scales_deform = deformation(means3D, scales,
            deform_coefs, time_idx, 
            deform_grad['ch_num'], deform_grad['basis_num'])
        opacity_deform = opacity


        scales_final = torch.exp(scales_deform)
        ones   = torch.ones(means3D_deform.size(0), 1).cuda().float()
        pts4   = torch.cat((means3D_deform, ones), dim=1)          # (N,4)
        transformed_pts = (rel_w2c @ pts4.T).T[:, :3]                 # (N,3)

        return transformed_pts

    
    # Transform Centers and Unnorm Rots of Gaussians to Camera Frame
    pts_ones = torch.ones(pts.shape[0], 1).cuda().float()
    pts4 = torch.cat((pts, pts_ones), dim=1)
    transformed_pts = (rel_w2c @ pts4.T).T[:, :3]

    return transformed_pts


# def mask_params(params, mask):
#     params['means3D'] = params['means3D'][mask]
#     params['rgb_colors'] = params['rgb_colors'][mask]
#     params['unnorm_rotations'] = params['unnorm_rotations'][mask]
#     params['logit_opacities'] = params['logit_opacities'][mask]
#     params['log_scales'] = params['log_scales'][mask]    
#     return params