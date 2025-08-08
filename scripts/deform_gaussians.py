import torch
import numpy as np
from torch import nn
import os
from random import randint
from typing import Tuple
import tqdm
from diff_gaussian_rasterization import GaussianRasterizer as Renderer
from ..utils.slam_helpers_def import deformation, transformed_params2rendervar, transformed_params2depthplussilhouette
#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

def render_flow(raster_settings, pc, variables, time, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc["means3D"], dtype=pc["means3D"].dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

 

    rasterizer = Renderer(raster_settings=raster_settings)

    # means3D = pc.get_xyz
    # add deformation to each points
    # deformation = pc.get_deformation
    means3D = pc["means3D"]
    ori_time = torch.tensor(time).to(means3D.device)
    means2D = screenspace_points
    deform_coefs = pc["deformation_coefs"]
    opacity = pc._opacity
    #print(" BEFORE DEFORMATION: ",means3D)
    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    cov3D_precomp = None
    

    scales = pc['log_scale']
    deformation_point = variables['deformation_table']
    print("DEFORMATION POINTS XYZ: ", means3D)

    means3D_deform, scales_deform = deformation(means3D[deformation_point], scales[deformation_point], 
                                                                         deform_coefs[deformation_point],
                                                                         ori_time)
    
    opacity_deform = opacity[deformation_point]
        
    # print(time.max())
    with torch.no_grad():
        variables['deformation_accum'][deformation_point] += torch.abs(means3D_deform - means3D[deformation_point])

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
    opacity = pc.opacity_activation(opacity)

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    # shs = None
    # colors_precomp = None
    # if override_color is None:
    #     if pipe.convert_SHs_python:
    #         shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
    #         dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.cuda().repeat(pc.get_features.shape[0], 1))
    #         dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
    #         sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
    #         colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
    #     else:
    #         shs = pc.get_features
    # else:
    #     colors_precomp = override_color
    # Initialize Render Variables
    rendervar = transformed_params2rendervar(pc, means3D_final)
    depth_sil_rendervar = transformed_params2depthplussilhouette(pc, pc['w2c'],
                                                                 means3D_final)

    # Visualize the Rendered Images
    # online_render(curr_data, iter_time_idx, rendervar, dev_use_controller=False)
        
    # RGB Rendering
    rendervar['means2D'].retain_grad()
    im, radius, _ = rasterizer(raster_settings=pc['cam'])(**rendervar)
    variables['means2D'] = rendervar['means2D'] # Gradient only accum from colour render for densification


    # Depth & Silhouette Rendering
    depth_sil, _, _ = Renderer(raster_settings=pc['cam'])(**depth_sil_rendervar)
    depth = depth_sil[0, :, :].unsqueeze(0)
    silhouette = depth_sil[1, :, :]


    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": im,
            "depth": depth,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radius > 0,
            "radii": radius,}


def scene_reconstruction(
    dataset, params, variables,config, white_background: bool, saving_iterations, 
    checkpoint_iterations, checkpoint, debug_from,
    gaussians, scene, tb_writer, timer):
    """It performs iterative optimization of a 3D Gaussian model to reconstruct a scene from camera viewpoints"""
    first_iter = 0
    # If a checkpoint is provided then:
    # if checkpoint:
        # Loads saved model parameters and iteration number
        # (model_params, first_iter) = torch.load(checkpoint)
        # Restores the model so training can resume
        # gaussians.restore(model_params)
    # Sets background color (white or black) depending on the dataset
    bg_color = [1, 1, 1] if white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    # These are used to measure per-iteration time
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)
    # Retrieves training cameras from the scene
    viewpoint_stack = None
    # Sets how many iterations to train
    final_iter = config['num_iters_mapping']
    # Creates a progress bar (tqdm)
    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1
    # lpips_model = lpips.LPIPS(net="vgg").cuda()
    # if not viewpoint_stack:
    #     viewpoint_stack = scene.getTrainCameras()
    # Main training loop
    optimizer = initialize_optimizer(params, config['mapping']['lrs'])
        
    for iteration in range(first_iter, final_iter+1):        
        # print('deformation table SIZE: ', gaussians._deformation_table.size())
        # print('Deformation Table true: ', gaussians._deformation_table.sum().item())
        iter_start.record()
        progress_bar = tqdm(range(final_iter), desc=f"Mapping Time Step: {iteration}")

            
        images = []
        depths = []
        gt_images = []
        gt_depths = []
        masks = []
        
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        den_time = len(dataset)
        idx = randint(0, len(dataset)-1)
        cur_data = dataset[idx]
        time_idx = idx / den_time


        #---------------------------------------------------------------------------
        #AQUI VOY, render_flow done
        #---------------------------------------------------------------------------

        render_pkg = render_flow(cur_data['cam'], gaussians, time_idx, background)
        image, depth, viewspace_point_tensor, visibility_filter, radii = \
            render_pkg["render"], render_pkg["depth"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        gt_image = cur_data['color'].cuda().float()
        gt_depth = cur_data['depth'].cuda().float()
        mask = cur_data['tool_mask'].mask.cuda()
        #print("image: ", image)
        print("DEFORMATION ACCUM: ", variables['deformation_accum'])
        print("GAUSSIAN MEANS: ", params['mens3D'])
        
        #print("DEPTH: ", depth)
        images.append(image.unsqueeze(0))
        depths.append(depth.unsqueeze(0))
        gt_images.append(gt_image.unsqueeze(0))
        gt_depths.append(gt_depth.unsqueeze(0))
        masks.append(mask.unsqueeze(0))
        radii_list.append(radii.unsqueeze(0))
        visibility_filter_list.append(visibility_filter.unsqueeze(0))
        viewspace_point_tensor_list.append(viewspace_point_tensor)

        radii = torch.cat(radii_list,0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
        # Combines the lists into batch tensors
        image_tensor = torch.cat(images,0)
        depth_tensor = torch.cat(depths, 0)
        gt_image_tensor = torch.cat(gt_images,0)
        gt_depth_tensor = torch.cat(gt_depths, 0)
        mask_tensor = torch.cat(masks, 0)
        # Compute losses
        # L1 loss: Measures reconstruction quality between predicted and ground truth images.
        loss, variables, losses = get_loss(image_tensor, gt_image_tensor, mask_tensor)
        
        # Backpropagation
        # Performs backpropagation to compute gradients.
        # Accumulates gradients for the 3D points.
        loss.backward()

        with torch.no_grad():
            # Prune Gaussians
            if config['mapping']['prune_gaussians']:
                params, variables = prune_gaussians(params, variables, optimizer, iter, config['mapping']['pruning_dict'], deform=config['deform_active'])
            # Gaussian-Splatting's Gradient-based Densification
            if config['mapping']['use_gaussian_splatting_densification']:
                params, variables = densify(params, variables, optimizer, iter, config['mapping']['densify_dict'])
            # Optimizer Update
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            # Report Progress
            if config['report_iter_progress']:
                report_progress(params, cur_data, iteration+1, progress_bar, idx, sil_thres=config['mapping']['sil_thres'], 
                                mapping=True, online_time_idx=idx)
            else:
                progress_bar.update(1)
        iter_end.record()
        mapping_iter_time_sum += iter_end - iter_start
        mapping_iter_time_count += 1
                    
        if iteration == 0 or (iteration+1) % config['checkpoint_deform'] == 0:
            try:
                # Report Mapping Progress
                progress_bar = tqdm(range(1), desc=f"Deformation Result Time Step: {time_idx}")
                with torch.no_grad():
                    report_progress(params, cur_data, 1, progress_bar, time_idx, sil_thres=config['mapping']['sil_thres'], 
                                    mapping=True, online_time_idx=time)
                progress_bar.close()
            except:
                ckpt_output_dir = os.path.join(config["workdir"], config["run_name"])
                save_params_ckpt(params, ckpt_output_dir, time_idx)
                print('Failed to evaluate trajectory.')


