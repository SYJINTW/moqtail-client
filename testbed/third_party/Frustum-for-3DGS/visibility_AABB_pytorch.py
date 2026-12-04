import time
from pathlib import Path
import json
import torch
from argparse import ArgumentParser

from camera.blender_camera import readCamerasFromTransforms
from camera.cameras import MiniCam


def batched_aabb_corners(min_corners, max_corners, device="cuda"):
    """
    批次生成所有 AABB 的 8 個頂點。
    min_corners: [N, 3]
    max_corners: [N, 3]
    回傳: [N, 8, 4] (齊次座標)
    """
    N = min_corners.shape[0]
    
    # 組合出 8 個角點 [N, 8, 3]
    corners = torch.stack([
        torch.stack((min_corners[:,0], min_corners[:,1], min_corners[:,2]), dim=-1),
        torch.stack((min_corners[:,0], min_corners[:,1], max_corners[:,2]), dim=-1),
        torch.stack((min_corners[:,0], max_corners[:,1], min_corners[:,2]), dim=-1),
        torch.stack((min_corners[:,0], max_corners[:,1], max_corners[:,2]), dim=-1),
        torch.stack((max_corners[:,0], min_corners[:,1], min_corners[:,2]), dim=-1),
        torch.stack((max_corners[:,0], min_corners[:,1], max_corners[:,2]), dim=-1),
        torch.stack((max_corners[:,0], max_corners[:,1], min_corners[:,2]), dim=-1),
        torch.stack((max_corners[:,0], max_corners[:,1], max_corners[:,2]), dim=-1),
    ], dim=1)
    
    # 補上 w=1 變成齊次座標 [N, 8, 4]
    ones = torch.ones((N, 8, 1), dtype=torch.float32, device=device)
    return torch.cat([corners, ones], dim=-1)


def batched_check_tiles_visible(min_corners, max_corners, cam, device="cuda"):
    """
    N AABBs vs one camera -> (N,) bool. No far plane (GS-MOQT 2026-11-04; the 3DGS rasterizer has none either).
    Out of view only if all 8 corners lie outside the same side of the view (near, left, right, top, bottom), tested
    in clip space with the camera's own projection_matrix, so asymmetric views (StreamingCamera) stay exact; zfar
    only enters clip z, which is tested against the near side alone. Never misses a box that is in view. Replaces the
    corner-in-NDC test, which dropped everything past zfar = 100 (camera/cameras.py) and missed big boxes crossing the
    view with all corners outside. Camera inside the box: visible, as before.
    """
    mn = torch.as_tensor(min_corners, device=device).float()
    mx = torch.as_tensor(max_corners, device=device).float()
    p = batched_aabb_corners(mn, mx, device=device) @ cam.world_view_transform.to(device).float() \
        @ cam.projection_matrix.to(device).float()  # (N, 8, 4) clip coordinates, row-vector convention
    x, y, z, w = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    out = (z < 0).all(1) | (x > w).all(1) | (x < -w).all(1) | (y > w).all(1) | (y < -w).all(1)
    c = cam.camera_center.to(device).float()
    inside = ((c >= mn) & (c <= mx)).all(1)
    return ~out | inside


def camera_infos_to_MiniCam_list(cam_infos):
    camera_list = []
    for cam_info in cam_infos:
        camera_list.append(
            MiniCam(
                uid=cam_info.uid,
                width=cam_info.width,
                height=cam_info.height,
                R=cam_info.R,
                T=cam_info.T,
                FoVx=cam_info.FovX,
                FoVy=cam_info.FovY
            )
        )
    return camera_list


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    parser.add_argument("--tile_config_path", default="/home/syjintw/Desktop/NUS/tiling-output/lego/res0/tiles_config.json", type=str)
    parser.add_argument("--camera_path", default="/home/syjintw/Desktop/NUS/code/trace/trace1.json", type=str, help="Path to camera transforms JSON file.")
    parser.add_argument("--output_path", default="/home/syjintw/Desktop/NUS/code/visibility_results/lego/trace1.json", type=str)
    args = parser.parse_args()
    
    tile_config_path = Path(args.tile_config_path)
    camera_path = Path(args.camera_path)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load cameras
    cam_infos = readCamerasFromTransforms(camera_path, 800, 800)
    cameras = camera_infos_to_MiniCam_list(cam_infos)
    
    # Load tiles config
    tiles_config_path = Path(tile_config_path)
    with open(tiles_config_path, 'r') as f:
        tiles_config = json.load(f)
    print(f"Number of tiles: {len(tiles_config)}")
    
    # --- 關鍵改動：預先將所有的 min/max corner 整理成單一的 PyTorch Tensor ---
    tile_keys = list(tiles_config.keys())
    min_corners_list = [tiles_config[k]["min_corner"] for k in tile_keys]
    max_corners_list = [tiles_config[k]["max_corner"] for k in tile_keys]
    
    min_corners_tensor = torch.tensor(min_corners_list, dtype=torch.float32, device="cuda") # [N, 3]
    max_corners_tensor = torch.tensor(max_corners_list, dtype=torch.float32, device="cuda") # [N, 3]
    # --------------------------------------------------------------------------
        
    start_time = time.time()
    visible_tile_idxs_list = []
    for cam in cameras:
        # 一次計算該相機對所有 N 個 Tile 的可見度 (回傳 1D 的 Boolean Tensor)
        visible_mask = batched_check_tiles_visible(min_corners_tensor, max_corners_tensor, cam, device="cuda")
        
        # 將 mask 轉換為可見的 index 列表
        visible_indices = torch.where(visible_mask)[0].cpu().tolist()
        
        # 對應回原始的 JSON key
        visible_tile_idxs = [int(tile_keys[i]) for i in visible_indices]
        visible_tile_idxs_list.append(visible_tile_idxs)
    
    end_time = time.time()
    print(end_time-start_time)
    
    # Save to JSON
    visibility_data = {str(cam.uid): visible_tile_idxs for cam, visible_tile_idxs in zip(cameras, visible_tile_idxs_list)}
    with open(output_path, 'w') as f:
        json.dump(visibility_data, f, indent=4)


"""
python visibility_AABB_pytorch.py \
--tile_config ./sample_data/tiles/longdress/tiles_config.json \
--camera_path ./sample_data/camera_trace/trace1.json \
--output_path ./sample_data/visibility_results/longdress/trace1_pytorch.json
"""