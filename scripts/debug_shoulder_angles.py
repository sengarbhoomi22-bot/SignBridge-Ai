"""
Debug: print raw shoulder landmark values from saved orientation_eval_tensors npz files.
"""
import sys
import json
import math
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "orientation_eval_tensors"

# MediaPipe landmark indices
L_SHOULDER = 11
R_SHOULDER = 12

for npz_file in sorted(DATA_DIR.glob("**/*.npz")):
    print(f"\n=== {npz_file.name} ===")
    try:
        data = np.load(str(npz_file), allow_pickle=True)
        meta = json.loads(str(data["metadata"]))
        features = data["features"]  # (T, D)
        masks = data["presence_mask"]  # (T, 4)

        topology = meta.get("topology", "candidate_b_3d")
        print(f"  Topology  : {topology}")
        print(f"  Shape     : {features.shape}")
        print(f"  Orig dims : {meta.get('original_dimensions','?')}")
        print(f"  Proc dims : {meta.get('processed_dimensions','?')}")
        print(f"  Rotation  : {meta.get('applied_rotation_deg', 0)}°")
        print(f"  Signer    : {meta.get('signer_id','?')} verified={meta.get('signer_identity_verified','?')}")

        # Find first frame with pose detected
        for t in range(features.shape[0]):
            if masks[t, 2] < 0.5:
                continue

            # candidate_b_3d layout: left(63) + right(63) + pose(99) + indicators(4)
            pose_start = 63 + 63  # 126
            pose_flat = features[t, pose_start:pose_start + 33 * 3]
            pose_arr = pose_flat.reshape(33, 3)

            ls = pose_arr[L_SHOULDER]  # landmark 11
            rs = pose_arr[R_SHOULDER]  # landmark 12

            print(f"  Frame {t:3d}: L_shoulder=({ls[0]:+.3f}, {ls[1]:+.3f}, {ls[2]:+.3f})")
            print(f"            R_shoulder=({rs[0]:+.3f}, {rs[1]:+.3f}, {rs[2]:+.3f})")

            # Vector from LEFT to RIGHT
            dx_lr = rs[0] - ls[0]
            dy_lr = rs[1] - ls[1]
            angle_lr = math.degrees(math.atan2(dy_lr, dx_lr))

            # Vector from RIGHT to LEFT (what original script was computing)
            dx_rl = ls[0] - rs[0]
            dy_rl = ls[1] - rs[1]
            angle_rl = math.degrees(math.atan2(dy_rl, dx_rl))

            print(f"            L→R angle={angle_lr:+.1f}°  |  R→L angle={angle_rl:+.1f}°")

            # Also check with abs to see if either is near horizontal
            print(f"            |L→R| near 0°: {abs(angle_lr) < 20 or abs(angle_lr) > 160}")
            break  # only first detected pose frame
    except Exception as e:
        print(f"  ERROR: {e}")

