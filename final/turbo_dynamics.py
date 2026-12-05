"""Apply and read back Turbo finger physics without changing robot geometry."""
import numpy as np
import motion_profile as profile


def apply(bench):
    from pxr import PhysxSchema, UsdPhysics, UsdShade
    from scene import ROBOT_PATH
    stage = bench.stage
    material = UsdShade.Material.Define(stage, '/World/GripperRubber')
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(profile.STATIC_FRICTION)
    mat.CreateDynamicFrictionAttr(profile.DYNAMIC_FRICTION)
    mat.CreateRestitutionAttr(0.)
    phys = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    phys.CreateFrictionCombineModeAttr('max')
    phys.CreateRestitutionCombineModeAttr('min')
    fingers = [n for n in bench.names if n.startswith('gripper_finger_')]
    if len(fingers) != 4:
        raise ValueError(f'Expected four finger joints, got {fingers}')
    for name in fingers:
        collider = stage.GetPrimAtPath(f'{ROBOT_PATH}/ee_finger_{name.rsplit("_",1)[1]}/collisions')
        if not collider or not collider.IsValid():
            raise ValueError(f'Missing finger collider: {name}')
        UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, UsdShade.Tokens.strongerThanDescendants, 'physics')
        joint = stage.GetPrimAtPath(f'{ROBOT_PATH}/joints/{name}')
        drive = UsdPhysics.DriveAPI.Get(joint, 'linear')
        drive.GetMaxForceAttr().Set(profile.FINGER_FORCE)
        drive.GetStiffnessAttr().Set(profile.FINGER_KP)
        drive.GetDampingAttr().Set(profile.FINGER_KD)
    # Live physics tensors must be updated too; changing USD alone is insufficient.
    kp, kd = (np.asarray(x, np.float32).copy() for x in bench.arm.get_gains())
    effort = np.asarray(bench.arm.get_max_efforts(), np.float32).copy()
    indices = [bench.names.index(n) for n in fingers]
    kp[..., indices], kd[..., indices] = profile.FINGER_KP, profile.FINGER_KD
    effort[..., indices] = profile.FINGER_FORCE
    bench.arm.set_gains(kps=kp, kds=kd)
    bench.arm.set_max_efforts(effort)
    actual_kp, actual_kd = (np.asarray(x).ravel() for x in bench.arm.get_gains())
    actual_effort = np.asarray(bench.arm.get_max_efforts()).ravel()
    result = {'profile': 'astra_turbo', 'fingers': {n: {'kp': float(actual_kp[i]),
        'kd': float(actual_kd[i]), 'force_N': float(actual_effort[i])} for n, i in zip(fingers, indices)},
        'static_friction': float(mat.GetStaticFrictionAttr().Get()),
        'dynamic_friction': float(mat.GetDynamicFrictionAttr().Get()),
        'friction_combine': phys.GetFrictionCombineModeAttr().Get(),
        'restitution_combine': phys.GetRestitutionCombineModeAttr().Get()}
    for row in result['fingers'].values():
        if not np.allclose([row['kp'], row['kd'], row['force_N']],
                           [profile.FINGER_KP, profile.FINGER_KD, profile.FINGER_FORCE]):
            raise RuntimeError(f'Turbo finger physics readback mismatch: {row}')
    return result
