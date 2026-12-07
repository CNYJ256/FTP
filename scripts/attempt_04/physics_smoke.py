"""Start Isaac Sim, step a falling cube with PhysX, and close Kit."""

from contextlib import contextmanager
from os import environ
from pathlib import Path
from traceback import print_exc


PHYSICS_HZ = 120
EXPERIENCE = Path(__file__).with_name("physics_headless.kit")
STANDARD_EXPERIENCE = "isaacsim.exp.base.python.kit"


def experience_name():
    return STANDARD_EXPERIENCE if environ.get("ISAAC_ATTEMPT04_STANDARD_KIT") == "1" else EXPERIENCE.name


@contextmanager
def simulation_app():
    from isaacsim import SimulationApp

    standard = experience_name() == STANDARD_EXPERIENCE
    experience = Path(environ["EXP_PATH"], STANDARD_EXPERIENCE) if standard else EXPERIENCE
    app = SimulationApp({"headless": True, "multi_gpu": False, "fast_shutdown": standard},
                        experience=str(experience))
    try:
        yield app
    except BaseException:
        print_exc()
        app.close(wait_for_replicator=False, exit_code=1)
        raise
    else:
        app.close(wait_for_replicator=False)


def create_stage(app):
    import omni.usd
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    context = omni.usd.get_context()
    context.new_stage()
    app.update()
    stage = context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx.CreateTimeStepsPerSecondAttr(PHYSICS_HZ)
    physx.CreateEnableGPUDynamicsAttr(False)
    return stage


@contextmanager
def manual_simulation(stage):
    import omni.physx
    from pxr import UsdUtils

    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    simulation = omni.physx.get_physx_simulation_interface()
    simulation.attach_stage(stage_id)
    try:
        yield simulation, stage_id
    finally:
        simulation.detach_stage()


def main():
    print("Isaac Sim 6.2 headless PhysX startup", flush=True)
    with simulation_app() as app:
        import omni.physx
        from pxr import Gf, PhysicsSchemaTools, UsdGeom, UsdPhysics

        stage = create_stage(app)
        PhysicsSchemaTools.addGroundPlane(stage, "/World/Ground", "Z", 4.0,
                                          Gf.Vec3f(0), Gf.Vec3f(0.4))
        cube = UsdGeom.Cube.Define(stage, "/World/Drop")
        cube.CreateSizeAttr(0.2)
        cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.5))
        body = cube.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.CollisionAPI.Apply(body)
        dt = 1 / PHYSICS_HZ
        steps = 36
        with manual_simulation(stage) as (simulation, _):
            for step in range(steps):
                simulation.simulate(dt, step * dt)
                simulation.fetch_results()
            omni.physx.get_physx_interface().update_transformations(False, True, True, False)
            z = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0).ExtractTranslation()[2]
            if not 0.08 <= z <= 0.25:
                raise RuntimeError(f"Unexpected cube height after gravity and ground contact: {z:.6f} m")
            print(f"PhysX stepped {steps} times at {dt:.9f} s. Final cube center z={z:.6f} m.",
                  flush=True)
        del cube, body, stage
    print("Kit closed", flush=True)


if __name__ == "__main__":
    main()
