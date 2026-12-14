from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import math

from pam_model import create_hill_pam_from_json


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "single_pam.xml"
CONFIG_PATH = ROOT / "config" / "hill.json"
RESULTS_PATH = ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)


def run_experiment(
    duration=3.0,
    mass=1.0,
    activation_function=None,
    muscle_parameters=None,
    record_video=False,
    video_name="simulation",
    fps=30,
    gif_fps=20,
    width=640,
    height=480,
):
    """
    Run one PAM simulation experiment.

    Parameters
    ----------
    duration : float
        Simulation duration [s].

    mass : float
        Moving body mass [kg].

    activation_function : callable
        Function activation_function(t) -> activation.

    muscle_parameters : dict
        Optional Hill-model parameter overrides.

        Supported parameters:
            f_max
            l_CEopt
            a_rel0
            b_rel0
            d_se
            r_se
            delta_f

    Returns
    -------
    pandas.DataFrame
        Time-series simulation data.
    """
    def get_activation_function() -> str:
        """
        Returns the name of the activation function used
        """
        return activation_function.__name__

    if activation_function is None:
        activation_function = lambda t: 0.01

    if muscle_parameters is None:
        muscle_parameters = {}

    ###########################################################
    # Load MuJoCo
    ###########################################################

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    ###########################################################
    # Change moving mass
    ###########################################################

    load_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "load"
    )

    model.body_mass[load_body_id] = mass

    ###########################################################
    # Joint IDs
    ###########################################################

    slider_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "slider"
    )

    dof_id = model.jnt_dofadr[slider_id]
    qpos_id = model.jnt_qposadr[slider_id]

    ###########################################################
    # Sensor addresses
    ###########################################################

    length_sensor_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SENSOR,
        "pam_length"
    )

    velocity_sensor_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SENSOR,
        "pam_velocity"
    )

    length_adr = model.sensor_adr[length_sensor_id]
    velocity_adr = model.sensor_adr[velocity_sensor_id]

    ###########################################################
    # Build muscle
    ###########################################################

    initial_activation = activation_function(0.0)

    muscle = create_hill_pam_from_json(
        CONFIG_PATH,
        a_init=initial_activation,
        overrides=muscle_parameters,
    )

    ###########################################################
    # Initialize simulation
    ###########################################################

    mujoco.mj_forward(model, data)

    initial_tendon_length = data.sensordata[length_adr]

    records = []

    # ==========================================
    # Optional video recording
    # ==========================================

    renderer = None
    frames = []
    frame_count = 0

    if record_video:

        model.vis.global_.offwidth = width
        model.vis.global_.offheight = height

        renderer = mujoco.Renderer(
            model,
            height=height,
            width=width,
        )

        camera = mujoco.MjvCamera()

        # Same camera configuration as main.py
        # camera.lookat[:] = [0.0, 0.0, 1.0]
        camera.distance = 0.8
        camera.lookat[:] = [0.0, 0.0, 0.8]
        camera.azimuth = 90
        camera.elevation = 0

    ###########################################################
    # Simulation
    ###########################################################

    while data.time < duration:

        tendon_length = data.sensordata[length_adr]
        tendon_velocity = data.sensordata[velocity_adr]

        delta_l_mtc = (
            tendon_length
            - initial_tendon_length
        )

        activation = activation_function(data.time)

        force = muscle.step(
            activation=activation,
            l_mtc=delta_l_mtc,
            dot_l_mtc=tendon_velocity,
            dt=model.opt.timestep,
        )

        data.qfrc_applied[dof_id] = force

        records.append(
            {
                "time": data.time,
                "position": data.qpos[qpos_id],
                "joint_velocity": data.qvel[dof_id],
                "tendon_length": tendon_length,
                "delta_l_mtc": delta_l_mtc,
                "tendon_contraction": -delta_l_mtc,
                "tendon_velocity": tendon_velocity,
                "activation": activation,
                "force": force,
                "l_ce": muscle.l_ce_state,
                "mass": mass,
            }
        )

        mujoco.mj_step(model, data)

        if record_video:
            if data.time >= frame_count / fps:

                renderer.update_scene(
                    data,
                    camera=camera,
                )

                frame = renderer.render()

                frames.append(frame.copy())

                frame_count += 1

    # ==========================================
    # Export recording
    # ==========================================

    if record_video:

        import imageio.v2 as imageio
        from PIL import Image

        renderer.close()

        if frames:

            video_folder = RESULTS_PATH / "videos"
            video_folder.mkdir(
                parents=True,
                exist_ok=True,
            )

            video_path = video_folder / f"{video_name}.mp4"
            gif_path = video_folder / f"{video_name}.gif"

            # Export MP4
            imageio.mimwrite(
                str(video_path),
                frames,
                fps=fps,
                codec="libx264",
            )

            # Export GIF
            gif_step = max(1, round(fps / gif_fps))

            gif_frames = [
                Image.fromarray(frame)
                for frame in frames[::gif_step]
            ]

            gif_frames[0].save(
                gif_path,
                save_all=True,
                append_images=gif_frames[1:],
                duration=round(1000 * gif_step / fps),
                loop=0,
                optimize=True,
            )

            print(f"Video saved: {video_path}")
            print(f"GIF saved: {gif_path}")

    return pd.DataFrame(records)


if __name__ == "__main__":

    def activation_step(t):
        if t < 1.0:
            return 0.01
        else:
            return 0.10
        
    def activation_slow(t):
        return 0.055 - 0.045 * math.cos(2*math.pi*0.25*t)

    df = run_experiment(
        duration=3,
        mass=1.0,
        activation_function=activation_slow,
        muscle_parameters={
            "f_max": 550.0
        }
    )

    output = RESULTS_PATH / "activation_step.csv"

    df.to_csv(output, index=False)

    print(df)
    print(f"\nSaved to: {output}")
