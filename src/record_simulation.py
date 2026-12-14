
from experiments import run_experiment
import activation_funcs as act

# ==========================================
# Experiment configuration
# ==========================================

MASS = 12.0
DURATION = 5.0

FMAX = 1500.0
DSE = 0.9998

WIDTH = 1280
HEIGHT = 720
FPS = 60
GIF_FPS = 20

# ==========================================
# Step activation experiment
# ==========================================

df_step = run_experiment(
    duration=DURATION,
    mass=MASS,
    activation_function=act.step,
    muscle_parameters={
        "f_max": FMAX,
        "d_se": DSE,
    },
    record_video=True,
    video_name="pam_step",
    fps=FPS,
    gif_fps=GIF_FPS,
    width=WIDTH,
    height=HEIGHT,
)

# ==========================================
# Sinusoidal activation experiment
# ==========================================

df_sine = run_experiment(
    duration=DURATION,
    mass=MASS,
    activation_function=lambda t: act.sine(t, f=1.1),
    muscle_parameters={
        "f_max": FMAX,
        "d_se": DSE,
    },
    record_video=True,
    video_name="pam_sine_1_1Hz",
    fps=FPS,
    gif_fps=GIF_FPS,
    width=WIDTH,
    height=HEIGHT,
)
