__author__ = "Hanna Krasowski"
__copyright__ = "TUM Cyber-Physical Systems Group"
__version__ = "2022a"
__maintainer__ = "Hanna Krasowski"
__email__ = "commonocean@lists.lrz.de"
__status__ = "Released"

class VesselParameters:
    def __init__(self):

        # vehicle body dimensions
        self.l = None  # length [m]
        self.w = None  # width [m]
        self.d = None  # draft [m]

        # velocity and acceleration parameters
        self.v_max = None  # maximum velocity [m/s]
        self.a_max = None  # maximum acceleration [m/s^2]
        self.w_max = None  # maximum yaw [rad/s]
        self.w_dot_max = None  # maximum yaw rate [rad/s^2]

        # masses
        self.m = None  # mass [kg]
        self.x_g = None  # position of center of gravity along x axis (longitudinal axis) [m]
        self.I_z = None  # moment of inertia around z axis [kg m^2]

        # Various hydrodynamic parameters
        self.X_udot = None
        self.Y_vdot = None
        self.Y_rdot = None
        self.N_rdot = None
        self.N_vdot = None
        self.X_u = None
        self.Y_v = None
        self.Y_r = None
        self.N_v = None
        self.N_r = None

        self.surge_force_max = None  # max allowed force in surge direction [N]
        self.sway_force_max = None  # max allowed force in sway direction [N]
        self.yaw_moment_max = None  # max allowed moment applied around z axis [Nm]


def parameters_vehicle_ddm():
    # parameters_vessel_1
    # values are taken from a SR 108 container ship
    # Syntax:  
    #    p = parameters_vessel_1()
    #
    # Inputs:
    #    ---
    #
    # Outputs:
    #    p - parameter vector
    #
    # Example: 
    #
    # Subfunctions: none
    #
    # Sources:
    # https://gitlab.lrz.de/tum-cps/commonroad-vehicle-models/-/blob/master/PYTHON/vehiclemodels/parameters/parameters_vehicle1.yaml?ref_type=heads


    # Author:       Hanna Krasowski
    # Written:      2022-08-22

    # Last revision:---

    # ------------- BEGIN CODE --------------

    # init vehicle parameters
    p = VesselParameters()

    # vehicle body dimensions
    p.l = 4.298  # length [m]
    p.w = 1.674  # width [m]
    p.d = 1.0  # draft [m]

    # velocity and acceleration parameters
    p.v_max = 45.8  # maximum velocity [m/s]
    p.a_max = 11.5  # maximum acceleration [m/s^2]
    p.w_max = 0.4  # maximum yaw [rad/s]
    p.w_dot_max = 2.455465405069919e-03  # maximum yaw rate [rad/s^2]

    # masses
    p.m = 1225.8878467253344  # mass [kg] - calculated with Clarke et al. 1983
    p.x_g = None  # position of center of gravity along x axis (longitudinal axis) [m]
    p.I_z = None # moment of inertia around z axis [kg m^2] - calculated with Clarke et al. 1983

    # Various hydrodynamic parameters - calculated with Clarke et al. 1983
    p.X_udot = None
    p.Y_vdot = None
    p.Y_rdot = None
    p.N_rdot = None
    p.N_vdot = None
    p.X_u = None
    p.Y_v = None
    p.Y_r = None
    p.N_v = None
    p.N_r = None

    # maximum forces and torques estimated from accelerations and masses
    p.surge_force_max = None  # max allowed force in surge direction [N]
    p.sway_force_max = None  # max allowed force in sway direction [N]
    p.yaw_moment_max = None # max allowed moment applied around z axis [Nm]

    return p


def set_parameters(model, params):
    # set parameters for the vehicle model
    model.parameters = params
    