import numpy as np
from amigo.fem import Problem, Mesh, basis, build_grid
import amigo as am
import argparse
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.system import System
from flume.base_classes.amigo import AmigoStatic, AmigoOutput

from amigo_topology import (
    create_filter,
    create_plane_stress_thermal,
    create_plane_stress_von_mises_thermal,
    create_volume_output,
)
from ks_aggregation import KSAggregation

# Set arguments
parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
args = parser.parse_args()

mesh = Mesh("plate.inp")
targets = ["SURFACE1"]
lines = ["LINE1", "LINE2", "LINE3", "LINE4"]

# Create the filter
filter_amigo_model, filter_problem = create_filter(mesh, targets, args.build, R=0.05)

# Create the thermal stress analysis
thermal_amigo_model, thermal_problem = create_plane_stress_thermal(
    mesh, targets, lines, build=args.build
)

# Create the von Mises stress model
stress_amigo_model, stress_problem = create_plane_stress_von_mises_thermal(
    mesh, targets, build=args.build
)

# Create the volume output
volume_amigo_model, volume_problem = create_volume_output(
    mesh, targets, build=args.build
)

# Set the input data
data = thermal_amigo_model.get_data_vector()

# Set the change in temperature to 250 C
data["data.t"] = 250.0

# Create the filter problem
filter_flume = AmigoStatic(
    filter_amigo_model,
    "filter",
    data_names=["data.xdv"],
    output_names={"soln.rho": "data.rho"},
)
vec = filter_amigo_model.create_vector()
filter_flume.set_var_values({"data.xdv": 0.25 * np.ones(len(vec[:]))})

# Construct the Flume node that computes the displacement solution field
elasticity_flume = AmigoStatic(
    thermal_amigo_model,
    "thermal_elasticity",
    data_names=["data.rho"],
    output_names={"soln.u": "soln.u", "soln.v": "soln.v"},
    sub_analyses=[filter_flume],
)

# Construct the Flume node that outputs the volume
stress_flume = AmigoOutput(
    stress_amigo_model,
    "thermal_stress",
    data_names=["data.rho"],
    input_names=["soln.u", "soln.v"],
    output_names=["output.vonMises"],
    sub_analyses=[elasticity_flume, filter_flume],
)

# Construct the Flume node that outputs the volume
volume_flume = AmigoOutput(
    volume_amigo_model,
    "output",
    input_names=[],
    data_names=["data.rho"],
    output_names=["outputs.volume[0]"],
    sub_analyses=[filter_flume],
)

# Construct the object that approximates the max elemental stress with KS aggregation
aggregation = KSAggregation(
    "aggregation",
    sub_analyses=[stress_flume],
    var_name="output.vonMises",
    rho_ks=100.0,
    ks_mode="max",
)

# design_name = "filter.data.xdv"
# filter_flume.declare_design_vars(["data.xdv"])

# aggregation.test_combined_adjoint(method="fd")


# Construct the System for the stress minimization problem with a volume constraint
system = System("system", top_level_analysis_list=[volume_flume, aggregation])

# Graph the networ,
system.graph_network("thermal_stress")

# Set the objective as the maximum stress
objective_name = "aggregation.ks_approx"
system.declare_objective(global_obj_name=objective_name, obj_scale=1.0)

# Set the constraint on the volume
volume_name = "output.outputs.volume[0]"
system.declare_constraints(
    global_con_name={volume_name: {"direction": "both", "rhs": 0.25}}
)

# Declare the design variables
design_name = "filter.data.xdv"
system.declare_design_vars(global_var_name={design_name: {"lb": 1e-6, "ub": 1.0}})

# visualizer = DesignVisualizer(
#     filter_problem,
#     filter_amigo_model,
#     filter_flume,
#     every=2,
#     live=False,
#     save_dir="min_stress_designs",
#     project_fn=None,
# )

# Construct the interface
interface = FlumeParOptInterface(flume_sys=system)  # , callback=visualizer)
options = interface.get_paropt_default_options(".")
options["algorithm"] = "mma"
options["mma_max_iterations"] = 100
options["mma_move_limit"] = 1.0

# Perform the optimization
result = interface.optimize_system(options=options, check_gradients=False)

x_flume = filter_amigo_model.create_vector()
x_flume["soln.rho"] = filter_flume.outputs["data.rho"].value

grid = build_grid(filter_problem, "rho", x_flume)
grid.plot(scalars="rho", cmap="coolwarm", show_edges=False)
