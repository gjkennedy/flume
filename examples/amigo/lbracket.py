import numpy as np
from amigo.fem import Problem, Mesh, basis, build_grid, build_cell_grid
import amigo as am
import argparse
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.system import System
from flume.base_classes.amigo import AmigoStatic, AmigoOutput
from frequency import BetaContinuation, DesignVisualizer

from amigo_topology import (
    create_filter,
    create_plane_stress,
    create_plane_stress_von_mises,
    create_volume_output,
)
from ks_aggregation import KSAggregation


def generate_mesh():
    import gmsh

    # Before using any functions in the Python API, Gmsh must be initialized:
    gmsh.initialize()

    # Next we add a new model named "t1" (if gmsh.model.add() is not called a new
    # unnamed model will be created on the fly, if necessary):
    gmsh.model.add("lbracket")

    # Mesh refinement
    lc = 0.5

    # Geometry definition
    L = 100  # mm
    h = 40

    # Geometry points rectangle
    gmsh.model.geo.addPoint(0, 0, 0, lc, 1)
    gmsh.model.geo.addPoint(L, 0, 0, lc, 2)
    gmsh.model.geo.addPoint(L, 0.85 * h, 0, lc, 3)
    gmsh.model.geo.addPoint(L, h, 0, lc, 4)
    gmsh.model.geo.addPoint(h, h, 0, lc, 5)
    gmsh.model.geo.addPoint(h, L, 0, lc, 6)
    gmsh.model.geo.addPoint(0, L, 0, lc, 7)

    # Define lines
    gmsh.model.geo.addLine(1, 2, 1)
    gmsh.model.geo.addLine(2, 3, 2)
    gmsh.model.geo.addLine(3, 4, 3)
    gmsh.model.geo.addLine(4, 5, 4)
    gmsh.model.geo.addLine(5, 6, 5)
    gmsh.model.geo.addLine(6, 7, 6)
    gmsh.model.geo.addLine(7, 1, 7)

    # Define curve
    gmsh.model.geo.addCurveLoop([1, 2, 3, 4, 5, 6, 7], 1, reorient=True)

    gmsh.model.geo.addPlaneSurface([1], 1)
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.setRecombine(2, 1)
    gmsh.model.mesh.generate(2)

    gmsh.write("lbracket.inp")
    gmsh.finalize()


def traction_potential(soln, data=None, geo=None):
    return -3.0 * soln["v"].value


class KSContinuation:
    def __init__(
        self,
        obj_list,
        start_num=100,
        every=25,
        rho_ks_init=50.0,
        rho_ks_max=100.0,
        rho_ks_increment=5.0,
        other_continuation=None,
    ):
        self.obj_list = obj_list
        self.start_num = start_num
        self.every = every
        self.rho_ks_init = rho_ks_init
        self.rho_ks_max = rho_ks_max
        self.rho_ks_increment = rho_ks_increment
        self.other_continuation = other_continuation
        self.rho_ks = self.rho_ks_init

    def __call__(self, it_num):
        if it_num >= self.start_num:
            count = (it_num - self.start_num) // self.every
            rho_ks = min(
                self.rho_ks_init + self.rho_ks_increment * count, self.rho_ks_max
            )
            if self.rho_ks != rho_ks:
                print(
                    f"[continuation] iter {it_num}: rho_ks {self.rho_ks:g} -> {rho_ks:g}"
                )
                self.rho_ks = rho_ks
                for obj in self.obj_list:
                    obj.parameters["rho_ks"] = rho_ks

        if self.other_continuation is not None:
            self.other_continuation(it_num)


if __name__ == "__main__":
    # Set arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--build",
        dest="build",
        action="store_true",
        default=False,
        help="Enable building",
    )
    parser.add_argument(
        "--generate_mesh",
        dest="generate_mesh",
        action="store_true",
        default=False,
        help="Generate the mesh",
    )
    args = parser.parse_args()

    if args.generate_mesh:
        generate_mesh()

    prefix = "./lbracket_results/"
    mesh = Mesh("lbracket.inp")
    targets = ["SURFACE1"]
    lines = ["LINE6"]  # Fixed boundary condition
    traction_lines = ["LINE3"]  # Boundary for the traction load

    # Create the filter
    filter_amigo_model, filter_problem = create_filter(mesh, targets, args.build, R=4.0)

    # Create the stress analysis
    elasticity_amigo_model, elasticity_problem = create_plane_stress(
        mesh,
        targets,
        lines,
        traction_lines,
        traction_potential,
        build=args.build,
        project=True,
    )

    # Create the von Mises stress model
    stress_amigo_model, stress_problem = create_plane_stress_von_mises(
        mesh, targets, build=args.build, allowable=120.0, project=True
    )

    # Create the volume output
    volume_amigo_model, volume_problem = create_volume_output(
        mesh, targets, build=args.build, project=True
    )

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
        elasticity_amigo_model,
        "elasticity",
        data_names=["data.rho"],
        output_names={"soln.u": "soln.u", "soln.v": "soln.v"},
        sub_analyses=[filter_flume],
    )

    # Construct the Flume node that outputs the volume
    stress_flume = AmigoOutput(
        stress_amigo_model,
        "stress",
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
        rho_ks=50.0,
        ks_mode="max",
    )

    # Construct the System for the stress minimization problem with a volume constraint
    system = System(
        "system", top_level_analysis_list=[volume_flume, aggregation], log_prefix=prefix
    )

    # Graph the networ,
    system.graph_network("lbracket")

    # Set the objective as the maximum stress
    objective_name = "aggregation.ks_approx"
    system.declare_objective(global_obj_name=objective_name, obj_scale=1.0)

    L = 100
    h = 40
    volume = 2 * h * L - h**2
    target_volume = 0.3 * volume

    # Set the constraint on the volume
    volume_name = "output.outputs.volume[0]"
    system.declare_constraints(
        global_con_name={volume_name: {"direction": "leq", "rhs": target_volume}}
    )

    # Declare the design variables
    design_name = "filter.data.xdv"
    system.declare_design_vars(global_var_name={design_name: {"lb": 1e-6, "ub": 1.0}})

    beta0 = 1.0
    eta = 0.5
    beta_continuation = BetaContinuation(
        [elasticity_amigo_model, stress_amigo_model, volume_amigo_model],
        beta0=beta0,
        beta_max=8.0,
        factor=2.0,
        start_num=100,
        every=25,
        eta=eta,
    )

    continuation = KSContinuation(
        [aggregation],
        start_num=100,
        every=10,
        rho_ks_init=50.0,
        rho_ks_max=150.0,
        rho_ks_increment=10.0,
        other_continuation=beta_continuation,
    )

    visualizer = DesignVisualizer(
        filter_problem,
        filter_amigo_model,
        filter_flume,
        every=10,
        live=False,
        save_dir=prefix,
        project_fn=beta_continuation.project,
    )

    # Construct the interface
    interface = FlumeParOptInterface(
        flume_sys=system, update=continuation, callback=visualizer
    )
    options = interface.get_paropt_default_options(prefix)
    options["algorithm"] = "mma"
    options["mma_max_iterations"] = 250

    # Perform the optimization
    result = interface.optimize_system(options=options, check_gradients=False)

    x_flume = filter_amigo_model.create_vector()
    x_flume["soln.rho"] = filter_flume.outputs["data.rho"].value

    stress = stress_flume.outputs["output.vonMises"].value

    grid = build_cell_grid(elasticity_problem, "stress", stress, domains=targets)
    grid.plot(scalars="stress", cmap="coolwarm", show_edges=False)

    # grid = build_grid(filter_problem, "rho", x_flume)
    # grid.plot(scalars="rho", cmap="coolwarm", show_edges=False)
