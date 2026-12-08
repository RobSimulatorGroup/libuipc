#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/stable_neo_hookean.h>
#include <uipc/core/solver_diagnostics_feature.h>
#include <cmath>

TEST_CASE("94_strict_pcg_iteration_limit_preserves_residual", "[solver_failure]")
{
    using namespace uipc;
    using namespace uipc::core;
    using namespace uipc::geometry;
    using namespace uipc::constitution;

    // Drive the pinned cube's PCG solve to its iteration limit.
    constexpr Float tolerance = 1e-280;
    auto config = Scene::default_config();
    config["contact"]["enable"]               = false;
    config["extras"]["strict_mode"]["enable"] = true;
    config["linear_system"]["solver"]         = "fused_pcg";
    config["linear_system"]["use_cuda_graph"] = 1;
    config["linear_system"]["tol_rate"]       = tolerance;

    Engine engine{"cuda", AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE)};
    World  world{engine};
    Scene  scene{config};
    auto cube = SimplicialComplexIO{}.read(
        fmt::format("{}cube.msh", AssetDir::tetmesh_path()));
    label_surface(cube);
    label_triangle_orient(cube);
    StableNeoHookean material;
    material.apply_to(cube, ElasticModuli::youngs_poisson(1e6, 0.499), 1000.0);
    view(*cube.vertices().find<IndexT>(builtin::is_fixed))[0] = 1;
    scene.objects().create("pinned cube")->geometries().create(cube);

    world.init(scene);
    REQUIRE(world.is_valid());
    auto feature = world.features().find<SolverDiagnosticsFeature>();
    REQUIRE(feature != nullptr);
    world.advance();
    REQUIRE_FALSE(world.is_valid());
    const auto diagnostics = feature->diagnostics();
    REQUIRE(diagnostics.failure_kind == SolverFailureKind::LinearSystemLimit);
    REQUIRE_FALSE(diagnostics.linear_system_converged);
    REQUIRE(diagnostics.pcg_iterations_last > 0);
    INFO(fmt::format("PCG relative residual {:e}, tolerance {:e}",
                     diagnostics.pcg_relative_residual, tolerance));
    REQUIRE(std::isfinite(diagnostics.pcg_relative_residual));
    REQUIRE(diagnostics.pcg_relative_residual > tolerance);
}
