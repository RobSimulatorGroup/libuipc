#include <fmt/ranges.h>
#include <contact_system/contact_exporter_manager.h>
#include <contact_system/contact_system_feature.h>
#include <contact_system/contact_exporter.h>
#include <dytopo_effect_system/global_dytopo_effect_manager.h>
#include <sim_engine.h>

namespace uipc::backend::cuda
{
REGISTER_SIM_SYSTEM(ContactExporterManager);

void ContactExporterManager::do_build()
{
    m_dytopo_effect_manager = find<GlobalDyTopoEffectManager>();
    auto overrider = std::make_shared<ContactSystemFeatureOverrider>(this);
    auto feature   = std::make_shared<core::ContactSystemFeature>(overrider);
    features().insert(feature);

    on_init_scene([&] { init(); });
}

void ContactExporterManager::invalidate_after_replay() noexcept
{
    m_replayed_frame     = engine().frame();
    m_replay_invalidated = true;
}

void ContactExporterManager::init()
{
    auto exporters = m_contact_exporters.view();
    m_contact_prim_types.resize(exporters.size());

    for(auto&& [i, exporter] : enumerate(exporters))
    {
        auto prim_type = std::string{exporter->prim_type()};
        auto it        = m_exporter_map.find(prim_type);
        if(it != m_exporter_map.end())
        {
            logger::warn("Contact exporter for primitive type '{}'<{}> already exists, overwriting with <{}>.",
                         prim_type,
                         it->second->name(),
                         exporter->name());
            it->second = exporter;
        }
        else
        {
            m_exporter_map.emplace(prim_type, exporter);
        }

        m_contact_prim_types[i] = prim_type;
    }
}

void ContactExporterManager::restore_after_replay()
{
    if(!m_replay_invalidated)
        return;
    // Replay reassembles earlier frames into the exporters' shared buffers.
    // Restore their live-frame values only when queried. A subsequent
    // completed advance already rebuilt these buffers.
    if(m_replayed_frame == engine().frame())
    {
        UIPC_ASSERT(m_dytopo_effect_manager,
                    "Contact diagnostics require the DyTopo manager");
        GlobalDyTopoEffectManager::ComputeDyTopoEffectInfo info;
        m_dytopo_effect_manager->compute_dytopo_effect(info);
        m_gradients_advance_generation = engine().advance_generation();
        m_hessians_advance_generation  = engine().advance_generation();
    }
    m_replay_invalidated = false;
}

void ContactExporterManager::refresh_contact_gradients()
{
    if(!engine().frame_completed() || !m_dytopo_effect_manager)
        return;
    restore_after_replay();
    if(m_gradients_advance_generation != engine().advance_generation())
    {
        // The last Newton step advances positions after compute_dytopo_effect(),
        // so when Newton converges in 1 iteration the cached frictional gradient
        // still reflects x == x_prev (zero slip). Refresh contact gradients once
        // per completed advance at the converged end-of-frame positions.
        GlobalDyTopoEffectManager::ComputeDyTopoEffectInfo info;
        info.gradient_only(true);
        info.component_flags(EnergyComponentFlags::Contact);
        m_dytopo_effect_manager->compute_dytopo_effect(info);
        m_gradients_advance_generation = engine().advance_generation();
    }
}

void ContactExporterManager::refresh_contact_hessians()
{
    if(!engine().frame_completed() || !m_dytopo_effect_manager)
        return;
    restore_after_replay();
    if(m_hessians_advance_generation != engine().advance_generation())
    {
        // Always evaluate end-of-frame contact Hessians independently of
        // whether contact gradients were queried earlier on this frame.
        GlobalDyTopoEffectManager::ComputeDyTopoEffectInfo info;
        info.component_flags(EnergyComponentFlags::Contact);
        m_dytopo_effect_manager->compute_dytopo_effect(info);
        m_hessians_advance_generation  = engine().advance_generation();
        m_gradients_advance_generation = engine().advance_generation();
    }
}

void ContactExporterManager::get_contact_energy(std::string_view    prim_type,
                                                geometry::Geometry& prim_energy)
{
    auto exporter = prepare_export(prim_type, prim_energy);
    if(!exporter)
        return;
    exporter->contact_energy(prim_type, prim_energy);
}

void ContactExporterManager::get_contact_gradient(std::string_view    prim_type,
                                                  geometry::Geometry& prim_grad)
{
    auto exporter = prepare_export(prim_type, prim_grad);
    if(!exporter)
        return;
    refresh_contact_gradients();
    exporter->contact_gradient(prim_type, prim_grad);
}

void ContactExporterManager::get_contact_hessian(std::string_view    prim_type,
                                                 geometry::Geometry& prim_hess)
{
    auto exporter = prepare_export(prim_type, prim_hess);
    if(!exporter)
        return;
    refresh_contact_hessians();
    exporter->contact_hessian(prim_type, prim_hess);
}

core::ContactGradientDeviceView ContactExporterManager::get_contact_gradient_device_view(std::string_view prim_type)
{
    auto it = m_exporter_map.find(std::string{prim_type});
    if(it == m_exporter_map.end())
    {
        logger::warn(R"(Contact exporter for primitive type '{}' not found
Supported types are: [{}])",
                     prim_type,
                     fmt::join(m_contact_prim_types, ", "));
        return {};
    }
    if(!engine().frame_completed())
    {
        // Checkpoints restore simulation state without a completed advance.
        // Return an empty-but-supported view so device exporters never read
        // stale contact gradients left over from a rolled-back frame.
        auto view = it->second->contact_gradient_device_view(prim_type);
        if(!view.supported)
            return view;
        return {backend::BufferView{0,
                                    0,
                                    0,
                                    view.vertex_indices.element_size(),
                                    view.vertex_indices.element_stride(),
                                    view.vertex_indices.backend()},
                backend::BufferView{0,
                                    0,
                                    0,
                                    view.gradients.element_size(),
                                    view.gradients.element_stride(),
                                    view.gradients.backend()},
                true};
    }
    refresh_contact_gradients();
    return it->second->contact_gradient_device_view(prim_type);
}

vector<std::string> ContactExporterManager::get_contact_primitive_types() const
{
    return m_contact_prim_types;
}

void ContactExporterManager::add_exporter(ContactExporter* exporter)
{
    UIPC_ASSERT(exporter, "Exporter must not be null");
    check_state(SimEngineState::BuildSystems, "add_exporter");
    m_contact_exporters.register_sim_system(*exporter);
}

ContactExporter* ContactExporterManager::prepare_export(std::string_view prim_type,
                                                        geometry::Geometry& geo)
{
    auto it = m_exporter_map.find(std::string{prim_type});
    if(it != m_exporter_map.end())
    {
        _create_prim_type_on_geo(prim_type, geo);
        if(engine().frame_completed())
        {
            restore_after_replay();
            return it->second;
        }

        // Checkpoints restore the simulation state. Contact diagnostics are
        // populated by a completed advance.
        geo.instances().resize(0);
        return nullptr;
    }
    else
    {
        logger::warn(R"(Contact exporter for primitive type '{}' not found
Supported types are: [{}])",
                     prim_type,
                     fmt::join(m_contact_prim_types, ", "));

        return nullptr;
    }
}

void ContactExporterManager::_create_prim_type_on_geo(std::string_view prim_type_v,
                                                      geometry::Geometry& geo)
{
    auto prim_type = geo.meta().find<std::string>("prim_type");
    if(!prim_type)
    {
        prim_type = geo.meta().create<std::string>("prim_type");
    }
    view(*prim_type)[0] = prim_type_v;
}
}  // namespace uipc::backend::cuda
