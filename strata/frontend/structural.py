def spawn_entity(*_components):
    raise RuntimeError("strata.spawn_entity is only valid inside ECS device/map systems")


def destroy_entity():
    raise RuntimeError("strata.destroy_entity is only valid inside ECS device/map systems")


def add_component(*_components):
    raise RuntimeError("strata.add_component is only valid inside ECS device/map systems")


def remove_component(*_component_types):
    raise RuntimeError("strata.remove_component is only valid inside ECS device/map systems")
