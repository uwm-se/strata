import numpy as np


class EntityIndex:
    def __init__(self, initial_capacity=1024):
        self.generation = np.zeros(initial_capacity, dtype=np.uint32)
        self.archetype_id = np.full(initial_capacity, -1, dtype=np.int32)
        self.row = np.full(initial_capacity, -1, dtype=np.int32)
        self.alive = np.zeros(initial_capacity, dtype=np.uint8)
        self.free = list(range(initial_capacity - 1, -1, -1))

    def alloc(self):
        if not self.free:
            self._grow()
        eid = self.free.pop()
        self.alive[eid] = 1
        return eid

    def set_location(self, eid: int, archetype_id: int, row: int):
        self.archetype_id[eid] = archetype_id
        self.row[eid] = row

    def is_alive(self, eid: int):
        return 0 <= eid < len(self.alive) and self.alive[eid] == 1

    def get_location(self, eid: int):
        return int(self.archetype_id[eid]), int(self.row[eid])

    def release(self, eid: int):
        if not self.is_alive(eid):
            raise ValueError(f"Entity {eid} is not alive")
        self.alive[eid] = 0
        self.archetype_id[eid] = -1
        self.row[eid] = -1
        self.generation[eid] += 1
        self.free.append(eid)

    def _grow(self):
        old = len(self.generation)
        new = old * 2
        self.generation = np.resize(self.generation, new)
        self.archetype_id = np.resize(self.archetype_id, new)
        self.row = np.resize(self.row, new)
        self.alive = np.resize(self.alive, new)
        self.generation[old:new] = 0
        self.archetype_id[old:new] = -1
        self.row[old:new] = -1
        self.alive[old:new] = 0
        self.free.extend(range(new - 1, old - 1, -1))
