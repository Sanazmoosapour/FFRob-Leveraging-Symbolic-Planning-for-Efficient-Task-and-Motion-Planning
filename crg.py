import numpy as np
from collections import defaultdict
from utils import is_path_clear

class CRG:
    def __init__(self, world, num_samples=60):
        self.world = world
        self.nodes = []
        self.edges = defaultdict(list)
        self.cache = {}
        self.num_samples = num_samples
        self._generate_nodes()
        self.connect_nearby()
    
    def _generate_nodes(self):
        base = [[2,2], [3,5], [5,5], [7,5], [8,5], [8,8], [8,2], [3,8], [5,8]]
        for p in base:
            self.add_node(p)
        
        for goal_pos in self.world.goals.values():
            self.add_node(goal_pos)
            for dx in [-1.2, -0.6, 0, 0.6, 1.2]:
                for dy in [-1.2, -0.6, 0, 0.6, 1.2]:
                    self.add_node(goal_pos + np.array([dx, dy]))
        
        for _ in range(self.num_samples):
            x = np.random.uniform(1.0, 9.0)
            y = np.random.uniform(1.0, 9.0)
            self.add_node([x, y])
    
    def add_node(self, pos):
        pos = np.array(pos).flatten()
        for i, p in enumerate(self.nodes):
            if np.linalg.norm(p - pos) < 0.35:
                return i
        self.nodes.append(pos)
        return len(self.nodes) - 1
    
    def connect_nearby(self):
        for i in range(len(self.nodes)):
            for j in range(i+1, len(self.nodes)):
                dist = np.linalg.norm(self.nodes[i] - self.nodes[j])
                if dist < 2.5: 
                    self.edges[i].append(j)
                    self.edges[j].append(i)
    
    def is_reachable(self, from_pos, to_pos, holding=None):
        from_idx = self.add_node(from_pos)
        to_idx = self.add_node(to_pos)
        
        key = (from_idx, to_idx, str(holding), tuple(sorted(self.world.objects.keys())))
        if key in self.cache:
            return self.cache[key]
        
        reachable = is_path_clear(self.world, from_pos, to_pos)
        self.cache[key] = reachable
        return reachable