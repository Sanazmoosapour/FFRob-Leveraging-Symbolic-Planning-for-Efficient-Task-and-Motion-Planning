import numpy as np
from collections import defaultdict
from utils import is_path_clear

class CRG:
    def __init__(self, world, num_samples=80):
        self.world = world
        self.nodes = []
        self.edges = defaultdict(list)
        self.cache = {}
        self._generate_nodes(num_samples)
        self.connect_nearby()
    
    def _generate_nodes(self, num_samples):
        base = [[2,2], [4,4], [6,4], [8,4], [8,7], [8,2], [3,8], [5,8], [7,8]]
        for p in base:
            self.add_node(p)
        
        for goal_pos in self.world.goals.values():
            self.add_node(goal_pos)
            for dx in [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5]:
                for dy in [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5]:
                    self.add_node(goal_pos + np.array([dx, dy]))
        
        for _ in range(num_samples):
            x = np.random.uniform(0.8, 9.2)
            y = np.random.uniform(0.8, 9.2)
            self.add_node([x, y])

        for name, obj in self.world.objects.items():
            pos = obj['pos']
            offsets = [[1.2, 0], [-1.2, 0], [0, 1.2], [0, -1.2], [1.1, 1.1], [-1.1, -1.1]]
            for off in offsets:
                self.add_node(pos + np.array(off))

        for name, goal_pos in self.world.goals.items():
            self.add_node(goal_pos) # 
    
    def add_node(self, pos):
        pos = np.array(pos).flatten()
        for i, p in enumerate(self.nodes):
            if np.linalg.norm(p - pos) < 0.4:
                return i
        self.nodes.append(pos)
        return len(self.nodes) - 1
    
    def connect_nearby(self):
        for i in range(len(self.nodes)):
            for j in range(i+1, len(self.nodes)):
                if np.linalg.norm(self.nodes[i] - self.nodes[j]) < 3.0:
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