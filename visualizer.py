import pygame

class Visualizer:
    def __init__(self, world, scale=60):
        self.world = world
        self.scale = scale

        pygame.init()

        self.screen = pygame.display.set_mode(
            (world.width * scale, world.height * scale)
        )

        pygame.display.set_caption("FFRob Simple - 2D Simulator")
        self.clock = pygame.time.Clock()

    def world_to_screen(self, pos):
        return (
            int(pos[0] * self.scale),
            int(pos[1] * self.scale)
        )

    def draw_crg(self, crg):
        for i, neighbors in crg.edges.items():

            p1 = crg.nodes[i]

            for j in neighbors:

                p2 = crg.nodes[j]

                pygame.draw.line(
                    self.screen,
                    (120,120,120),
                    self.world_to_screen(p1),
                    self.world_to_screen(p2),
                    1
                )

        for node in crg.nodes:

            pygame.draw.circle(
                self.screen,
                (0,200,255),
                self.world_to_screen(node),
                5
            )

    def draw(self, planner):

        self.screen.fill((240,240,240))

        self.draw_crg(planner.crg)

        for name, obj in self.world.objects.items():

            x, y = obj['pos']
            w, h = obj['size']

            rect = pygame.Rect(
                (x - w/2) * self.scale,
                (y - h/2) * self.scale,
                w * self.scale,
                h * self.scale
            )

            pygame.draw.rect(self.screen, obj['color'], rect)
            pygame.draw.rect(self.screen, (0,0,0), rect, 2)

        rx, ry = self.world.robot_pos

        pygame.draw.circle(
            self.screen,
            (0,0,255),
            self.world_to_screen([rx, ry]),
            15
        )

        pygame.display.flip()

        self.clock.tick(30)