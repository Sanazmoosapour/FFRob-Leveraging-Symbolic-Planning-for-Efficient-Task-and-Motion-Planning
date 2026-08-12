import pygame
import numpy as np


class Visualizer:
    def __init__(self, world, scale=60):
        self.world = world
        self.scale = scale

        pygame.init()

        self.screen = pygame.display.set_mode(
            (world.width * scale, world.height * scale)
        )

        pygame.display.set_caption("FFRob - EAS + CRG + RPG (2D Manipulator)")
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
                    (120, 120, 120),
                    self.world_to_screen(p1),
                    self.world_to_screen(p2),
                    1
                )
        for node in crg.nodes:
            pygame.draw.circle(
                self.screen,
                (0, 200, 255),
                self.world_to_screen(node),
                5
            )

    def draw_tables(self):
        for name, table in self.world.tables.items():
            x, y = table.pos
            w, h = table.w, table.h
            rect = pygame.Rect(
                (x - w / 2) * self.scale,
                (y - h / 2) * self.scale,
                w * self.scale,
                h * self.scale
            )
            pygame.draw.rect(self.screen, table.color, rect)
            pygame.draw.rect(self.screen, (0, 0, 0), rect, 2)
            font = pygame.font.SysFont(None, 18)
            label = font.render(name, True, (0, 0, 0))
            self.screen.blit(label, (x * self.scale - label.get_width() // 2,
                                     y * self.scale - label.get_height() // 2))

    def draw_arm(self):
        base = self.world.robot_pos
        arm = self.world.arm
        elbow, wrist = arm.fk(base)
        base_pt = self.world_to_screen(base)
        elbow_pt = self.world_to_screen(elbow)
        wrist_pt = self.world_to_screen(wrist)
        pygame.draw.line(self.screen, (150, 60, 0), base_pt, elbow_pt, 6)
        pygame.draw.line(self.screen, (200, 120, 40), elbow_pt, wrist_pt, 5)
        pygame.draw.circle(self.screen, (100, 40, 0), base_pt, 6)
        pygame.draw.circle(self.screen, (50, 50, 50), elbow_pt, 4)
        pygame.draw.circle(self.screen, (50, 50, 50), wrist_pt, 4)

    def draw(self, planner):
        self.screen.fill((240, 240, 240))

        self.draw_tables()
        self.draw_crg(planner.crg)

        for name, obj in self.world.objects.items():
            x, y = obj['pos']
            w, h = obj['size']

            rect = pygame.Rect(
                (x - w / 2) * self.scale,
                (y - h / 2) * self.scale,
                w * self.scale,
                h * self.scale
            )

            pygame.draw.rect(self.screen, obj['color'], rect)
            pygame.draw.rect(self.screen, (0, 0, 0), rect, 2)

        # Draw goals
        for name, gpos in self.world.goals.items():
            gx, gy = gpos
            rect = pygame.Rect(
                (gx - 0.4) * self.scale,
                (gy - 0.4) * self.scale,
                0.8 * self.scale,
                0.8 * self.scale
            )
            pygame.draw.rect(self.screen, (0, 180, 0), rect, 3)
            font = pygame.font.SysFont(None, 18)
            label = font.render(name + "*", True, (0, 130, 0))
            self.screen.blit(label, (gx * self.scale + 8, gy * self.scale + 8))

        # If holding, place the object at the wrist and draw it in the gripper
        if self.world.holding is not None:
            base = self.world.robot_pos
            _, wrist = self.world.arm.fk(base)
            hx, hy = wrist
            wpt = self.world_to_screen(wrist)
            color = self.world.holding_color
            pygame.draw.rect(
                self.screen, color,
                (wpt[0] - 12, wpt[1] - 12, 24, 24)
            )
            pygame.draw.rect(self.screen, (0, 0, 0),
                             (wpt[0] - 12, wpt[1] - 12, 24, 24), 2)

        self.draw_arm()

        rx, ry = self.world.robot_pos
        pygame.draw.circle(
            self.screen,
            (0, 0, 255),
            self.world_to_screen([rx, ry]),
            15
        )

        pygame.display.flip()

        self.clock.tick(30)

    def close(self):
        pygame.quit()