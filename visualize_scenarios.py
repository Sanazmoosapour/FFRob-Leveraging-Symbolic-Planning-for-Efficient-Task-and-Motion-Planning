from world import World
from visualizer import Visualizer
from actions import Move, Pick, Place
from state import State
from planner import Planner
import pygame
import numpy as np
import time


def draw_goals(vis, world, goals):
    for name, goal_pos in goals.items():
        x, y = goal_pos
        cx, cy = vis.world_to_screen(goal_pos)
        pygame.draw.circle(vis.screen, (0, 0, 0), (cx, cy), 22, 2)
        font = pygame.font.SysFont(None, 20)
        label = font.render(name, True, (0, 0, 0))
        vis.screen.blit(label, (cx - label.get_width() // 2, cy - 28))
        target_rect = pygame.Rect(
            (x - 0.4) * vis.scale, (y - 0.4) * vis.scale,
            0.8 * vis.scale, 0.8 * vis.scale
        )
        pygame.draw.rect(vis.screen, (0, 180, 0), target_rect, 3)


def draw_scenario_title(vis, title, step_info=""):
    font = pygame.font.SysFont(None, 28)
    surf = font.render(title, True, (0, 0, 0))
    vis.screen.blit(surf, (10, 10))
    if step_info:
        font2 = pygame.font.SysFont(None, 22)
        surf2 = font2.render(step_info, True, (50, 50, 50))
        vis.screen.blit(surf2, (10, 42))


def draw_plan_legend(vis, plan, current_step=-1):
    font = pygame.font.SysFont(None, 18)
    y_start = vis.world.height * vis.scale - 20 - min(len(plan), 20) * 20
    for i, a in enumerate(plan):
        if a.name == "Move":
            text = f"  Move to {np.round(a.bindings['to_config'], 1)}"
        elif a.name == "Pick":
            text = f"  Pick {a.bindings['obj']}"
        elif a.name == "Place":
            text = f"  Place {a.bindings['obj']} at {np.round(a.bindings['pose'], 1)}"
        else:
            text = str(a)
        color = (0, 180, 0) if i == current_step else (80, 80, 80)
        if i == current_step:
            color = (255, 0, 0)
        surf = font.render(f"{'→' if i == current_step else ' '} {i+1:02d}. {text}", True, color)
        vis.screen.blit(surf, (10, y_start + i * 20))


def run_scenario_visual(title, tables, objects_setup, robot_start, goals,
                        num_samples=60):
    world = World()
    world.robot_pos = np.array(robot_start)
    world.goals = goals
    for tname, (x, y, w, h) in tables.items():
        world.add_table(tname, x, y, w, h)
    for obj_data in objects_setup:
        world.add_object(*obj_data)

    vis = Visualizer(world)
    planner = Planner(world, num_samples=num_samples)
    start_state = State.from_world(world.robot_pos, world.holding, world.objects)

    plan = planner.solve(start_state)
    if not plan:
        vis.screen.fill((240, 240, 240))
        draw_scenario_title(vis, title, "No plan found!")
        pygame.display.flip()
        time.sleep(2)
        vis.close()
        return

    world2 = World()
    world2.robot_pos = np.array(robot_start)
    world2.goals = goals
    for tname, (x, y, w, h) in tables.items():
        world2.add_table(tname, x, y, w, h)
    for obj_data in objects_setup:
        world2.add_object(*obj_data)

    vis.world = world2

    print(f"\n▶ Visualizing: {title}")
    print(f"  Plan has {len(plan)} steps")

    running = True

    for step_idx, action in enumerate(plan):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
        if not running:
            break

        vis.screen.fill((240, 240, 240))
        vis.draw_tables()
        draw_crg_light(vis, planner.crg)
        draw_goals(vis, world2, goals)

        for name, obj in world2.objects.items():
            x, y = obj['pos']
            w, h = obj['size']
            rect = pygame.Rect(
                (x - w / 2) * vis.scale, (y - h / 2) * vis.scale,
                w * vis.scale, h * vis.scale
            )
            pygame.draw.rect(vis.screen, obj['color'], rect)
            pygame.draw.rect(vis.screen, (0, 0, 0), rect, 2)

        draw_scenario_title(vis, title, f"Step {step_idx + 1}/{len(plan)}")
        draw_plan_legend(vis, plan, step_idx)

        # Draw arm + held object before applying the action
        vis.draw_arm()
        if world2.holding is not None:
            _, wrist = world2.arm.fk(world2.robot_pos)
            wpt = vis.world_to_screen(wrist)
            color = world2.holding_color
            pygame.draw.rect(vis.screen, color, (wpt[0] - 12, wpt[1] - 12, 24, 24))
            pygame.draw.rect(vis.screen, (0, 0, 0), (wpt[0] - 12, wpt[1] - 12, 24, 24), 2)

        rx, ry = world2.robot_pos
        pygame.draw.circle(vis.screen, (0, 0, 255), vis.world_to_screen([rx, ry]), 15)

        pygame.display.flip()

        if action.name == "Move":
            path = action.bindings.get('path', None)
            act = Move(action.bindings['to_config'], crg=planner.crg, path=path)
            act.apply(world2)
        elif action.name == "Pick":
            arm_q = action.bindings.get('arm_q', None)
            act = Pick(action.bindings['obj'], arm_q=arm_q)
            act.apply(world2)
        elif action.name == "Place":
            arm_q = action.bindings.get('arm_q', None)
            act = Place(action.bindings['obj'],
                        action.bindings['pose'],
                        arm_q=arm_q)
            act.apply(world2)

        time.sleep(0.4)

    vis.screen.fill((240, 240, 240))
    vis.draw_tables()
    draw_crg_light(vis, planner.crg)
    draw_goals(vis, world2, goals)
    for name, obj in world2.objects.items():
        x, y = obj['pos']
        w, h = obj['size']
        rect = pygame.Rect(
            (x - w / 2) * vis.scale, (y - h / 2) * vis.scale,
            w * vis.scale, h * vis.scale
        )
        pygame.draw.rect(vis.screen, obj['color'], rect)
        pygame.draw.rect(vis.screen, (0, 0, 0), rect, 2)
    vis.draw_arm()
    rx, ry = world2.robot_pos
    pygame.draw.circle(vis.screen, (0, 0, 255), vis.world_to_screen([rx, ry]), 15)
    font = pygame.font.SysFont(None, 36)
    done_surf = font.render("ALL GOALS ACHIEVED!", True, (0, 180, 0))
    vis.screen.blit(done_surf, (
        vis.world.width * vis.scale // 2 - done_surf.get_width() // 2,
        80
    ))
    draw_scenario_title(vis, title + " — COMPLETE")
    pygame.display.flip()

    print("  ✓ Scenario complete — advancing in 3s...")
    wait_for_key(vis)
    vis.close()


def draw_crg_light(vis, crg):
    for i, neighbors in crg.edges.items():
        p1 = crg.nodes[i]
        for j in neighbors:
            if j > i:
                p2 = crg.nodes[j]
                pygame.draw.line(vis.screen, (200, 200, 200),
                                 vis.world_to_screen(p1), vis.world_to_screen(p2), 1)


def wait_for_key(vis, timeout=3.0):
    waiting = True
    start = time.time()
    while waiting and (time.time() - start) < timeout:
        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.KEYDOWN):
                waiting = False
        pygame.time.wait(50)


TABLES = {
    "Table A": (3.0, 5.0, 2.0, 4.0),
    "Table B": (8.0, 5.0, 2.0, 4.0),
}


if __name__ == "__main__":
    pygame.init()

    # Scenario 1: Baseline
    run_scenario_visual(
        "1 — Baseline (no blocking)",
        TABLES,
        [
            ("red", 3, 4, 0.8, 0.8, (255, 80, 80), "Table A"),
            ("green", 3, 5, 0.8, 0.8, (80, 255, 80), "Table A"),
            ("blue", 3, 6, 0.8, 0.8, (80, 80, 255), "Table A"),
        ],
        (2.0, 8.0),
        {"red": np.array([8.0, 4.0]), "green": np.array([8.0, 5.0]), "blue": np.array([8.0, 6.0])},
        num_samples=60,
    )

    # Scenario 2: Goal blocking
    run_scenario_visual(
        "2 — Goal blocking: Green sits on Red's goal on Table B",
        TABLES,
        [
            ("red", 3, 4, 0.8, 0.8, (255, 80, 80), "Table A"),
            ("green", 8, 4, 0.8, 0.8, (80, 255, 80), "Table B"),
            ("blue", 3, 6, 0.8, 0.8, (80, 80, 255), "Table A"),
        ],
        (2.0, 8.0),
        {"red": np.array([8.0, 4.0]), "green": np.array([8.0, 6.0]), "blue": np.array([8.0, 5.0])},
        num_samples=100,
    )

    # Scenario 3: Path blocking
    run_scenario_visual(
        "3 — Path blocking: Green blocks central corridor",
        TABLES,
        [
            ("red", 3, 4, 0.8, 0.8, (255, 80, 80), "Table A"),
            ("green", 5, 5, 0.8, 0.8, (80, 255, 80), None),
            ("blue", 3, 6, 0.8, 0.8, (80, 80, 255), "Table A"),
        ],
        (2.0, 8.0),
        {"red": np.array([8.0, 4.0]), "green": np.array([8.0, 6.0]), "blue": np.array([8.0, 5.0])},
        num_samples=100,
    )

    # Scenario 4: Double blocking
    run_scenario_visual(
        "4 — Double blocking: two objects occupy Table B goals",
        TABLES,
        [
            ("red", 3, 4, 0.8, 0.8, (255, 80, 80), "Table A"),
            ("green", 8, 4, 0.8, 0.8, (80, 255, 80), "Table B"),
            ("blue", 8, 6, 0.8, 0.8, (80, 80, 255), "Table B"),
        ],
        (2.0, 8.0),
        {"red": np.array([8.0, 4.0]), "green": np.array([8.0, 5.0]), "blue": np.array([8.0, 6.0])},
        num_samples=120,
    )

    pygame.quit()
    print("All scenarios visualized!")