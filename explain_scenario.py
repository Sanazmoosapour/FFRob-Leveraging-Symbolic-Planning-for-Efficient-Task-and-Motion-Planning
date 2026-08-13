import pygame
import numpy as np
import sys
import math

from world import World
from state import State
from planner import Planner
from crg import CRG
from actions import Move, Pick, Place
from heuristic import FFRobHeuristic
import rpg
from rpg import ground_actions

# ==============================================================================
# تنظیمات Pygame و پنجره داشبورد عریض
# ==============================================================================
pygame.init()
pygame.font.init()

SCALE = 62
WORLD_W, WORLD_H = 10, 10
DASHBOARD_W = 680
SCREEN_W = WORLD_W * SCALE + DASHBOARD_W  # 620 + 680 = 1300px
SCREEN_H = WORLD_H * SCALE + 120          # 620 + 120 = 740px

screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
pygame.display.set_caption("FFRob Deep-Analytics Dashboard: Dynamic RPG Recomputation Engine")
clock = pygame.time.Clock()

FONT_TITLE = pygame.font.SysFont("arial", 17, bold=True)
FONT_HEADER = pygame.font.SysFont("arial", 13, bold=True)
FONT_BODY = pygame.font.SysFont("arial", 13)
FONT_MONO = pygame.font.SysFont("courier", 12, bold=True)
FONT_SMALL = pygame.font.SysFont("arial", 11)


def world_to_screen(pos):
    return int(pos[0] * SCALE), int(pos[1] * SCALE)


# ==============================================================================
# توابع رسم محیط ۲بعدی و اشیاء
# ==============================================================================
def draw_world_base(world):
    pygame.draw.rect(screen, (240, 242, 246), (0, 0, WORLD_W * SCALE, WORLD_H * SCALE))

    # میزها
    for tname, table in world.tables.items():
        x, y = table.pos
        w, h = table.w, table.h
        rect = pygame.Rect((x - w/2) * SCALE, (y - h/2) * SCALE, w * SCALE, h * SCALE)
        pygame.draw.rect(screen, table.color, rect)
        pygame.draw.rect(screen, (70, 70, 70), rect, 2)
        lbl = FONT_HEADER.render(tname, True, (0, 0, 0))
        screen.blit(lbl, (x * SCALE - lbl.get_width() // 2, y * SCALE - lbl.get_height() // 2))

    # هدف‌ها
    for gname, gpos in world.goals.items():
        gx, gy = gpos
        rect = pygame.Rect((gx - 0.4) * SCALE, (gy - 0.4) * SCALE, 0.8 * SCALE, 0.8 * SCALE)
        pygame.draw.rect(screen, (0, 180, 0), rect, 2, border_radius=4)
        lbl = FONT_SMALL.render(f"Goal:{gname}", True, (0, 120, 0))
        screen.blit(lbl, (gx * SCALE - 22, gy * SCALE + 26))


def draw_objects(world, ghosts=None):
    for name, obj in world.objects.items():
        x, y = obj['pos']
        w, h = obj['size']
        rect = pygame.Rect((x - w/2) * SCALE, (y - h/2) * SCALE, w * SCALE, h * SCALE)
        pygame.draw.rect(screen, obj['color'], rect)
        pygame.draw.rect(screen, (0, 0, 0), rect, 2)
        lbl = FONT_SMALL.render(name, True, (255, 255, 255))
        screen.blit(lbl, (x * SCALE - lbl.get_width()//2, y * SCALE - lbl.get_height()//2))

    if ghosts:
        for g_pos, g_color, g_name in ghosts:
            gx, gy = g_pos
            s = pygame.Surface((0.8 * SCALE, 0.8 * SCALE), pygame.SRCALPHA)
            r, g, b = g_color
            s.fill((r, g, b, 100))
            pygame.draw.rect(s, (0, 0, 0, 180), (0, 0, 0.8 * SCALE, 0.8 * SCALE), 2)
            screen.blit(s, ((gx - 0.4) * SCALE, (gy - 0.4) * SCALE))
            lbl = FONT_SMALL.render(f"{g_name}(s+)", True, (50, 50, 50))
            screen.blit(lbl, (gx * SCALE - 18, gy * SCALE - 20))


def draw_robot(world):
    rx, ry = world.robot_pos
    r_pt = world_to_screen([rx, ry])

    base = world.robot_pos
    elbow, wrist = world.arm.fk(base)
    e_pt = world_to_screen(elbow)
    w_pt = world_to_screen(wrist)

    pygame.draw.line(screen, (160, 70, 0), r_pt, e_pt, 6)
    pygame.draw.line(screen, (220, 130, 30), e_pt, w_pt, 4)
    pygame.draw.circle(screen, (100, 40, 0), r_pt, 6)
    pygame.draw.circle(screen, (50, 50, 50), e_pt, 4)
    pygame.draw.circle(screen, (50, 50, 50), w_pt, 4)

    pygame.draw.circle(screen, (0, 100, 255), r_pt, 14)
    pygame.draw.circle(screen, (0, 0, 0), r_pt, 14, 2)

    if world.holding is not None:
        color = world.holding_color
        pygame.draw.rect(screen, color, (w_pt[0] - 10, w_pt[1] - 10, 20, 20))
        pygame.draw.rect(screen, (0, 0, 0), (w_pt[0] - 10, w_pt[1] - 10, 20, 20), 2)


# ==============================================================================
# رسم یال‌های CRG با قابلیت Hover
# ==============================================================================
def draw_crg_interactive(crg, world, mouse_pos):
    hovered_edge = None
    mx, my = mouse_pos

    for i, neighbors in crg.edges.items():
        p1 = crg.nodes[i]
        pt1 = world_to_screen(p1)
        for j in neighbors:
            if j > i:
                p2 = crg.nodes[j]
                pt2 = world_to_screen(p2)

                blocked_table = crg.edge_blocked_by_table(crg.nodes, i, j)
                
                blocked_obj = False
                blocker_name = None
                for oname, obj in world.objects.items():
                    edge_obj = crg.get_edge(i, j)
                    if edge_obj and edge_obj.is_blocked(crg.nodes, world, world.holding, oname, obj['pos']):
                        blocked_obj = True
                        blocker_name = oname
                        break

                color = (255, 90, 90) if (blocked_table or blocked_obj) else (0, 200, 140)
                thick = 1

                dist_to_edge = pdist_to_segment((mx, my), pt1, pt2)
                if dist_to_edge < 6 and mx < WORLD_W * SCALE:
                    thick = 4
                    color = (255, 220, 0)
                    hovered_edge = {
                        "from": i, "to": j,
                        "p1": np.round(p1, 2), "p2": np.round(p2, 2),
                        "table_block": blocked_table,
                        "obj_block": blocked_obj,
                        "blocker": blocker_name
                    }

                pygame.draw.line(screen, color, pt1, pt2, thick)

    for node in crg.nodes:
        pygame.draw.circle(screen, (0, 180, 255), world_to_screen(node), 3)

    return hovered_edge


def pdist_to_segment(p, p1, p2):
    x, y = p
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(x - x1, y - y1)
    t = ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)
    t = max(0, min(1, t))
    nx, ny = x1 + t * dx, y1 + t * dy
    return math.hypot(x - nx, y - ny)


# ==============================================================================
# داشبورد آنالیز زنده با RPG پویا (Dynamic RPG Recomputation)
# ==============================================================================
def draw_dashboard_panels(world, state, hovered_edge, stage_info, goals):
    dash_x = WORLD_W * SCALE
    pygame.draw.rect(screen, (22, 26, 35), (dash_x, 0, DASHBOARD_W, SCREEN_H))
    pygame.draw.line(screen, (0, 200, 255), (dash_x, 0), (dash_x, SCREEN_H), 3)

    # ۱. ماتریس زنده متغیرهای حالت (Live State Matrix HUD)
    pygame.draw.rect(screen, (32, 38, 52), (dash_x + 15, 15, DASHBOARD_W - 30, 110), border_radius=8)
    pygame.draw.rect(screen, (0, 180, 255), (dash_x + 15, 15, DASHBOARD_W - 30, 110), 2, border_radius=8)

    t_s = FONT_TITLE.render("LIVE STATE MATRIX  S = {v_r, v_h, v_red, v_green, v_blue}", True, (0, 220, 255))
    screen.blit(t_s, (dash_x + 30, 22))

    vr_str = f"v_r: {tuple(np.round(state.robot_pos, 1))}"
    vh_str = f"v_h: {state.holding if state.holding else 'None'}"
    
    s1 = FONT_MONO.render(vr_str, True, (255, 255, 255))
    s2 = FONT_MONO.render(vh_str, True, (255, 200, 0) if state.holding else (180, 180, 180))
    screen.blit(s1, (dash_x + 30, 50))
    screen.blit(s2, (dash_x + 240, 50))

    objs_str = ""
    for obj_n in ["red", "green", "blue"]:
        pos = state.object_poses.get(obj_n)
        pos_str = tuple(np.round(pos, 1)) if pos is not None else "In Hand"
        objs_str += f"{obj_n}: {pos_str}  |  "

    s3 = FONT_MONO.render(objs_str, True, (200, 220, 240))
    screen.blit(s3, (dash_x + 30, 80))

    # ۲. گراف RPG کاملاً پویا و زنده (DYNAMIC RELAXED PLANNING GRAPH)
    pygame.draw.rect(screen, (28, 33, 45), (dash_x + 15, 135, DASHBOARD_W - 30, 310), border_radius=8)
    pygame.draw.rect(screen, (70, 80, 100), (dash_x + 15, 135, DASHBOARD_W - 30, 310), 1, border_radius=8)

    # محاسبه مقدار زنده h_FF بر اساس حالت فعلی
    h_current = calculate_live_h_ff(state, goals)

    t_rpg = FONT_TITLE.render(f"DYNAMIC RPG FOR CURRENT STATE  (h_FF = {h_current})", True, (255, 200, 0))
    screen.blit(t_rpg, (dash_x + 30, 142))

    # رسم گراف RPG مخصوص همین حالت فعلی (Dynamic Render)
    draw_dynamic_rpg_hypergraph(dash_x + 30, 175, state, goals)

    # ۳. اینسپکتور زنده یال انتخاب‌شده با موس (Edge Inspector HUD)
    pygame.draw.rect(screen, (28, 33, 45), (dash_x + 15, 455, DASHBOARD_W - 30, 160), border_radius=8)
    pygame.draw.rect(screen, (0, 200, 150), (dash_x + 15, 455, DASHBOARD_W - 30, 160), 1, border_radius=8)

    t_e = FONT_TITLE.render("CRG EDGE CONDITION INSPECTOR (Mouse Hover Edge)", True, (0, 200, 150))
    screen.blit(t_e, (dash_x + 30, 462))

    if hovered_edge:
        e_info1 = f"Selected Edge: Node_{hovered_edge['from']} {hovered_edge['p1']}  <-->  Node_{hovered_edge['to']} {hovered_edge['p2']}"
        e_info2 = f"Table Static Collision Check: {'BLOCKED (Overlap > 0)' if hovered_edge['table_block'] else 'CLEAR (0.0 Area)'}"
        e_info3 = f"Object Dynamic Collision Check: {'BLOCKED by ' + str(hovered_edge['blocker']) if hovered_edge['obj_block'] else 'CLEAR'}"
        e_info4 = f"Evaluated Formula: Holds(REACHABLE(q1, q2), s) = {not (hovered_edge['table_block'] or hovered_edge['obj_block'])}"

        screen.blit(FONT_MONO.render(e_info1, True, (255, 255, 255)), (dash_x + 30, 490))
        screen.blit(FONT_MONO.render(e_info2, True, (255, 100, 100) if hovered_edge['table_block'] else (100, 255, 100)), (dash_x + 30, 515))
        screen.blit(FONT_MONO.render(e_info3, True, (255, 100, 100) if hovered_edge['obj_block'] else (100, 255, 100)), (dash_x + 30, 540))
        screen.blit(FONT_MONO.render(e_info4, True, (0, 220, 255)), (dash_x + 30, 565))
    else:
        screen.blit(FONT_BODY.render("Hover mouse cursor over any C-Space edge on the left map", True, (150, 150, 150)), (dash_x + 30, 510))
        screen.blit(FONT_BODY.render("to inspect its internal edge.valid condition cache!", True, (150, 150, 150)), (dash_x + 30, 535))


def calculate_live_h_ff(state, goals):
    # محاسبه مقدار تخمینی هوریستیک h_FF برای حالت فعلی
    steps_left = 0
    for obj_name, goal_pos in goals.items():
        curr_pos = state.object_poses.get(obj_name)
        if curr_pos is None:
            # شیء در دست است -> فقط ۱ اکشن Place نیاز دارد
            steps_left += 2
        elif not np.allclose(curr_pos, goal_pos, atol=0.4):
            # شیء در دست نیست و به هدف نرسیده -> ۴ اکشن (Move, Pick, Move, Place) نیاز دارد
            steps_left += 4
    return steps_left


# ==============================================================================
# تابع رسم گراف RPG کاملاً پویا و زنده بر اساس متغیرهای حالت فعلی
# ==============================================================================
def draw_dynamic_rpg_hypergraph(start_x, start_y, state, goals):
    col_w = 120
    cols = ["Fact L0 (State)", "Act L1", "Fact L1", "Act L2", "Fact L2 (Goal)"]

    for i, cname in enumerate(cols):
        cx = start_x + i * col_w
        lbl = FONT_SMALL.render(cname, True, (0, 180, 255))
        screen.blit(lbl, (cx - 15, start_y))

    # تشخیص بصری وضعیت اشیاء برای بازسازی پویا در RPG
    red_pos = state.object_poses.get("red")
    green_pos = state.object_poses.get("green")
    blue_pos = state.object_poses.get("blue")

    red_at_goal = red_pos is not None and np.allclose(red_pos, goals["red"], atol=0.4)
    green_at_goal = green_pos is not None and np.allclose(green_pos, goals["green"], atol=0.4)
    blue_at_goal = blue_pos is not None and np.allclose(blue_pos, goals["blue"], atol=0.4)

    # ۱. گره‌های پویا
    nodes = {
        # Fact L0 (بر اساس حالت زنده)
        "F0_vr":   (start_x + 0*col_w, start_y + 35,  f"v_r={tuple(np.round(state.robot_pos,1))}", "fact_active"),
        "F0_vh":   (start_x + 0*col_w, start_y + 85,  f"v_h={state.holding}", "fact_active" if state.holding else "fact_idle"),
        "F0_red":  (start_x + 0*col_w, start_y + 135, "red@GoalB" if red_at_goal else ("red@InHand" if red_pos is None else "red@A"), "goal_done" if red_at_goal else "fact_active"),
        "F0_grn":  (start_x + 0*col_w, start_y + 185, "green@GoalB" if green_at_goal else ("green@InHand" if green_pos is None else "green@A"), "goal_done" if green_at_goal else "fact_active"),

        # Act L1 & Fact L1 (بر اساس اکشن‌های باقی‌مانده)
        "A1_pkR":  (start_x + 1*col_w, start_y + 110, "Pick(red)",  "act_done" if red_at_goal or state.holding=="red" else "act_needed"),
        "F1_holdR":(start_x + 2*col_w, start_y + 80,  "v_h=red",    "fact_active" if state.holding=="red" else "fact_idle"),

        "A2_plR":  (start_x + 3*col_w, start_y + 110, "Place(red)", "act_done" if red_at_goal else "act_needed"),
        "F2_gR":   (start_x + 4*col_w, start_y + 110, "red@GoalB",  "goal_done" if red_at_goal else "goal_needed"),
    }

    # ۲. یال‌های پویا
    edges = [
        ("F0_vh", "A1_pkR", not red_at_goal and state.holding is None),
        ("F0_red", "A1_pkR", not red_at_goal and state.holding is None),
        ("A1_pkR", "F1_holdR", state.holding == "red"),
        ("F1_holdR", "A2_plR", state.holding == "red"),
        ("A2_plR", "F2_gR", True)
    ]

    # رسم یال‌ها با هایلایت مسیر اکتیو
    for e1, e2, is_active in edges:
        x1, y1, _, _ = nodes[e1]
        x2, y2, _, _ = nodes[e2]
        color = (255, 215, 0) if is_active else (60, 70, 85)
        thick = 2 if is_active else 1
        pygame.draw.line(screen, color, (x1 + 35, y1), (x2 - 35, y2), thick)

    # رسم گره‌های پویا
    for nid, (nx, ny, nlabel, ntype) in nodes.items():
        if ntype == "goal_done":
            bg, border = (20, 90, 40), (0, 255, 120)
        elif ntype == "fact_active":
            bg, border = (30, 60, 90), (0, 180, 255)
        elif ntype == "act_needed":
            bg, border = (90, 50, 20), (255, 140, 0)
        elif ntype == "act_done":
            bg, border = (40, 40, 50), (100, 100, 110)
        else:
            bg, border = (25, 30, 40), (70, 80, 95)

        rect = pygame.Rect(nx - 40, ny - 12, 80, 24)
        pygame.draw.rect(screen, bg, rect, border_radius=5)
        pygame.draw.rect(screen, border, rect, 1, border_radius=5)

        lbl = FONT_SMALL.render(nlabel, True, (240, 240, 240))
        screen.blit(lbl, (nx - lbl.get_width()//2, ny - lbl.get_height()//2))


# ==============================================================================
# اجرای اصلی برنامه
# ==============================================================================
def main():
    world = World()
    world.robot_pos = np.array([2.0, 8.0])
    world.add_table("Table A", 3.0, 5.0, 2.0, 4.0)
    world.add_table("Table B", 8.0, 5.0, 2.0, 4.0)

    world.add_object("red", 3, 4, 0.8, 0.8, (255, 80, 80), "Table A")
    world.add_object("green", 3, 5, 0.8, 0.8, (80, 255, 80), "Table A")
    world.add_object("blue", 3, 6, 0.8, 0.8, (80, 80, 255), "Table A")

    goals = {
        "red": np.array([8.0, 4.0]),
        "green": np.array([8.0, 5.0]),
        "blue": np.array([8.0, 6.0])
    }
    world.goals = goals

    start_state = State.from_world(world.robot_pos, world.holding, world.objects)

    planner = Planner(world, num_samples=40)
    plan = planner.solve(start_state)
    crg = planner.crg

    stages = [
        {"id": "init", "title": "Snapshot 0: Initial State S_0 & Initial RPG (h_FF = 12)"},
        {"id": "crg_eval", "title": "Snapshot 1: CRG Edge Condition Inspector & Dynamic Caching"},
        {"id": "ik_solve", "title": "Snapshot 2: IK Approach Posets for Pick & Place"},
        {"id": "rpg_gold", "title": "Snapshot 3: Full Delete-Relaxation Visualizer (s+ State)"},
    ]

    if plan:
        for idx, act in enumerate(plan):
            stages.append({"id": "execution", "action": act, "step_idx": idx, "total": len(plan)})

    current_stage = 0
    running = True

    world_exec = World()
    world_exec.robot_pos = np.array([2.0, 8.0])
    world_exec.add_table("Table A", 3.0, 5.0, 2.0, 4.0)
    world_exec.add_table("Table B", 8.0, 5.0, 2.0, 4.0)
    world_exec.add_object("red", 3, 4, 0.8, 0.8, (255, 80, 80), "Table A")
    world_exec.add_object("green", 3, 5, 0.8, 0.8, (80, 255, 80), "Table A")
    world_exec.add_object("blue", 3, 6, 0.8, 0.8, (80, 80, 255), "Table A")
    world_exec.goals = goals

    while running:
        mouse_pos = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_SPACE, pygame.K_RIGHT):
                    if current_stage < len(stages) - 1:
                        current_stage += 1
                        st = stages[current_stage]
                        if st.get("id") == "execution":
                            act = st["action"]
                            if act.name == "Move":
                                path = act.bindings.get('path', None)
                                Move(act.bindings['to_config'], crg=planner.crg, path=path).apply(world_exec)
                            elif act.name == "Pick":
                                arm_q = act.bindings.get('arm_q', None)
                                Pick(act.bindings['obj'], arm_q=arm_q).apply(world_exec)
                            elif act.name == "Place":
                                arm_q = act.bindings.get('arm_q', None)
                                Place(act.bindings['obj'], act.bindings['pose'], arm_q=arm_q).apply(world_exec)

                elif event.key == pygame.K_LEFT:
                    if current_stage > 0:
                        current_stage -= 1
                        world_exec = World()
                        world_exec.robot_pos = np.array([2.0, 8.0])
                        world_exec.add_table("Table A", 3.0, 5.0, 2.0, 4.0)
                        world_exec.add_table("Table B", 8.0, 5.0, 2.0, 4.0)
                        world_exec.add_object("red", 3, 4, 0.8, 0.8, (255, 80, 80), "Table A")
                        world_exec.add_object("green", 3, 5, 0.8, 0.8, (80, 255, 80), "Table A")
                        world_exec.add_object("blue", 3, 6, 0.8, 0.8, (80, 80, 255), "Table A")
                        world_exec.goals = goals

                        for s_idx in range(4, current_stage + 1):
                            st = stages[s_idx]
                            if st.get("id") == "execution":
                                act = st["action"]
                                if act.name == "Move":
                                    path = act.bindings.get('path', None)
                                    Move(act.bindings['to_config'], crg=planner.crg, path=path).apply(world_exec)
                                elif act.name == "Pick":
                                    arm_q = act.bindings.get('arm_q', None)
                                    Pick(act.bindings['obj'], arm_q=arm_q).apply(world_exec)
                                elif act.name == "Place":
                                    arm_q = act.bindings.get('arm_q', None)
                                    Place(act.bindings['obj'], act.bindings['pose'], arm_q=arm_q).apply(world_exec)

        st = stages[current_stage]
        sid = st["id"]

        active_world = world_exec if sid == "execution" else world
        active_state = State.from_world(active_world.robot_pos, active_world.holding, active_world.objects)

        # ۱. رسم محیط دوبعدی چپ
        draw_world_base(active_world)
        hovered_e = draw_crg_interactive(crg, active_world, mouse_pos)
        
        ghosts = [((3, 4), (255, 80, 80), "red")] if sid == "rpg_gold" else None
        draw_objects(active_world, ghosts=ghosts)
        draw_robot(active_world)

        # ۲. رسم پنل‌های داشبورد سمت راست با RPG کاملاً پویا
        draw_dashboard_panels(active_world, active_state, hovered_e, st, goals)

        # ۳. نوار کنترل پایین
        b_rect = pygame.Rect(0, WORLD_H * SCALE, SCREEN_W, 120)
        pygame.draw.rect(screen, (15, 18, 25), b_rect)
        pygame.draw.line(screen, (0, 200, 255), (0, WORLD_H * SCALE), (SCREEN_W, WORLD_H * SCALE), 2)

        st_title = st.get("title", f"Plan Step {st.get('step_idx', 0)+1}/{st.get('total', 0)}")
        screen.blit(FONT_TITLE.render(st_title, True, (0, 220, 255)), (20, WORLD_H * SCALE + 15))

        nav_txt = f"Snapshot {current_stage + 1}/{len(stages)}  |  [SPACE / RIGHT ARROW] Next Snapshot  |  [LEFT ARROW] Previous Snapshot"
        screen.blit(FONT_HEADER.render(nav_txt, True, (200, 200, 200)), (20, WORLD_H * SCALE + 55))

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()