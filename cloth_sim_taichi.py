import taichi as ti


ti.init(arch=ti.gpu)

N = 20
NUM_PARTICLES = N * N
STRUCTURAL_SPRINGS = 2 * N * (N - 1)
SHEAR_SPRINGS = 2 * (N - 1) * (N - 1)
BENDING_SPRINGS = 2 * N * (N - 2)
MAX_SPRINGS = STRUCTURAL_SPRINGS + SHEAR_SPRINGS + BENDING_SPRINGS
VISIBLE_SPRINGS = STRUCTURAL_SPRINGS + SHEAR_SPRINGS
NUM_TRIANGLES = 2 * (N - 1) * (N - 1)

DT = 1.0 / 120.0
MASS = 1.0
CLOTH_SIZE = 2.8
MAX_SPEED = 7.0
IMPLICIT_ITERS = 5
SPHERE_CENTER = ti.Vector([0.0, 0.35, 0.0])
SPHERE_RENDER_RADIUS = 0.50
SPHERE_COLLISION_RADIUS = 0.70
GROUND_Y = -0.95

pos = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
vel = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
force = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
fixed = ti.field(dtype=ti.i32, shape=NUM_PARTICLES)

trial_pos = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
trial_vel = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
trial_force = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)

spring_a = ti.field(dtype=ti.i32, shape=MAX_SPRINGS)
spring_b = ti.field(dtype=ti.i32, shape=MAX_SPRINGS)
spring_rest = ti.field(dtype=ti.f32, shape=MAX_SPRINGS)
spring_count = ti.field(dtype=ti.i32, shape=())

indices = ti.field(dtype=ti.i32, shape=NUM_TRIANGLES * 3)
line_indices = ti.field(dtype=ti.i32, shape=VISIBLE_SPRINGS * 2)
sphere_pos = ti.Vector.field(3, dtype=ti.f32, shape=1)

spring_k = ti.field(dtype=ti.f32, shape=())
damping_k = ti.field(dtype=ti.f32, shape=())
gravity_y = ti.field(dtype=ti.f32, shape=())
enable_shear = ti.field(dtype=ti.i32, shape=())
enable_bending = ti.field(dtype=ti.i32, shape=())


@ti.func
def particle_id(i, j):
    return i * N + j


@ti.func
def set_spring(s: ti.i32, a: ti.i32, b: ti.i32, rest: ti.f32):
    spring_a[s] = a
    spring_b[s] = b
    spring_rest[s] = rest


@ti.kernel
def init_particles():
    spacing = CLOTH_SIZE / (N - 1)
    for i, j in ti.ndrange(N, N):
        p = particle_id(i, j)
        x = (ti.cast(j, ti.f32) / (N - 1) - 0.5) * CLOTH_SIZE
        y = 1.65
        z = (0.5 - ti.cast(i, ti.f32) / (N - 1)) * CLOTH_SIZE
        pos[p] = ti.Vector([x, y, z])
        vel[p] = ti.Vector([0.0, 0.0, 0.0])
        force[p] = ti.Vector([0.0, 0.0, 0.0])
        fixed[p] = 0
        if i == 0 and (j == 0 or j == N - 1 or j % 4 == 0):
            fixed[p] = 1
            pos[p].y += 0.18 * ti.sin(ti.cast(j, ti.f32) * 0.7)
        trial_pos[p] = pos[p]
        trial_vel[p] = vel[p]
        trial_force[p] = force[p]


@ti.kernel
def init_springs():
    spacing = CLOTH_SIZE / (N - 1)
    for i, j in ti.ndrange(N, N - 1):
        s = i * (N - 1) + j
        set_spring(s, particle_id(i, j), particle_id(i, j + 1), spacing)
    for i, j in ti.ndrange(N - 1, N):
        s = N * (N - 1) + i * N + j
        set_spring(s, particle_id(i, j), particle_id(i + 1, j), spacing)
    for i, j in ti.ndrange(N - 1, N - 1):
        s = STRUCTURAL_SPRINGS + (i * (N - 1) + j) * 2
        set_spring(s, particle_id(i, j), particle_id(i + 1, j + 1), spacing * 1.41421356237)
        set_spring(s + 1, particle_id(i + 1, j), particle_id(i, j + 1), spacing * 1.41421356237)
    for i, j in ti.ndrange(N, N - 2):
        s = STRUCTURAL_SPRINGS + SHEAR_SPRINGS + i * (N - 2) + j
        set_spring(s, particle_id(i, j), particle_id(i, j + 2), spacing * 2.0)
    for i, j in ti.ndrange(N - 2, N):
        s = STRUCTURAL_SPRINGS + SHEAR_SPRINGS + N * (N - 2) + i * N + j
        set_spring(s, particle_id(i, j), particle_id(i + 2, j), spacing * 2.0)
    spring_count[None] = MAX_SPRINGS


@ti.kernel
def init_render_indices():
    sphere_pos[0] = SPHERE_CENTER
    for i, j in ti.ndrange(N - 1, N - 1):
        cell = i * (N - 1) + j
        base = cell * 6
        a = particle_id(i, j)
        b = particle_id(i, j + 1)
        c = particle_id(i + 1, j)
        d = particle_id(i + 1, j + 1)
        indices[base + 0] = a
        indices[base + 1] = c
        indices[base + 2] = b
        indices[base + 3] = b
        indices[base + 4] = c
        indices[base + 5] = d
    for s in range(VISIBLE_SPRINGS):
        line_indices[s * 2] = spring_a[s]
        line_indices[s * 2 + 1] = spring_b[s]


@ti.kernel
def init_params():
    spring_k[None] = 900.0
    damping_k[None] = 2.0
    gravity_y[None] = -9.8
    enable_shear[None] = 1
    enable_bending[None] = 1


@ti.func
def clamp_velocity(v: ti.template()):
    speed = v.norm()
    out = v
    if speed > MAX_SPEED:
        out = v / speed * MAX_SPEED
    return out


@ti.func
def spring_enabled(s):
    enabled = 1
    if s >= STRUCTURAL_SPRINGS and s < STRUCTURAL_SPRINGS + SHEAR_SPRINGS:
        enabled = enable_shear[None]
    if s >= STRUCTURAL_SPRINGS + SHEAR_SPRINGS:
        enabled = enable_bending[None]
    return enabled


@ti.func
def compute_forces_on(x: ti.template(), v: ti.template(), f: ti.template()):
    for p in range(NUM_PARTICLES):
        f[p] = ti.Vector([0.0, MASS * gravity_y[None], 0.0]) - damping_k[None] * v[p]
    for s in range(MAX_SPRINGS):
        if s < spring_count[None] and spring_enabled(s) == 1:
            a = spring_a[s]
            b = spring_b[s]
            delta = x[a] - x[b]
            length = delta.norm()
            if length > 1.0e-6:
                spring_force = -spring_k[None] * (length - spring_rest[s]) * delta / length
                ti.atomic_add(f[a], spring_force)
                ti.atomic_add(f[b], -spring_force)


@ti.func
def project_collisions(p: ti.i32, x: ti.template(), v: ti.template()):
    if x[p].y < GROUND_Y:
        x[p].y = GROUND_Y
        if v[p].y < 0.0:
            v[p].y *= -0.25

    to_p = x[p] - SPHERE_CENTER
    dist = to_p.norm()
    normal = ti.Vector([0.0, 1.0, 0.0])
    if dist > 1.0e-5:
        normal = to_p / dist
    if dist < SPHERE_COLLISION_RADIUS:
        x[p] = SPHERE_CENTER + normal * SPHERE_COLLISION_RADIUS
        normal_speed = v[p].dot(normal)
        if normal_speed < 0.0:
            v[p] -= normal * normal_speed


@ti.kernel
def step_explicit(dt: ti.f32):
    compute_forces_on(pos, vel, force)
    for p in range(NUM_PARTICLES):
        if fixed[p] == 0:
            old_v = vel[p]
            pos[p] += old_v * dt
            vel[p] = clamp_velocity(old_v + force[p] / MASS * dt)
            project_collisions(p, pos, vel)
        else:
            vel[p] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def step_semi_implicit(dt: ti.f32):
    compute_forces_on(pos, vel, force)
    for p in range(NUM_PARTICLES):
        if fixed[p] == 0:
            vel[p] = clamp_velocity(vel[p] + force[p] / MASS * dt)
            pos[p] += vel[p] * dt
            project_collisions(p, pos, vel)
        else:
            vel[p] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def step_implicit_iter(dt: ti.f32):
    for p in range(NUM_PARTICLES):
        trial_pos[p] = pos[p]
        trial_vel[p] = vel[p]
    for _ in range(IMPLICIT_ITERS):
        compute_forces_on(trial_pos, trial_vel, trial_force)
        for p in range(NUM_PARTICLES):
            if fixed[p] == 0:
                trial_vel[p] = clamp_velocity(vel[p] + trial_force[p] / MASS * dt)
                trial_pos[p] = pos[p] + trial_vel[p] * dt
                project_collisions(p, trial_pos, trial_vel)
            else:
                trial_vel[p] = ti.Vector([0.0, 0.0, 0.0])
                trial_pos[p] = pos[p]
    for p in range(NUM_PARTICLES):
        pos[p] = trial_pos[p]
        vel[p] = trial_vel[p]


@ti.kernel
def satisfy_ground_and_sphere():
    for p in range(NUM_PARTICLES):
        if fixed[p] == 0:
            project_collisions(p, pos, vel)


def reset_scene():
    init_particles()


def set_method_name(method):
    if method == 0:
        return "Explicit Euler"
    if method == 1:
        return "Semi-Implicit Euler"
    return "Implicit Euler"


def main():
    init_params()
    init_particles()
    init_springs()
    init_render_indices()

    window = ti.ui.Window("Taichi 3D Mass-Spring Cloth", (1280, 820), vsync=True)
    canvas = window.get_canvas()
    scene = ti.ui.Scene()
    camera = ti.ui.Camera()
    camera.position(0.0, 1.15, 5.0)
    camera.lookat(0.0, 0.35, 0.0)
    camera.fov(45)

    method = 1
    paused = False
    substeps = 4
    show_surface = False
    show_sphere = True

    while window.running:
        camera.track_user_inputs(window, movement_speed=0.035, hold_key=ti.ui.RMB)

        with window.GUI.sub_window("Controls", 0.02, 0.02, 0.27, 0.38):
            window.GUI.text(f"Integrator: {set_method_name(method)}")
            if window.GUI.button("Explicit Euler"):
                method = 0
            if window.GUI.button("Semi-Implicit Euler"):
                method = 1
            if window.GUI.button("Implicit Euler"):
                method = 2
            if window.GUI.button("Pause / Resume"):
                paused = not paused
            if window.GUI.button("Reset Cloth"):
                reset_scene()
            spring_k[None] = window.GUI.slider_float("Spring k", spring_k[None], 100.0, 1800.0)
            damping_k[None] = window.GUI.slider_float("Damping", damping_k[None], 0.0, 8.0)
            gravity_y[None] = window.GUI.slider_float("Gravity", gravity_y[None], -20.0, 0.0)
            substeps = window.GUI.slider_int("Substeps", substeps, 1, 8)
            enable_shear[None] = 1 if window.GUI.checkbox("Shear springs", enable_shear[None] == 1) else 0
            enable_bending[None] = 1 if window.GUI.checkbox("Bending springs", enable_bending[None] == 1) else 0
            show_surface = window.GUI.checkbox("Surface", show_surface)
            show_sphere = window.GUI.checkbox("Sphere", show_sphere)
            window.GUI.text("RMB drag: orbit camera")

        if not paused:
            for _ in range(substeps):
                if method == 0:
                    step_explicit(DT / substeps)
                elif method == 1:
                    step_semi_implicit(DT / substeps)
                else:
                    step_implicit_iter(DT / substeps)

        scene.set_camera(camera)
        scene.ambient_light((0.42, 0.42, 0.42))
        scene.point_light(pos=(2.5, 3.2, 3.5), color=(1.0, 0.95, 0.85))
        scene.point_light(pos=(-3.0, 2.0, -2.0), color=(0.45, 0.6, 1.0))
        canvas.set_background_color((0.0, 0.0, 0.0))
        if show_surface:
            scene.mesh(pos, indices=indices, two_sided=True, color=(0.08, 0.30, 0.65))
        if show_sphere:
            scene.particles(sphere_pos, radius=SPHERE_RENDER_RADIUS, color=(0.12, 0.12, 0.14))
        visible_line_indices = VISIBLE_SPRINGS * 2
        if enable_shear[None] == 0:
            visible_line_indices = STRUCTURAL_SPRINGS * 2
        scene.lines(pos, width=2.2, indices=line_indices, index_count=visible_line_indices, color=(0.80, 0.90, 1.0))
        scene.particles(pos, radius=0.028, color=(0.22, 0.58, 1.0))
        canvas.scene(scene)
        window.show()


if __name__ == "__main__":
    main()
