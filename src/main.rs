use bevy::prelude::*;
use std::collections::HashMap;
use std::ops::{Add, Mul};

#[derive(Component, Default)]
struct Particle2d {
    momentum: Vec2,
    force: Vec2,
}

#[derive(Resource)]
struct DeltaTime(f32);

impl Default for DeltaTime {
    fn default() -> Self {
        Self(0.1)
    }
}
struct PhysicsPlugin;

const PARTICLE_RADIUS: f32 = 10.;
/// Step size for the numerical gradients. (px)
const EPS: f32 = 0.1;

/// External potential V(position, half_bounds); force is -∇V.
#[derive(Resource)]
struct ExternalPotential(fn(Vec2, Vec2) -> f32);

impl ExternalPotential {
    fn force(&self, position: Vec2, half: Vec2) -> Vec2 {
        let v = |q: Vec2| (self.0)(q, half);
        Vec2::new(
            v(position - Vec2::X * EPS) - v(position + Vec2::X * EPS),
            v(position - Vec2::Y * EPS) - v(position + Vec2::Y * EPS),
        ) / (2. * EPS)
    }
}

impl Default for ExternalPotential {
    fn default() -> Self {
        Self(|_, _| 0.)
    }
}

/// Pairwise potential V(distance); force is -V'(d) along the separation.
#[derive(Resource)]
struct PairPotential {
    v: fn(f32) -> f32,
    /// Interactions at or beyond this distance are zero; f32::INFINITY = all pairs.
    cutoff: f32,
}

impl PairPotential {
    fn force(&self, distance: Vec2) -> Vec2 {
        let length = distance.length();
        if length <= EPS || length >= self.cutoff {
            return Vec2::ZERO;
        }
        ((self.v)(length - EPS) - (self.v)(length + EPS)) / (2. * EPS) * distance / length
    }

    /// Net pair force on each particle. Finite cutoff: spatial-hash grid with
    /// cell = cutoff, so only the 9 surrounding cells are scanned (O(n·k)).
    /// Infinite cutoff: all pairs (O(n²)).
    fn forces(&self, positions: &[Vec2]) -> Vec<Vec2> {
        let mut forces = vec![Vec2::ZERO; positions.len()];
        if self.cutoff.is_finite() {
            let key = |p: Vec2| (p / self.cutoff).floor().as_ivec2();
            let mut grid: HashMap<IVec2, Vec<usize>> = HashMap::new();
            for (i, &p) in positions.iter().enumerate() {
                grid.entry(key(p)).or_default().push(i);
            }
            for (i, &p) in positions.iter().enumerate() {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let Some(cell) = grid.get(&(key(p) + IVec2::new(dx, dy))) else {
                            continue;
                        };
                        for &j in cell {
                            if j != i {
                                forces[i] += self.force(p - positions[j]);
                            }
                        }
                    }
                }
            }
        } else {
            for i in 0..positions.len() {
                for j in 0..i {
                    let f = self.force(positions[i] - positions[j]);
                    forces[i] += f;
                    forces[j] -= f;
                }
            }
        }
        forces
    }
}

impl Default for PairPotential {
    fn default() -> Self {
        const G: f32 = 1e6;
        const SOFTENING: f32 = 2. * PARTICLE_RADIUS;
        Self {
            v: |distance| -G / (distance * distance + SOFTENING * SOFTENING).sqrt(),
            cutoff: f32::INFINITY,
        }
    }
}

/// A world-space grid of T, bilinearly sampled, centered on the origin.
/// `Field<f32>` is a potential (force = -∇V); `Field<Vec2>` is a flow field
/// (force added as-is; non-conservative, so it can drive the system).
#[derive(Resource)]
struct Field<T> {
    data: Vec<T>,
    size: UVec2,
    cell: f32,
}

impl<T: Copy + Add<Output = T> + Mul<f32, Output = T>> Field<T> {
    fn from_fn(size: UVec2, cell: f32, f: impl Fn(Vec2) -> T) -> Self {
        let mut field = Self {
            data: Vec::new(),
            size,
            cell,
        };
        for iy in 0..size.y {
            for ix in 0..size.x {
                field.data.push(f(field.center(ix, iy)));
            }
        }
        field
    }

    fn origin(&self) -> Vec2 {
        -self.size.as_vec2() * self.cell / 2.
    }

    /// World position of the center of cell (ix, iy).
    fn center(&self, ix: u32, iy: u32) -> Vec2 {
        self.origin() + (UVec2::new(ix, iy).as_vec2() + 0.5) * self.cell
    }

    fn at(&self, ix: u32, iy: u32) -> T {
        self.data[(iy * self.size.x + ix) as usize]
    }

    fn sample(&self, pos: Vec2) -> T {
        let max = self.size.as_vec2() - 1.;
        let g = ((pos - self.origin()) / self.cell - 0.5).clamp(Vec2::ZERO, max);
        let i = g.floor().min(max - 1.);
        let f = g - i;
        let (ix, iy) = (i.x as u32, i.y as u32);
        let lerp = |a: T, b: T, t: f32| a * (1. - t) + b * t;
        lerp(
            lerp(self.at(ix, iy), self.at(ix + 1, iy), f.x),
            lerp(self.at(ix, iy + 1), self.at(ix + 1, iy + 1), f.x),
            f.y,
        )
    }
}

impl Field<f32> {
    fn force(&self, position: Vec2) -> Vec2 {
        Vec2::new(
            self.sample(position - Vec2::X * EPS) - self.sample(position + Vec2::X * EPS),
            self.sample(position - Vec2::Y * EPS) - self.sample(position + Vec2::Y * EPS),
        ) / (2. * EPS)
    }
}

/// Default potential grid: a gentle harmonic bowl pulling toward the center.
impl Default for Field<f32> {
    fn default() -> Self {
        Self::from_fn(UVec2::new(64, 36), 20., |p| 0.025 * p.length_squared())
    }
}

/// Default flow field: a counter-clockwise vortex around the origin.
impl Default for Field<Vec2> {
    fn default() -> Self {
        Self::from_fn(UVec2::new(64, 36), 20., |p| 0.05 * Vec2::new(-p.y, p.x))
    }
}

impl PhysicsPlugin {
    fn compute_force(
        mut particles: Query<(&mut Particle2d, &Transform)>,
        external: Res<ExternalPotential>,
        pair: Res<PairPotential>,
        potential_field: Res<Field<f32>>,
        flow_field: Res<Field<Vec2>>,
        window: Single<&Window>,
    ) {
        let half = Vec2::new(window.width(), window.height()) / 2. - Vec2::splat(PARTICLE_RADIUS);
        let mut positions = Vec::new();
        for (mut particle, transform) in particles.iter_mut() {
            let q = transform.translation.truncate();
            particle.force =
                external.force(q, half) + potential_field.force(q) + flow_field.sample(q);
            positions.push(q);
        }

        for ((mut particle, _), force) in particles.iter_mut().zip(pair.forces(&positions)) {
            particle.force += force;
        }
    }

    fn integrate(
        mut particles: Query<(&mut Particle2d, &mut Transform)>,
        delta_time: Res<DeltaTime>,
    ) {
        for (mut particle, mut transform) in particles.iter_mut() {
            let force = particle.force;
            particle.momentum += force * delta_time.0;

            let delta = particle.momentum * delta_time.0;
            transform.translation.x += delta.x;
            transform.translation.y += delta.y;
        }
    }
}

impl Plugin for PhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ExternalPotential>()
            .init_resource::<PairPotential>()
            .init_resource::<Field<f32>>()
            .init_resource::<Field<Vec2>>()
            .init_resource::<DeltaTime>()
            .add_systems(Update, (Self::compute_force, Self::integrate).chain());
    }
}

struct UxPlugin;

impl UxPlugin {
    fn spawn_particle(
        mut commands: Commands,
        mut meshes: ResMut<Assets<Mesh>>,
        mut materials: ResMut<Assets<ColorMaterial>>,
        mouse_button_input: Res<ButtonInput<MouseButton>>,
        window: Single<&Window>,
        camera: Single<(&Camera, &GlobalTransform)>,
    ) {
        let (camera, camera_transform) = *camera;
        if mouse_button_input.just_pressed(MouseButton::Left)
            && let Some(cursor) = window.cursor_position()
            && let Ok(pos) = camera.viewport_to_world_2d(camera_transform, cursor)
        {
            commands.spawn((
                Particle2d::default(),
                Mesh2d(meshes.add(Circle::new(PARTICLE_RADIUS))),
                MeshMaterial2d(materials.add(Color::srgb(0.9, 0.2, 0.3))),
                Transform::from_xyz(pos.x, pos.y, 0.),
            ));
        }
    }
}

impl UxPlugin {
    fn draw_fields(potential: Res<Field<f32>>, flow: Res<Field<Vec2>>, mut gizmos: Gizmos) {
        let (min, max) = potential
            .data
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let range = (max - min).max(f32::EPSILON);
        for iy in 0..potential.size.y {
            for ix in 0..potential.size.x {
                let v = (potential.at(ix, iy) - min) / range;
                gizmos.circle_2d(
                    potential.center(ix, iy),
                    2.,
                    Color::srgba(v, 0.2, 1. - v, 0.3),
                );
            }
        }

        for iy in (0..flow.size.y).step_by(2) {
            for ix in (0..flow.size.x).step_by(2) {
                let p = flow.center(ix, iy);
                gizmos.arrow_2d(
                    p,
                    p + flow.at(ix, iy) * 0.5,
                    Color::srgba(0.4, 0.9, 0.8, 0.5),
                );
            }
        }
    }
}

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, PhysicsPlugin, UxPlugin))
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn(Camera2d);
        })
        .run();
}

impl Plugin for UxPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (Self::spawn_particle, Self::draw_fields));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_forces_match_brute_force() {
        let v = |d: f32| (25. - d).max(0.).powi(2);
        let grid = PairPotential { v, cutoff: 30. };
        let brute = PairPotential {
            v,
            cutoff: f32::INFINITY,
        };

        let mut seed = 1u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 * 400. - 200.
        };
        let positions: Vec<Vec2> = (0..100).map(|_| Vec2::new(rand(), rand())).collect();

        for (a, b) in grid.forces(&positions).iter().zip(brute.forces(&positions)) {
            assert!((*a - b).length() < 1e-2, "{a} vs {b}");
        }
    }
}
