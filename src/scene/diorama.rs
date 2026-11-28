use glam::Vec3;

use crate::scene::mesh::PrimitiveKind;
use crate::scene::{SceneObject, SurfacePattern};

#[allow(clippy::too_many_arguments)]
fn prop(
    name: &str,
    primitive: PrimitiveKind,
    position: Vec3,
    rotation_deg: Vec3,
    scale: Vec3,
    base_color: [f32; 3],
    metallic: f32,
    roughness: f32,
    emissive: f32,
    pattern: SurfacePattern,
    auto_rotate_deg_per_sec: f32,
) -> SceneObject {
    SceneObject {
        name: String::from(name),
        primitive,
        position,
        rotation_deg,
        scale,
        base_color,
        metallic,
        roughness,
        clearcoat: 0.0,
        emissive,
        pattern,
        is_ground_grid: false,
        auto_rotate_deg_per_sec,
        visible: true,
    }
}

/// Builds a lightweight, stylized **Genshin Impact — Mondstadt / Teyvat Statue Plaza** diorama:
/// lush green meadow, 2-tier ivory-and-gold ancient stone dais, classical ruins pillars,
/// hovering glowing Anemo-cyan Teleport Waypoint crystal, and stylized layered pine trees!
pub fn build_genshin_teyvat_objects() -> Vec<SceneObject> {
    let mut objs = Vec::with_capacity(40);

    // 1. Lush sunlit Teyvat meadow ground
    objs.push(prop(
        "Teyvat Meadow",
        PrimitiveKind::Plane,
        Vec3::ZERO,
        Vec3::ZERO,
        Vec3::ONE,
        [0.24, 0.56, 0.22],
        0.0,
        0.88,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));

    // 2. Two-tier Mondstadt Ancient Circular Stone Dais + Brushed Gold Trim Ring
    objs.push(prop(
        "Plaza Base Step",
        PrimitiveKind::Cylinder,
        Vec3::new(0.0, 0.06, 0.0),
        Vec3::ZERO,
        Vec3::new(3.6, 0.12, 3.6),
        [0.80, 0.78, 0.72],
        0.0,
        0.72,
        0.0,
        SurfacePattern::Marble,
        0.0,
    ));
    objs.push(prop(
        "Plaza Upper Dais",
        PrimitiveKind::Cylinder,
        Vec3::new(0.0, 0.18, 0.0),
        Vec3::ZERO,
        Vec3::new(2.55, 0.12, 2.55),
        [0.88, 0.86, 0.80],
        0.0,
        0.65,
        0.0,
        SurfacePattern::Marble,
        0.0,
    ));
    objs.push(prop(
        "Plaza Gold Trim",
        PrimitiveKind::Cylinder,
        Vec3::new(0.0, 0.245, 0.0),
        Vec3::ZERO,
        Vec3::new(2.62, 0.02, 2.62),
        [0.92, 0.76, 0.34],
        0.85,
        0.28,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));

    // 3. Classical Mondstadt Ancient Ruins Pillars framing the courtyard
    let pillar_specs = [
        ("Ruins Pillar L1", Vec3::new(-2.8, 0.0, -2.6), 3.4, 0.0),
        ("Ruins Pillar L2", Vec3::new(-4.4, 0.0, -4.4), 2.3, 6.0),
        ("Ruins Pillar R1", Vec3::new(2.8, 0.0, -2.6), 3.4, 0.0),
        ("Ruins Pillar R2", Vec3::new(4.4, 0.0, -4.4), 2.8, -4.0),
    ];
    for (name, base, h, tilt) in pillar_specs {
        // Plinth
        objs.push(prop(
            &format!("{name} Base"),
            PrimitiveKind::Cube,
            Vec3::new(base.x, 0.22, base.z),
            Vec3::new(0.0, 15.0, 0.0),
            Vec3::new(0.85, 0.44, 0.85),
            [0.78, 0.76, 0.70],
            0.0,
            0.75,
            0.0,
            SurfacePattern::Marble,
            0.0,
        ));
        // Column shaft
        objs.push(prop(
            name,
            PrimitiveKind::Cylinder,
            Vec3::new(base.x, 0.44 + h * 0.5, base.z),
            Vec3::new(0.0, 0.0, tilt),
            Vec3::new(0.32, h, 0.32),
            [0.86, 0.84, 0.78],
            0.0,
            0.68,
            0.0,
            SurfacePattern::Marble,
            0.0,
        ));
        // Capital + gold band
        objs.push(prop(
            &format!("{name} Cap"),
            PrimitiveKind::Cube,
            Vec3::new(base.x - tilt.to_radians().sin() * h * 0.48, 0.44 + h, base.z),
            Vec3::new(0.0, 15.0, tilt),
            Vec3::new(0.82, 0.22, 0.82),
            [0.84, 0.80, 0.72],
            0.0,
            0.70,
            0.0,
            SurfacePattern::Solid,
            0.0,
        ));
    }

    // 4. Iconic Hovering Glowing Anemo-Cyan Teleport Waypoint Crystal!
    objs.push(prop(
        "Waypoint Pedestal",
        PrimitiveKind::Cylinder,
        Vec3::new(-1.85, 0.34, -1.65),
        Vec3::ZERO,
        Vec3::new(0.45, 0.22, 0.45),
        [0.82, 0.80, 0.76],
        0.1,
        0.55,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));
    objs.push(prop(
        "Waypoint Crystal",
        PrimitiveKind::Octahedron,
        Vec3::new(-1.85, 1.35, -1.65),
        Vec3::ZERO,
        Vec3::new(0.28, 0.62, 0.28),
        [0.28, 0.92, 1.0],
        0.15,
        0.12,
        2.4,
        SurfacePattern::Solid,
        36.0,
    ));
    objs.push(prop(
        "Waypoint Gold Ring",
        PrimitiveKind::Torus,
        Vec3::new(-1.85, 1.35, -1.65),
        Vec3::new(72.0, 20.0, 0.0),
        Vec3::splat(0.52),
        [0.96, 0.80, 0.36],
        0.92,
        0.22,
        0.35,
        SurfacePattern::Solid,
        -24.0,
    ));

    // 5. Stylized Layered Teyvat Pine Trees framing the hillside
    let tree_specs = [
        ("Pine L1", Vec3::new(-4.8, 0.0, -1.8), 1.15),
        ("Pine L2", Vec3::new(-6.4, 0.0, -5.2), 1.35),
        ("Pine R1", Vec3::new(4.8, 0.0, -1.6), 1.10),
        ("Pine R2", Vec3::new(6.2, 0.0, -5.0), 1.40),
        ("Pine Back", Vec3::new(0.6, 0.0, -7.2), 1.50),
    ];
    for (name, pos, s) in tree_specs {
        objs.push(prop(
            &format!("{name} Trunk"),
            PrimitiveKind::Cylinder,
            Vec3::new(pos.x, 0.7 * s, pos.z),
            Vec3::ZERO,
            Vec3::new(0.18 * s, 1.4 * s, 0.18 * s),
            [0.34, 0.22, 0.14],
            0.0,
            0.90,
            0.0,
            SurfacePattern::Solid,
            0.0,
        ));
        for (tier, (y_off, r, h, tint)) in [
            (1.65, 1.15, 1.35, [0.15, 0.44, 0.24]),
            (2.45, 0.92, 1.25, [0.18, 0.50, 0.26]),
            (3.15, 0.64, 1.05, [0.22, 0.56, 0.28]),
        ]
        .into_iter()
        .enumerate()
        {
            objs.push(prop(
                &format!("{name} Foliage {tier}"),
                PrimitiveKind::Cone,
                Vec3::new(pos.x, y_off * s, pos.z),
                Vec3::ZERO,
                Vec3::new(r * s, h * s, r * s),
                tint,
                0.0,
                0.82,
                0.0,
                SurfacePattern::Solid,
                0.0,
            ));
        }
    }

    objs
}

/// Builds a lightweight, stylized **Arknights: Endfield — Talos-II Industrial Tactical Helipad** diorama:
/// slate concrete deck, Endfield fluorescent yellow `#F5D800` protocol platform trim, heavy gunmetal
/// steel gantry pylons, glowing beacon light strips, tactical cargo crates, and an Originium crystal!
pub fn build_endfield_talos_objects() -> Vec<SceneObject> {
    let mut objs = Vec::with_capacity(40);

    // 1. Matte industrial slate-concrete deck
    objs.push(prop(
        "Talos-II Concrete Deck",
        PrimitiveKind::Plane,
        Vec3::ZERO,
        Vec3::ZERO,
        Vec3::ONE,
        [0.14, 0.16, 0.19],
        0.15,
        0.62,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));

    // 2. Raised Tactical Helipad Platform + Signature Endfield Fluorescent Yellow Trim!
    objs.push(prop(
        "Helipad Deck",
        PrimitiveKind::Cylinder,
        Vec3::new(0.0, 0.08, 0.0),
        Vec3::ZERO,
        Vec3::new(3.1, 0.16, 3.1),
        [0.20, 0.22, 0.26],
        0.45,
        0.42,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));
    objs.push(prop(
        "Endfield Yellow Ring",
        PrimitiveKind::Cylinder,
        Vec3::new(0.0, 0.165, 0.0),
        Vec3::ZERO,
        Vec3::new(3.16, 0.015, 3.16),
        [0.98, 0.84, 0.05],
        0.2,
        0.35,
        0.45,
        SurfacePattern::Solid,
        0.0,
    ));
    // Inner dark titanium pad center
    objs.push(prop(
        "Helipad Inner Plate",
        PrimitiveKind::Cylinder,
        Vec3::new(0.0, 0.172, 0.0),
        Vec3::ZERO,
        Vec3::new(2.75, 0.012, 2.75),
        [0.15, 0.17, 0.20],
        0.55,
        0.38,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));

    // 3. Heavy Gunmetal Industrial Gantry Frame + Glowing Yellow & Cyan Light Strips
    for (tag, x) in [("Left", -2.85_f32), ("Right", 2.85_f32)] {
        // Heavy slanted steel pylon
        objs.push(prop(
            &format!("Gantry Pylon {tag}"),
            PrimitiveKind::Cube,
            Vec3::new(x, 2.1, -2.5),
            Vec3::new(0.0, 0.0, if x < 0.0 { -7.0 } else { 7.0 }),
            Vec3::new(0.55, 4.4, 0.72),
            [0.22, 0.24, 0.28],
            0.80,
            0.36,
            0.0,
            SurfacePattern::Solid,
            0.0,
        ));
        // Concrete anchor footing
        objs.push(prop(
            &format!("Gantry Base {tag}"),
            PrimitiveKind::Cube,
            Vec3::new(x * 1.05, 0.28, -2.5),
            Vec3::ZERO,
            Vec3::new(1.1, 0.56, 1.15),
            [0.28, 0.30, 0.33],
            0.20,
            0.68,
            0.0,
            SurfacePattern::Solid,
            0.0,
        ));
        // Signature Endfield Fluorescent Yellow vertical light strip!
        objs.push(prop(
            &format!("Beacon Strip {tag}"),
            PrimitiveKind::Cube,
            Vec3::new(x * 0.90, 2.1, -2.12),
            Vec3::new(0.0, 0.0, if x < 0.0 { -7.0 } else { 7.0 }),
            Vec3::new(0.08, 3.1, 0.08),
            [1.0, 0.85, 0.06],
            0.1,
            0.2,
            2.6,
            SurfacePattern::Solid,
            0.0,
        ));
    }

    // Overhead Industrial Crossbeam
    objs.push(prop(
        "Gantry Crossbeam",
        PrimitiveKind::Cube,
        Vec3::new(0.0, 4.05, -2.5),
        Vec3::ZERO,
        Vec3::new(6.8, 0.42, 0.65),
        [0.18, 0.20, 0.24],
        0.82,
        0.34,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));
    // Cold Cyan Protocol Core holographic indicator bar
    objs.push(prop(
        "Protocol Core Bar",
        PrimitiveKind::Cube,
        Vec3::new(0.0, 3.80, -2.18),
        Vec3::ZERO,
        Vec3::new(2.8, 0.08, 0.08),
        [0.18, 0.82, 1.0],
        0.1,
        0.2,
        2.2,
        SurfacePattern::Solid,
        0.0,
    ));

    // 4. Industrial Tactical Cargo Crates & Concrete Blast Barriers
    objs.push(prop(
        "Tactical Crate L1",
        PrimitiveKind::Cube,
        Vec3::new(-2.1, 0.42, -1.1),
        Vec3::new(0.0, 24.0, 0.0),
        Vec3::new(0.95, 0.72, 0.72),
        [0.24, 0.27, 0.26],
        0.35,
        0.52,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));
    objs.push(prop(
        "Tactical Crate L2",
        PrimitiveKind::Cube,
        Vec3::new(-2.25, 0.96, -1.15),
        Vec3::new(0.0, 12.0, 0.0),
        Vec3::new(0.56, 0.36, 0.48),
        [0.95, 0.80, 0.08],
        0.25,
        0.42,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));
    objs.push(prop(
        "Blast Barrier R",
        PrimitiveKind::Cube,
        Vec3::new(2.25, 0.35, -1.2),
        Vec3::new(0.0, -28.0, 0.0),
        Vec3::new(1.35, 0.68, 0.36),
        [0.26, 0.28, 0.31],
        0.25,
        0.65,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));

    // 5. Originium Amber-Gold Crystal Cluster on a Containment Pedestal!
    objs.push(prop(
        "Originium Containment",
        PrimitiveKind::Cylinder,
        Vec3::new(1.75, 0.26, -1.75),
        Vec3::ZERO,
        Vec3::new(0.48, 0.20, 0.48),
        [0.18, 0.20, 0.23],
        0.75,
        0.35,
        0.0,
        SurfacePattern::Solid,
        0.0,
    ));
    objs.push(prop(
        "Originium Crystal Main",
        PrimitiveKind::Octahedron,
        Vec3::new(1.75, 0.92, -1.75),
        Vec3::new(8.0, 22.0, -10.0),
        Vec3::new(0.24, 0.72, 0.24),
        [1.0, 0.62, 0.10],
        0.25,
        0.15,
        2.5,
        SurfacePattern::Solid,
        18.0,
    ));

    objs
}
