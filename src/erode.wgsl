// One round of local erosion, step by step as `State::erode` in local.rs does it.
// Each step reads the neighbours in buffers that it does not write.

struct Size {
    // Cells on a side, their width, and the least flow that makes a channel.
    n: u32,
    h: f32,
    stream: f32,
    settle: f32,
}

// What does not change: how easily the rock wears, negative where the cell stays as
// it is, then flow and bed of the rivers of the atlas, and the ground of the atlas.
struct Setting {
    ease: f32,
    river: f32,
    bed: f32,
    full: f32,
}

@group(0) @binding(0) var<uniform> size: Size;
@group(0) @binding(1) var<storage, read> rain: array<f32>;
@group(0) @binding(2) var<storage, read> land: array<Setting>;
@group(0) @binding(3) var<storage, read_write> z: array<f32>;
@group(0) @binding(4) var<storage, read_write> next_z: array<f32>;
@group(0) @binding(5) var<storage, read_write> water: array<f32>;
@group(0) @binding(6) var<storage, read_write> next_water: array<f32>;
@group(0) @binding(7) var<storage, read_write> soil: array<f32>;
@group(0) @binding(8) var<storage, read_write> load: array<f32>;
@group(0) @binding(9) var<storage, read_write> moved: array<f32>;
// Part of the water that goes to each neighbour, two in each number. On 16 bits: what
// limits the graphics card is the traffic with its memory.
@group(0) @binding(10) var<storage, read_write> share: array<vec4<u32>>;
// Steepest way down. Later in the round, part of the load that goes on, 0 in a pit.
@group(0) @binding(11) var<storage, read_write> slope: array<f32>;
@group(0) @binding(12) var<storage, read_write> rate: array<f32>;

const NONE: f32 = 1e29;
// One over the way to a neighbour across a corner, in cells.
const CORNER: f32 = 0.70710678;
// Part of each drop that loose ground creeps down in one round.
const LOOSE: f32 = 0.01;

fn rim(p: vec2<u32>) -> bool {
    return p.x == 0u || p.y == 0u || p.x == size.n - 1u || p.y == size.n - 1u;
}

fn outside(p: vec2<u32>) -> bool {
    return p.x >= size.n || p.y >= size.n;
}

// The neighbours in the order of `AROUND`: south-west to north-east.
fn low_z(c: u32) -> vec4<f32> {
    let n = size.n;
    return vec4(z[c - n - 1u], z[c - n], z[c - n + 1u], z[c - 1u]);
}

fn high_z(c: u32) -> vec4<f32> {
    let n = size.n;
    return vec4(z[c + 1u], z[c + n - 1u], z[c + n], z[c + n + 1u]);
}

@compute @workgroup_size(16, 16)
fn route(@builtin(global_invocation_id) p: vec3<u32>) {
    if outside(p.xy) {
        return;
    }
    let c = p.y * size.n + p.x;
    if land[c].ease < 0.0 {
        share[c] = vec4(0u);
        slope[c] = 0.0;
        return;
    }
    let far = vec4(CORNER, 1.0, CORNER, 1.0) / size.h;
    let a = max(z[c] - low_z(c), vec4(0.0)) * far;
    let b = max(z[c] - high_z(c), vec4(0.0)) * far.yxwz;
    let low = a * a * a;
    let high = b * b * b;
    let total = 1e-30 + dot(low, vec4(1.0)) + dot(high, vec4(1.0));
    share[c] = vec4(
        pack2x16unorm(low.xy / total),
        pack2x16unorm(low.zw / total),
        pack2x16unorm(high.xy / total),
        pack2x16unorm(high.zw / total),
    );
    let most = max(a, b);
    slope[c] = max(max(most.x, most.y), max(most.z, most.w));
}

// Shares of what the neighbours hold that come here.
fn low_share(c: u32) -> vec4<f32> {
    let n = size.n;
    let v = vec4(share[c - n - 1u].w >> 16u, share[c - n].w & 0xffffu, share[c - n + 1u].z >> 16u, share[c - 1u].z & 0xffffu);
    return vec4<f32>(v) / 65535.0;
}

fn high_share(c: u32) -> vec4<f32> {
    let n = size.n;
    let v = vec4(share[c + 1u].y >> 16u, share[c + n - 1u].y & 0xffffu, share[c + n].x >> 16u, share[c + n + 1u].x & 0xffffu);
    return vec4<f32>(v) / 65535.0;
}

fn low_water(c: u32) -> vec4<f32> {
    let n = size.n;
    return vec4(water[c - n - 1u], water[c - n], water[c - n + 1u], water[c - 1u]);
}

fn high_water(c: u32) -> vec4<f32> {
    let n = size.n;
    return vec4(water[c + 1u], water[c + n - 1u], water[c + n], water[c + n + 1u]);
}

@compute @workgroup_size(16, 16)
fn hop(@builtin(global_invocation_id) p: vec3<u32>) {
    if outside(p.xy) {
        return;
    }
    let c = p.y * size.n + p.x;
    if rim(p.xy) {
        next_water[c] = water[c];
        return;
    }
    next_water[c] = rain[c] + dot(low_share(c), low_water(c)) + dot(high_share(c), high_water(c));
}

// What the water lifts and cuts, into `moved`, and how much of each drop creeps down.
@compute @workgroup_size(16, 16)
fn cut(@builtin(global_invocation_id) p: vec3<u32>) {
    if outside(p.xy) {
        return;
    }
    let c = p.y * size.n + p.x;
    let l = land[c];
    if l.ease < 0.0 {
        moved[c] = 0.0;
        rate[c] = 0.0;
        return;
    }
    let h = size.h;
    let s = slope[c];
    let around = dot(low_water(c) + high_water(c), vec4(1.0));
    let flow = max(0.68 * water[c] + 0.04 * around, l.river);
    let power = 70.0 * sqrt(flow) * s;
    var work = 0.0;
    if s > 0.0 {
        let channel = pow(min(flow / size.stream, 1.0), 1.7);
        work = min(min(0.035 * h, 0.22 * h * s), 0.042 * h * power * (0.025 + channel) + 0.2 * h * max(s - 0.65, 0.0));
        if l.bed < NONE {
            work = min(work, max(z[c] - l.bed, 0.0));
        }
    }
    let most = min(0.18 * h * s, 0.065 * h * power);
    let lifted = min(soil[c], max(2.0 * work, most));
    let taken = lifted + max(work - 0.5 * lifted, 0.0) * l.ease;
    moved[c] = taken;
    let drop = dot(max(z[c] - low_z(c), vec4(0.0)) + max(z[c] - high_z(c), vec4(0.0)), vec4(1.0));
    let creep = min(0.0025 * drop + min(soil[c], LOOSE * drop), max(0.035 * h - taken, 0.0));
    rate[c] = select(0.0, creep / max(drop, 1e-30), drop > 0.0);
}

// Lay `more` on a cell. Rivers carry off what falls into them.
fn lay(c: u32, ground: f32, loose: f32, more: f32) {
    let s = max(loose + more, 0.0);
    let v = ground + more;
    let over = min(max(v - land[c].bed, 0.0), s);
    soil[c] = s - over;
    next_z[c] = v - over;
}

@compute @workgroup_size(16, 16)
fn creep(@builtin(global_invocation_id) p: vec3<u32>) {
    if outside(p.xy) {
        return;
    }
    let c = p.y * size.n + p.x;
    if land[c].ease < 0.0 {
        next_z[c] = z[c];
        return;
    }
    let n = size.n;
    let low = low_z(c) - z[c];
    let high = high_z(c) - z[c];
    let from_low = vec4(rate[c - n - 1u], rate[c - n], rate[c - n + 1u], rate[c - 1u]);
    let from_high = vec4(rate[c + 1u], rate[c + n - 1u], rate[c + n], rate[c + n + 1u]);
    let comes = dot(from_low, max(low, vec4(0.0))) + dot(from_high, max(high, vec4(0.0)));
    let goes = rate[c] * dot(max(-low, vec4(0.0)) + max(-high, vec4(0.0)), vec4(1.0));
    lay(c, z[c] - moved[c], max(soil[c] - moved[c], 0.0), comes - goes);
    // What still moves goes on with what has just been lifted.
    load[c] += moved[c];
    let flow = max(water[c], land[c].river);
    slope[c] = select(0.0, exp(-size.settle * rain[c] / max(flow, 1e-12)), slope[c] > 0.0);
}

@compute @workgroup_size(16, 16)
fn carry(@builtin(global_invocation_id) p: vec3<u32>) {
    if outside(p.xy) {
        return;
    }
    let c = p.y * size.n + p.x;
    if rim(p.xy) {
        moved[c] = 0.0;
        return;
    }
    let n = size.n;
    let low = vec4(load[c - n - 1u], load[c - n], load[c - n + 1u], load[c - 1u]);
    let high = vec4(load[c + 1u], load[c + n - 1u], load[c + n], load[c + n + 1u]);
    let held = select(load[c], 0.0, slope[c] > 0.0);
    moved[c] = held + dot(low_share(c), low) + dot(high_share(c), high);
}

// Part of the load goes on, the rest settles, but never higher than the ground around.
@compute @workgroup_size(16, 16)
fn settle(@builtin(global_invocation_id) p: vec3<u32>) {
    if outside(p.xy) {
        return;
    }
    let c = p.y * size.n + p.x;
    if land[c].ease < 0.0 {
        load[c] = 0.0;
        next_z[c] = z[c];
        return;
    }
    let most = max(low_z(c), high_z(c));
    let high = max(max(most.x, most.y), max(most.z, most.w));
    let room = 0.5 * max(min(high, land[c].full) - z[c], 0.0);
    let laid = min(moved[c] * (1.0 - slope[c]), room);
    load[c] = moved[c] - laid;
    lay(c, z[c], soil[c], laid);
}
