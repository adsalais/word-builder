//! Local erosion on the graphics card, one level of one region at a time. The steps
//! are those of `State::erode`, in `erode.wgsl`.

use crate::local::{CARRIED, HOPS, SETTLE, Setting, State};
use bytemuck::{Pod, Zeroable, cast_slice};
use wgpu::BufferUsages as U;

/// Rounds sent at once. Longer work could freeze a screen on the same card.
const BATCH: usize = 4;

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    /// In the order of `STEPS`.
    pipelines: Vec<wgpu::ComputePipeline>,
    pub name: String,
}

const STEPS: [&str; 6] = ["route", "hop", "cut", "creep", "carry", "settle"];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Size {
    n: u32,
    h: f32,
    stream: f32,
    settle: f32,
}

impl Gpu {
    /// The fastest graphics card, or none.
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        let wish = wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wish)).ok()?;
        let module = device.create_shader_module(wgpu::include_wgsl!("erode.wgsl"));
        let entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match binding {
                    0 => wgpu::BufferBindingType::Uniform,
                    k => wgpu::BufferBindingType::Storage { read_only: k < 3 },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entries: Vec<_> = (0..13).map(entry).collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let all = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = STEPS.map(|step| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(step),
                layout: Some(&all),
                module: &module,
                entry_point: Some(step),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Some(Gpu {
            name: adapter.get_info().name,
            device,
            queue,
            layout,
            pipelines: pipelines.into(),
        })
    }

    fn buffer(&self, bytes: usize, usage: U) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes as u64,
            usage,
            mapped_at_creation: false,
        })
    }

    fn filled(&self, bytes: &[u8], usage: U) -> wgpu::Buffer {
        let buffer = self.buffer(bytes.len(), usage | U::COPY_DST | U::COPY_SRC);
        self.queue.write_buffer(&buffer, 0, bytes);
        buffer
    }

    /// The same as `State::erode`, on `n` by `n` cells of `h` metres.
    pub(crate) fn erode(&self, state: &mut State, n: usize, h: f32, set: &Setting, rounds: usize) {
        let cells = n * n;
        if state.water.is_empty() {
            state.water = set.rain.clone();
        }
        let size = Size {
            n: n as u32,
            h,
            stream: 0.003 * h / 80.0,
            settle: SETTLE,
        };
        let land: Vec<[f32; 4]> = (0..cells)
            .map(|c| {
                let ease = if set.fixed[c] { -1.0 } else { set.ease[c] };
                [ease, set.river[c], set.bed[c].min(1e30), state.full[c]]
            })
            .collect();
        let size = self.filled(bytemuck::bytes_of(&size), U::UNIFORM);
        let rain = self.filled(cast_slice(&set.rain), U::STORAGE);
        let land = self.filled(cast_slice(&land), U::STORAGE);
        let z = self.filled(cast_slice(&state.z), U::STORAGE);
        let water = self.filled(cast_slice(&state.water), U::STORAGE);
        let soil = self.filled(cast_slice(&state.soil), U::STORAGE);
        let load = self.filled(cast_slice(&state.load), U::STORAGE);
        let spare = |values: usize| self.buffer(4 * values * cells, U::STORAGE | U::COPY_SRC);
        let (next_z, next_water, moved) = (spare(1), spare(1), spare(1));
        let (share, slope, rate) = (spare(4), spare(1), spare(1));
        let group = |swap_z: bool, swap_water: bool| {
            let pair = |a, b, swap: bool| if swap { [b, a] } else { [a, b] };
            let [z, next_z] = pair(&z, &next_z, swap_z);
            let [water, next_water] = pair(&water, &next_water, swap_water);
            let all = [
                &size, &rain, &land, z, next_z, water, next_water, &soil, &load, &moved, &share,
                &slope, &rate,
            ];
            let entries: Vec<_> = (0..)
                .zip(all)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &entries,
            })
        };
        let groups =
            [false, true].map(|swap_z| [false, true].map(|swap_water| group(swap_z, swap_water)));
        let (mut swap_z, mut swap_water) = (false, false);
        let wide = n.div_ceil(16) as u32;
        let mut left = rounds;
        while left > 0 {
            let batch = left.min(BATCH);
            left -= batch;
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let mut run = |step: usize, swap_z: bool, swap_water: bool| {
                    pass.set_pipeline(&self.pipelines[step]);
                    pass.set_bind_group(0, &groups[swap_z as usize][swap_water as usize], &[]);
                    pass.dispatch_workgroups(wide, wide, 1);
                };
                for _ in 0..batch {
                    run(0, swap_z, swap_water);
                    for _ in 0..HOPS {
                        run(1, swap_z, swap_water);
                        swap_water = !swap_water;
                    }
                    run(2, swap_z, swap_water);
                    run(3, swap_z, swap_water);
                    swap_z = !swap_z;
                    for _ in 0..CARRIED {
                        run(4, swap_z, swap_water);
                        run(5, swap_z, swap_water);
                        swap_z = !swap_z;
                    }
                }
            }
            self.queue.submit([encoder.finish()]);
        }
        // Read back what the next level needs.
        let z = if swap_z { &next_z } else { &z };
        let water = if swap_water { &next_water } else { &water };
        let one = 4 * cells as u64;
        let read = self.buffer(4 * one as usize, U::COPY_DST | U::MAP_READ);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for (k, from) in [z, &soil, water, &load].into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(from, 0, &read, k as u64 * one, one);
        }
        self.queue.submit([encoder.finish()]);
        read.map_async(wgpu::MapMode::Read, .., |result| {
            result.expect("memory of the graphics card")
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the graphics card answers");
        let bytes = read.get_mapped_range(..).expect("mapped above");
        let values: &[f32] = cast_slice(&bytes);
        let State {
            z,
            soil,
            water,
            load,
            ..
        } = state;
        for (to, from) in [z, soil, water, load].into_iter().zip(values.chunks(cells)) {
            to.copy_from_slice(from);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local::Frame;
    use crate::noise::Noise;

    /// The card may round otherwise, and one stream may take another way for it, but
    /// the land is the same.
    #[test]
    fn the_card_carves_the_same_land() {
        let Some(gpu) = Gpu::new() else {
            eprintln!("no graphics card: nothing compared");
            return;
        };
        let frame = Frame {
            corner: [0.0; 2],
            n: 150,
            h: 80.0,
        };
        let cells = frame.n * frame.n;
        let hills = Noise::new(3, 1, 2500.0);
        let at = |c: usize| ((c % frame.n) as f64 * 80.0, (c / frame.n) as f64 * 80.0);
        let ground = |c: usize| (600.0 + 250.0 * hills.at(at(c).0, at(c).1)) as f32;
        let z: Vec<f32> = (0..cells).map(ground).collect();
        let edge = |c: usize| {
            let (i, j) = (c / frame.n, c % frame.n);
            i == 0 || j == 0 || i == frame.n - 1 || j == frame.n - 1
        };
        // A river crosses the middle, and a lake lies beside it.
        let river = |c: usize| c / frame.n == 75;
        let lake =
            |c: usize| (20..30).contains(&(c / frame.n)) && (40..60).contains(&(c % frame.n));
        let set = Setting {
            fixed: (0..cells).map(|c| edge(c) || lake(c)).collect(),
            wet: (0..cells).map(lake).collect(),
            river: (0..cells)
                .map(|c| if river(c) { 5.0 } else { 0.0 })
                .collect(),
            bed: (0..cells)
                .map(|c| if river(c) { 300.0 } else { f32::INFINITY })
                .collect(),
            rain: vec![1e-4; cells],
            ease: vec![0.6; cells],
        };
        let start = || State {
            full: z.iter().map(|z| z + 2.0).collect(),
            z: z.clone(),
            soil: vec![1.0; cells],
            water: Vec::new(),
            load: vec![0.0; cells],
        };
        // More than one batch, and an odd number of swaps.
        let rounds = 2 * BATCH + 1;
        let (mut here, mut there) = (start(), start());
        here.erode(&frame, &set, rounds);
        gpu.erode(&mut there, frame.n, frame.h as f32, &set, rounds);
        let changed = here.z.iter().zip(&z).filter(|(a, b)| (*a - *b).abs() > 1.0);
        assert!(changed.count() > cells / 10);
        for (a, b) in [
            (&here.z, &there.z),
            (&here.soil, &there.soil),
            (&here.load, &there.load),
        ] {
            let far = a.iter().zip(b).filter(|(a, b)| (*a - *b).abs() > 0.05);
            assert!(far.count() < cells / 100);
        }
        let far = here.water.iter().zip(&there.water);
        assert!(far.filter(|(a, b)| (*a - *b).abs() > 0.01 * *a).count() < cells / 100);
    }
}
