//! Local erosion on the graphics card, one level of one region at a time. The steps
//! are those of `State::erode`, in `erode.wgsl`.

use crate::local::{CARRIED, HOPS, SETTLE, Setting, State, ease};
use bytemuck::{Pod, Zeroable, cast_slice};
use rayon::prelude::*;
use std::num::NonZeroU64;
use std::sync::Mutex;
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
    /// Kept from one region to the next: making them takes as long as the work itself.
    buffers: Mutex<Option<Buffers>>,
    /// Bytes to take of the card at most, where it should do with less than it has.
    pub most: Option<usize>,
}

/// Room for regions of up to `cells` cells.
struct Buffers {
    cells: usize,
    size: wgpu::Buffer,
    /// In the order of the bindings, after `size`.
    cell: Vec<wgpu::Buffer>,
    read: wgpu::Buffer,
}

/// Numbers in a cell of each buffer: runoff, setting, ground and its copy, water and its
/// copy, soil, load, what moves, shares, slope and rate of the creep.
const WIDTHS: [usize; 12] = [1, 4, 1, 1, 1, 1, 1, 1, 1, 4, 1, 1];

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
            buffers: Mutex::new(None),
            most: None,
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

    /// Bytes of the card that a region of `cells` cells takes.
    pub fn bytes(cells: usize) -> usize {
        4 * cells * (WIDTHS.iter().sum::<usize>() + 4)
    }

    /// Whether a region of `cells` cells fits. Asks for the room, and keeps it.
    pub fn fits(&self, cells: usize) -> bool {
        let limits = self.device.limits();
        let widest = 16 * cells as u64;
        if self.most.is_some_and(|most| Self::bytes(cells) > most)
            || widest > limits.max_storage_buffer_binding_size
            || widest > limits.max_buffer_size
        {
            return false;
        }
        let mut kept = self.buffers.lock().expect("no other thread failed");
        if kept.as_ref().is_some_and(|b| b.cells >= cells) {
            return true;
        }
        // The old ones go first, or both would need room.
        *kept = None;
        _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffers = self.buffers(cells);
        let full = pollster::block_on(scope.pop()).is_some();
        if !full {
            *kept = Some(buffers);
        }
        !full
    }

    fn buffers(&self, cells: usize) -> Buffers {
        let all = U::STORAGE | U::COPY_DST | U::COPY_SRC;
        Buffers {
            cells,
            size: self.buffer(size_of::<Size>(), U::UNIFORM | U::COPY_DST),
            cell: WIDTHS.map(|w| self.buffer(4 * w * cells, all)).into(),
            read: self.buffer(16 * cells, U::COPY_DST | U::MAP_READ),
        }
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
            .into_par_iter()
            .map(|c| {
                let ease = if set.fixed[c] {
                    -1.0
                } else {
                    ease(set.rock[c])
                };
                [ease, set.river[c], set.bed[c].min(1e30), state.full[c]]
            })
            .collect();
        assert!(
            self.fits(cells),
            "the region is too large for the graphics card"
        );
        let kept = self.buffers.lock().expect("no other thread failed");
        let buffers = kept.as_ref().expect("just made");
        self.queue
            .write_buffer(&buffers.size, 0, bytemuck::bytes_of(&size));
        let fill = [
            (0, cast_slice(&set.rain)),
            (1, cast_slice(&land)),
            (2, cast_slice(&state.z)),
            (4, cast_slice(&state.water)),
            (6, cast_slice(&state.soil)),
            (7, cast_slice(&state.load)),
        ];
        for (k, bytes) in fill {
            self.queue.write_buffer(&buffers.cell[k], 0, bytes);
        }
        let group = |swap_z: bool, swap_water: bool| {
            let mut order: [usize; 12] = std::array::from_fn(|k| k);
            if swap_z {
                order.swap(2, 3);
            }
            if swap_water {
                order.swap(4, 5);
            }
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: buffers.size.as_entire_binding(),
            }];
            entries.extend(order.iter().zip(1..).map(|(&k, binding)| {
                let part = wgpu::BufferBinding {
                    buffer: &buffers.cell[k],
                    offset: 0,
                    size: NonZeroU64::new(4 * (WIDTHS[k] * cells) as u64),
                };
                wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::Buffer(part),
                }
            }));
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
        let order = [2 + swap_z as usize, 6, 4 + swap_water as usize, 7];
        let one = 4 * cells as u64;
        let read = &buffers.read;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for (k, from) in order.into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(&buffers.cell[from], 0, read, k as u64 * one, one);
        }
        self.queue.submit([encoder.finish()]);
        read.map_async(wgpu::MapMode::Read, ..4 * one, |result| {
            result.expect("memory of the graphics card")
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the graphics card answers");
        let bytes = read.get_mapped_range(..4 * one).expect("mapped above");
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
        drop(bytes);
        read.unmap();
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
            rock: vec![crate::rock::LIMESTONE; cells],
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
        // Written so that what is not a number is far.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        for (a, b) in [
            (&here.z, &there.z),
            (&here.soil, &there.soil),
            (&here.load, &there.load),
        ] {
            let far = a.iter().zip(b).filter(|(a, b)| !((*a - *b).abs() <= 0.05));
            assert!(far.count() < cells / 100);
        }
        let far = here.water.iter().zip(&there.water);
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let far = far.filter(|(a, b)| !((*a - *b).abs() <= 0.01 * *a));
        assert!(far.count() < cells / 100);
    }
}
