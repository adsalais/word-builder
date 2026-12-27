//! One world and its history, in steps of 2000 years.

use crate::beaches::{bay, embrace, exposure};
use crate::beds::{self, Beds};
use crate::coast::{Shelf, waves};
use crate::continent::{Continent, MARGIN};
use crate::crust::{self, Flexure, Folding};
use crate::fjords::{self, Fjords, Land, Piece};
use crate::flood::{basins, flooded, ocean};
use crate::fourier::blur;
use crate::geology::{self, Geology};
use crate::grid::{AROUND, Grid, add, each, ramp, update};
use crate::hollows::{Hollows, Scene};
use crate::ice::{Ice, WINDOW};
use crate::landforms;
use crate::plants;
use crate::rain::{Climate, climate};
use crate::reefs::{self, Chain};
use crate::rivers::{Flow, Routes};
use crate::rock::{self, Column, Layers};
use crate::shores;
use crate::slopes::{Moved, Slopes, aquifer, capacity, gravity};
use crate::tables::{FIRM, RISE, Tables};
use crate::volcano::{Eruption, run};
use crate::zones;
use rayon::prelude::*;

/// Years in one epoch.
pub const DT: f64 = 2000.0;
/// Seconds in a year.
pub const YEAR: f64 = 31557600.0;
/// Largest long-term change of sea level per epoch, in metres.
const DRIFT: f64 = 12.0;
/// Each world is played alone, so each one must hold a hot desert. Target share
/// of the land.
const DESERTS: f64 = 0.05;
/// Epochs averaged in the river sediment record.
const MEMORY: f64 = 5.0;
/// Vent number of the hot spot, after those of the arcs.
const HOT_SPOT: u64 = 20;

/// Level of the chunks that the map is made of: 83.9 km wide, or 64 cells of
/// level 17, as the chunks of the game are 64 cells wide.
pub const CHUNK: u32 = 23;

pub struct Settings {
    pub seed: u64,
    /// Extent to the east and to the north, in chunks of `CHUNK`.
    pub size: (usize, usize),
    /// Level of the cells, 17 to 19: their side is 2^cell cm.
    pub cell: u32,
    /// Target share of the map above the sea, lakes included.
    pub land: f64,
}

impl Settings {
    /// A tall map gives each climate more room.
    pub fn new(seed: u64) -> Self {
        Settings {
            seed,
            size: (9, 15),
            cell: 17,
            land: 0.5,
        }
    }
}

/// One line of the history.
#[derive(Clone, Copy)]
pub struct Entry {
    pub year: f64,
    pub level: f64,
    pub peak: f64,
    pub ice: f64,
    pub lava: f64,
    pub water: f64,
    /// Largest river in m3/s.
    pub river: f64,
    /// Sediment lost to the deep sea.
    pub export: f64,
}

pub struct World {
    pub seed: u64,
    pub grid: Grid,
    land: f64,
    continent: Continent,
    pub tables: Tables,
    pub fjords: Fjords,
    pub(crate) layers: Layers,
    pub geology: Geology,
    /// Ease of wearing and permeability before layers are known.
    pub(crate) background: Vec<(f64, f64)>,
    folding: Folding,
    flexure: Flexure,
    vents: Vec<[f64; 2]>,
    hot: [f64; 2],
    hot_motion: [f64; 2],

    pub chain: Chain,
    /// Wonders of the end of the run. `World::hollow` makes them.
    pub hollows: Hollows,

    epoch: usize,
    datum: f64,
    dryness: f64,
    /// Infiltration, and water running off, during the last epoch.
    infiltration: Vec<f64>,
    pub(crate) runoff: Vec<f64>,

    pub initial: Vec<f64>,
    /// Ground, sediment included. `level` is the height of the sea.
    pub z: Vec<f64>,
    pub level: f64,
    pub lat: Vec<f64>,
    /// Mean temperature at sea level.
    pub temp: Vec<f64>,
    pub stock: Vec<f64>,
    pub water: Vec<f64>,
    pub ground: Vec<f64>,
    pub springs: Vec<f64>,
    pub waves: Vec<f64>,
    /// How plants hold the ground, 0.5 where they change nothing.
    pub(crate) roots: Vec<f64>,
    pub ice: Ice,
    pub beds: Beds,
    pub rock: Vec<u8>,
    pub weathered: Vec<f64>,
    pub erodibility: Vec<f64>,
    pub perm: Vec<f64>,
    pub folds: Vec<f64>,
    pub isostasy: Vec<f64>,
    pub uplift: Vec<f64>,
    /// Epoch of the last strong uplift.
    pub last: Vec<u16>,
    pub lava: Vec<f64>,
    /// What plants have not yet covered of it.
    pub fresh: Vec<f64>,
    pub wave_cut: Vec<f64>,
    pub river_cut: Vec<f64>,
    pub deposits: Vec<f64>,
    pub local_debris: Vec<f64>,
    pub sediment_flux: Vec<f64>,
    pub settling: Vec<f64>,
    pub falls: Vec<f64>,
    pub slides: Vec<f64>,
    pub creep: Vec<f64>,
    pub colluvium: Vec<f64>,
    pub history: Vec<Entry>,
}

/// Water over the whole map at one moment.
pub struct Waters {
    pub flow: Flow,
    pub climate: Climate,
    /// Depth of the lakes.
    pub stored: Vec<f64>,
    recharge: Vec<f64>,
    /// Ground above the sea, and how floods have changed it. Only known at the
    /// end of a world.
    pub z: Vec<f64>,
    pub silt: Vec<f64>,
    /// What old glaciers took from the ground, already in `z`, and where.
    pub cut: Vec<f64>,
    pub troughs: Vec<Piece>,
    /// Glaciers in the valleys, and the depth of their ice.
    pub glaciers: Vec<Piece>,
    pub tongues: Vec<f64>,
}

impl World {
    pub fn new(settings: &Settings) -> Self {
        let Settings {
            seed,
            size,
            cell,
            land,
        } = *settings;
        assert!(
            (17..=19).contains(&cell),
            "cells of level 17 to 19: 1.3, 2.6 or 5.2 km"
        );
        assert!((0.2..=0.65).contains(&land), "land share from 0.2 to 0.65");
        let fits = |side: usize| (6..=18).contains(&side);
        assert!(
            fits(size.0) && fits(size.1),
            "sides of 6 to 18 chunks of 83.9 km"
        );
        let grid = Grid::padded(size.0 << (CHUNK - cell), size.1 << (CHUNK - cell), cell);
        let n = grid.cells();
        let lat = zones::latitude(seed, &grid);
        let mut continent = Continent::new(seed, &grid, land);
        let tables = Tables::new(seed, &grid, &mut continent, &lat);
        let fjords = Fjords::new(seed, &grid, &continent, &lat);
        let chain = reefs::chain(seed, &grid, &mut continent, &lat);
        let geology = Geology::new(seed, &grid, &continent, &tables, &fjords.swell);
        landforms::shape(seed, &grid, &geology, &mut continent, |c| {
            if chain.lava.get(c).is_some_and(|v| *v > 0.0) {
                return 0.0;
            }
            (1.0 - tables.part[c]) * (1.0 - fjords.swell[c].clamp(0.0, 1.0))
        });
        let z = continent.height.clone();
        // Thin oceanic crust moves as a whole, with little folding.
        let root = blur(&z, grid.cols, 30000.0 / grid.h);
        let firm = each(n, |c| {
            continent.mask[c]
                * ((root[c] + 120.0) / 1050.0).clamp(0.0, 1.0)
                * (1.0 - 0.9 * tables.part[c])
        });
        let normal: Vec<_> = continent.boundary.iter().map(|b| b.normal).collect();
        let folding = Folding::new(&grid, &normal, &continent.rock, &firm);
        let perm: Vec<f64> = grid
            .noise(seed, 140, 48000.0)
            .iter()
            .map(|v| (0.15 + 0.3 * v).clamp(0.0, 0.8))
            .collect();
        let (vents, hot, hot_motion) = volcanoes(seed, &grid, &continent);
        let zero = || vec![0.0; n];
        let mut world = World {
            seed,
            grid,
            land,
            layers: Layers::new(seed),
            geology,
            background: each(n, |c| (continent.rock[c], perm[c])),
            folding,
            flexure: Flexure::new(&grid),
            vents,
            hot,
            hot_motion,
            chain,
            hollows: Hollows::default(),
            epoch: 0,
            datum: 0.0,
            dryness: 0.5,
            infiltration: zero(),
            runoff: zero(),
            initial: z.clone(),
            z,
            level: 0.0,
            lat,
            temp: zero(),
            stock: zero(),
            water: zero(),
            ground: zero(),
            springs: zero(),
            waves: zero(),

            roots: vec![0.5; n],
            ice: Ice::new(n),
            beds: Beds::new(n),
            rock: Vec::new(),
            weathered: zero(),
            erodibility: continent.rock.clone(),
            perm,
            folds: zero(),
            isostasy: zero(),
            uplift: zero(),
            last: vec![0; n],
            lava: zero(),
            fresh: zero(),
            wave_cut: zero(),
            river_cut: zero(),
            deposits: zero(),
            local_debris: zero(),
            sediment_flux: zero(),
            settling: zero(),
            falls: zero(),
            slides: zero(),
            creep: zero(),
            colluvium: zero(),
            history: Vec::new(),
            continent,
            tables,
            fjords,
        };
        if !world.chain.lava.is_empty() {
            let old = &world.chain.lava;
            world.beds.erupt(0, &mut world.stock, old, &vec![true; n]);
            world.lava = old.clone();
        }
        world.check();
        world.expose();
        world
    }

    /// The simulation needs open sea all around the map.
    fn check(&self) {
        let g = &self.grid;
        let margin = g.pad + (MARGIN / g.h) as usize;
        let inside = |i: usize, n: usize| (margin..n - margin).contains(&i);
        for (c, z) in self.z.iter().enumerate() {
            assert!(z.is_finite());
            let (i, j) = (c / g.cols, c % g.cols);
            assert!(
                inside(i, g.rows) && inside(j, g.cols) || *z < self.level,
                "land at the frame"
            );
        }
    }

    /// Folds older than the run. The rock layers follow them, but the crust has
    /// long since balanced their weight.
    pub fn all_folds(&self, c: usize) -> f64 {
        self.folds[c] + self.continent.old_folds[c]
    }

    /// What the rock layers under a cell depend on. `cap` is as in `Beds::caps`.
    pub(crate) fn column(&self, c: usize, cap: i16) -> Column {
        let thick = (cap as f64).abs() * 0.25;
        Column {
            before: self.initial[c],
            datum: self.initial[c] + self.uplift[c] - self.level,
            folds: self.all_folds(c),
            cap: thick,
            hot: if cap < 0 { thick } else { 0.0 },
            base: self.z[c] - self.level - self.stock[c] - thick,
            level: self.level,
            table: self.table(c),
            kind: self.geology.kind[c],
            warp: self.geology.warp[c],
        }
    }

    /// Style of the tableland under a cell, and the top of its beds above the
    /// sea.
    pub(crate) fn table(&self, c: usize) -> Option<(u8, f64)> {
        let style = self.tables.style(c).filter(|_| self.tables.part[c] > 0.3);
        style.map(|style| (style, self.table_top(c)))
    }

    pub(crate) fn table_top(&self, c: usize) -> f64 {
        self.tables.top[c] + self.uplift[c] - self.level
    }

    /// Find which rock lies at the surface, and how it wears.
    fn expose(&mut self) {
        let caps = self.beds.caps();
        let rock = each(self.z.len(), |c| {
            if let Some(rock) = self.beds.top[c].rock {
                return geology::young(self.geology.kind[c], rock);
            }
            let bed = self.z[c] - self.level - self.stock[c];
            self.layers
                .at(self.grid.place(c), bed, &self.column(c, caps[c]))
        });
        if !self.rock.is_empty() {
            let before = &self.rock;
            update(&mut self.weathered, |c, v| {
                if rock[c] != before[c] {
                    *v = 0.0;
                }
            });
        }
        self.rock = rock;
        let now = |c: usize| rock::physical(self.rock[c], self.weathered[c]);
        update(&mut self.erodibility, |c, v| {
            *v = rock::ease(now(c).0, self.background[c].0) * (1.0 - FIRM * self.tables.part[c])
        });
        update(&mut self.perm, |c, v| {
            *v = 0.65 * now(c).1 + 0.35 * self.background[c].1
        });
    }

    pub fn step(&mut self) -> Entry {
        let before = self.solids();
        self.epoch += 1;
        let phase = (self.epoch - 1) % 50 + 1;
        // Two glaciations in 100 000 years.
        let cold = (std::f64::consts::PI * phase as f64 / 25.0).sin().powi(2);
        self.temp = each(self.z.len(), |c| zones::sea_level(self.lat[c], cold));
        self.drift();
        self.level = self.datum - 75.0 * cold;
        self.rise(phase);
        self.erupt();
        self.expose();

        let bed = each(self.z.len(), |c| self.z[c] - self.stock[c]);
        let mut kept = self.stock.clone();
        let waters = self.rain_and_ice(&mut kept);
        let export = self.landscape(&waters.flow, &mut kept);
        self.slide(&waters.climate, &mut kept);
        let cut = each(self.z.len(), |c| bed[c] - self.z[c] + self.stock[c]);
        self.weather(&waters.climate, &cut);
        self.record(&waters.flow.routes, &kept, &cut);
        self.expose();
        self.check();
        assert!(
            (self.solids() + export - before).abs() < 1e-3,
            "rock was lost"
        );

        let largest = |v: &[f64]| v.par_iter().copied().reduce(|| f64::NEG_INFINITY, f64::max);
        let entry = Entry {
            year: self.epoch as f64 * DT,
            level: self.level,
            peak: self
                .grid
                .core()
                .map(|c| self.z[c])
                .fold(f64::NEG_INFINITY, f64::max),
            ice: largest(&self.ice.depth),
            lava: self.lava.iter().sum(),
            water: self.water.iter().sum(),
            river: largest(&waters.flow.q) / YEAR,
            export,
        };
        self.history.push(entry);
        entry
    }

    /// What the next epoch brings, for those who wait.
    pub fn tells(&self) -> String {
        // (The ice is thickest in the epochs 12 and 37: see `step`.)
        let phase = self.epoch % 50;
        let what = match phase {
            0..6 => "plates move and mountains rise",
            6..11 | 31..36 => "ice spreads from the north",
            11..16 | 36..41 => "glaciers dig their valleys",
            16..24 => "the ice melts and the sea rises",
            24..31 => "volcanoes and rivers shape the land",
            _ => "rivers build their deltas",
        };
        format!("year {}: {what}", self.epoch * DT as usize)
    }

    /// Rock and soil that only transport can change.
    fn solids(&self) -> f64 {
        // Billions of metres in all: carry the rounding errors along.
        let sum = |v: &[f64]| {
            let (mut sum, mut lost) = (0.0f64, 0.0);
            for &v in v {
                let next = sum + v;
                lost += if sum.abs() >= v.abs() {
                    (sum - next) + v
                } else {
                    (v - next) + sum
                };
                sum = next;
            }
            sum + lost
        };
        sum(&self.z) + sum(&self.ice.debris) - sum(&self.lava) - sum(&self.uplift)
    }

    /// Move the sea between glaciations slowly, to hold the share of land.
    fn drift(&mut self) {
        let z = each(self.z.len(), |c| self.z[c] - self.datum);
        let reached = flooded(&self.grid, &z, -DRIFT, DRIFT);
        let mut heights: Vec<f64> = self.grid.core().map(|c| reached[c]).collect();
        heights.par_sort_unstable_by(f64::total_cmp);
        let cells = heights.len() as f64;
        let error = |shift: f64| {
            let sea = heights.partition_point(|&v| v <= shift);
            (heights.len() - sea) as f64 / cells - self.land
        };
        // The share jumps when the sea breaches a low plain, so test connected
        // flooding. The error decreases with the shift. Keep the best trial.
        let still = error(0.0);
        let (mut low, mut high) = if still > 0.0 {
            (0.0, DRIFT)
        } else {
            (-DRIFT, 0.0)
        };
        let end = if still > 0.0 { high } else { low };
        let mut trials = vec![(0.0, still), (end, error(end))];
        if still * trials[1].1 < 0.0 {
            for _ in 0..4 {
                let middle = (low + high) / 2.0;
                let e = error(middle);
                trials.push((middle, e));
                if e > 0.0 { low = middle } else { high = middle }
            }
        }
        let cost = |t: &(f64, f64)| (t.1.abs(), t.0.abs());
        trials.sort_by(|a, b| cost(a).partial_cmp(&cost(b)).unwrap());
        let shift = trials[0].0;
        self.datum += shift;
        if self.chain.lava.is_empty() {
            return;
        }
        // Coral takes its lime from the sea, so it counts as uplift.
        let dz = each(self.z.len(), |c| {
            let depth = self.datum - shift - self.z[c];
            self.chain.coral(c, shift, self.initial[c], depth)
        });
        self.beds.tilt(&self.grid, &dz, None);
        add(&mut self.uplift, &dz);
        add(&mut self.z, &dz);
    }

    /// Plates push the crust up and fold it, and it sinks under its load.
    fn rise(&mut self, phase: usize) {
        let mut dz = self.continent.forcing(&self.grid, phase);
        let (swell, highland) = (&self.tables.swell, &self.fjords.swell);
        update(&mut dz, |c, v| {
            *v = *v * (1.0 - 0.8 * swell[c]) + RISE * swell[c] + fjords::RISE * highland[c]
        });
        let (folded, sheared) = self.folding.advance(&dz, &self.z);
        add(&mut self.folds, &folded);
        add(&mut dz, &folded);
        self.beds.tilt(&self.grid, &dz, Some(&sheared));
        add(&mut self.uplift, &dz);
        add(&mut self.z, &dz);
        let epoch = self.epoch as u16;
        update(&mut self.last, |c, v| {
            if dz[c] >= 10.0 {
                *v = epoch;
            }
        });
        // Folds pile rock on the plate, so their relief weighs on it. Broad
        // uplift counts as already balanced by a deep root, and isostatic motion
        // is a response. Both are left out, as is the changing weight of the sea.
        let load = each(dz.len(), |c| {
            let solid = self.z[c] - self.initial[c] - self.uplift[c] + self.folds[c];
            crust::ROCK * (solid + self.ice.debris[c]) + crust::WATER * self.ice.depth[c]
        });
        let dz = self.flexure.change(&self.isostasy, &load, DT);
        self.beds.tilt(&self.grid, &dz, None);
        add(&mut self.isostasy, &dz);
        add(&mut self.uplift, &dz);
        add(&mut self.z, &dz);
    }

    fn erupt(&mut self) {
        /// Part of the fresh lava that is still bare after an epoch.
        const BARE: f64 = 0.45;
        update(&mut self.fresh, |_, v| *v *= BARE);
        let k = self.epoch;
        let active = (0..self.vents.len()).filter(|i| [1, 2].contains(&((k + 3 * i) % 11)));
        let mut pulse = vec![0.0; self.z.len()];
        let mut any = false;
        for i in active {
            any = true;
            let at = self.vents[i];
            Eruption {
                at,
                height: 155.0,
                vent: i as u64,
                epoch: k as u64,
            }
            .pour(self.seed, &self.grid, &mut pulse);
        }
        let mut hot = vec![0.0; self.z.len()];
        if k % 5 == 1 {
            any = true;
            // The plate moves over the source, which leaves a chain behind.
            let back = (k - 1) as f64 * 1250.0;
            let at = [0, 1].map(|a| self.hot[a] - self.hot_motion[a] * back);
            Eruption {
                at,
                height: 205.0,
                vent: HOT_SPOT,
                epoch: k as u64,
            }
            .pour(self.seed, &self.grid, &mut hot);
            add(&mut pulse, &hot);
            hot = run(&self.grid, &self.z, hot);
        }
        let mut isle = vec![0.0; self.z.len()];
        if let Some(at) = self.chain.vent.filter(|_| k % 5 == 3) {
            any = true;
            Eruption {
                at,
                height: 130.0,
                vent: HOT_SPOT + 1,
                epoch: k as u64,
            }
            .pour(self.seed, &self.grid, &mut isle);
            isle = run(&self.grid, &self.z, isle);
        }
        if !any {
            return;
        }
        let mut lava = run(&self.grid, &self.z, pulse);
        update(&mut lava, |c, v| *v = *v * self.continent.mask[c] + isle[c]);
        let hot = each(lava.len(), |c| {
            hot[c] * self.continent.mask[c] + isle[c] > lava[c] * 0.5
        });
        self.beds.erupt(k as u16, &mut self.stock, &lava, &hot);
        add(&mut self.z, &lava);
        add(&mut self.lava, &lava);
        add(&mut self.fresh, &lava);
        update(&mut self.weathered, |c, v| *v *= (-lava[c] / 2.0).exp());
    }

    fn above_sea(&self) -> Vec<f64> {
        each(self.z.len(), |c| self.z[c] - self.level)
    }

    fn climate(&self, z: &[f64], sea: &[bool]) -> Climate {
        climate(
            &self.grid,
            z,
            sea,
            &self.water,
            &self.temp,
            &self.lat,
            self.dryness,
        )
    }

    /// Rain, glaciers, ground water, then rivers and lakes.
    fn rain_and_ice(&mut self, kept: &mut [f64]) -> Waters {
        let n = self.z.len();
        let z = self.above_sea();
        let mut routes = Routes::new(&self.grid, &z);
        let sky = self.climate(&z, &routes.sea);
        let land: Vec<usize> = self.grid.core().filter(|&c| !routes.sea[c]).collect();
        let deserts = land
            .iter()
            .filter(|&&c| zones::hot_desert(z[c], sky.mean(c), self.lat[c]));
        let share = deserts.count() as f64 / land.len() as f64;
        self.dryness =
            (self.dryness + (2.0 * (DESERTS - share)).clamp(-0.08, 0.08)).clamp(0.0, 1.0);

        let mut liquid = sky.liquid.clone();
        self.freeze(&z, &routes, &mut liquid, kept);
        let z = self.above_sea();
        routes = Routes::new(&self.grid, &z);
        // Lakes of the last epoch flow into the new drainage, even where their
        // hollow is gone.
        update(&mut liquid, |c, v| {
            *v += (self.water[c] / DT - sky.lake_loss[c]).max(0.0)
        });
        self.springs = aquifer(
            &self.grid,
            &z,
            &routes.sea,
            &mut liquid,
            &self.perm,
            &mut self.ground,
            DT,
        );
        self.roots = each(n, |c| {
            if routes.sea[c] {
                return 0.5;
            }
            let temp = zones::at_ground(self.temp[c], z[c], self.lat[c]);
            let (_, roots) = plants::cover(sky.mean(c), temp, self.lat[c]);
            0.5 + (roots - 0.5) * (-self.ice.depth[c] / 5.0).exp()
        });
        self.runoff = liquid;
        self.infiltration = each(n, |c| {
            self.perm[c].min((capacity(self.perm[c]) - self.ground[c]).max(0.0) / DT)
        });
        let waters = self.run_off(&z, routes, sky);
        add(&mut self.ground, &waters.recharge);
        self.water = waters.stored.clone();
        waters
    }

    /// Temperature at sea level that decides how much ice melts.
    fn summer(&self, z: &[f64]) -> Vec<f64> {
        // Warm summers melt more than the annual mean suggests, and the ice cap
        // makes its own cold.
        each(z.len(), |c| {
            let lat = self.lat[c];
            self.temp[c] + 0.45 * zones::swing(lat)
                - zones::relief_cooling(z[c], lat)
                - 14.0 * ((lat - zones::CAP) / 1.5).clamp(0.0, 1.0)
        })
    }

    /// Four windows of 50 years stand for the ice of the whole epoch.
    fn freeze(&mut self, z: &[f64], routes: &Routes, liquid: &mut [f64], kept: &mut [f64]) {
        let n = z.len();
        let dry = each(n, |c| routes.dry(c));
        let temp = self.summer(z);

        let mut melt = vec![0.0; n];
        for _ in 0..4 {
            let z = self.above_sea();
            // Old snow holds only so much. The rest runs off.
            let snow = each(n, |c| {
                liquid[c].min((650.0 - self.ice.depth[c]).max(0.0) / WINDOW)
            });
            let work = self
                .ice
                .step(&self.grid, &z, &dry, &temp, &snow, &self.stock);
            for w in work {
                let c = w.cell;
                kept[c] = kept[c].min(self.stock[c] - w.lifted);
                self.stock[c] += w.released - w.lifted;
                self.z[c] += w.released - w.lifted - w.cut;
                melt[c] += w.water * WINDOW / DT;
            }
        }
        add(liquid, &melt);
    }

    /// What the air can take from open water beyond the local rain, in metres a
    /// year.
    fn thirst(&self, c: usize, z: f64, sky: &Climate) -> f64 {
        let rain = sky.mean(c);
        let warmth = zones::at_ground(self.temp[c], z, self.lat[c]);
        (1.3 * zones::evaporation(rain, warmth).0 - rain).max(0.0)
    }

    /// What open water loses to the air and the ground, in metres a year.
    pub(crate) fn lake_loss(&self, c: usize, z: f64, sky: &Climate) -> f64 {
        self.thirst(c, z, sky) + self.infiltration[c]
    }

    /// How `q` m3 a year divide on reaching a lake: drying, seeping, and filling
    /// it to `depth`. The rest flows on. `cell` is the area of water in m2.
    fn losses(&self, c: usize, z: f64, sky: &Climate, q: f64, depth: f64, cell: f64) -> [f64; 3] {
        let dried = q.min(self.thirst(c, z, sky) * cell);
        // Then it seeps, fills the lake, and spills over.
        let left = q - dried;
        let seep = left.min(self.infiltration[c] * cell);
        [dried, seep, (left - seep).min(depth * cell / DT)]
    }

    /// Send the runoff of the epoch down the rivers and through the lakes.
    fn run_off(&self, z: &[f64], routes: Routes, sky: Climate) -> Waters {
        let cell = self.grid.h * self.grid.h;
        let n = z.len();
        let depth = routes.depth.clone();
        let lake = routes.lake.clone();
        let mut stored = vec![0.0; n];
        let mut recharge = vec![0.0; n];
        let keep = |c: usize, q: f64| {
            if !lake[c] {
                return 0.0;
            }
            let [dried, seep, held] = self.losses(c, z[c], &sky, q, depth[c], cell);
            recharge[c] = seep * DT / cell;
            stored[c] = held * DT / cell;
            // The sum can exceed the inflow by a rounding error.
            q.min(dried + seep + held)
        };
        let flow = Flow::new(&self.grid, z, routes, |c| self.runoff[c], keep);
        for basin in basins(&self.grid, &lake) {
            level_lake(z, &basin, &mut stored);
        }
        Waters {
            flow,
            climate: sky,
            stored,
            recharge,
            z: Vec::new(),
            silt: Vec::new(),
            cut: Vec::new(),
            troughs: Vec::new(),
            glaciers: Vec::new(),
            tongues: Vec::new(),
        }
    }

    fn cold_land<'a>(&'a self, z: &'a [f64], flow: &'a Flow) -> Land<'a> {
        Land {
            grid: &self.grid,
            z,
            flow,
            lat: &self.lat,
            peak: &self.ice.peak,
            sheet: &self.ice.depth,
        }
    }

    /// Makes the wonders that are hollows of the ground, once the epochs are over.
    pub fn hollow(&mut self) {
        let waters = self.waters();
        let (z, sky) = (&waters.z, &waters.climate);
        let n = z.len();
        let temp = each(n, |c| zones::at_ground(self.temp[c], z[c], self.lat[c]));
        self.hollows = Hollows::new(&Scene {
            seed: self.seed,
            grid: &self.grid,
            z,
            flow: &waters.flow,
            lat: &self.lat,
            temp: &temp,
            rain: &each(n, |c| sky.mean(c)),
            loss: &each(n, |c| self.lake_loss(c, z[c], sky)),
            kind: &self.geology.kind,
            ice: &self.ice.depth,
            taken: &each(n, |c| {
                self.tables.part[c] > 0.05 || self.fjords.swell[c] > 0.2 || waters.cut[c] > 0.0
            }),
        });
    }

    /// The rivers over the final ground, and the lakes they can fill. During the
    /// epochs, every hollow is a lake that gathers sediment.
    pub fn waters(&self) -> Waters {
        let grid = &self.grid;
        let mut z = self.above_sea();
        let mut silt = floors(grid, &z);
        add(&mut z, &silt);
        let hollows = &self.hollows;
        if !hollows.list.is_empty() {
            add(&mut z, &hollows.change);
            update(&mut silt, |c, v| match hollows.soil[c] {
                Some(soil) => *v = soil - self.stock[c],
                None => *v += hollows.change[c].min(0.0),
            });
        }
        let run = |z: &[f64]| {
            let sky = self.climate(z, &ocean(grid, z));
            let loss = |c: usize| self.lake_loss(c, z[c], &sky);
            let flow = Flow::balanced(grid, z, &self.runoff, loss);
            (sky, flow)
        };

        let place = |c| grid.place(c);
        // The sea enters the valleys that old glaciers dug.
        let mut troughs = self.cold_land(&z, &run(&z).1).troughs();
        troughs.retain(|p| !hollows.banks(grid.place(p.cell)));
        let cut = fjords::carve(grid, &mut z, &troughs, 0.0, &place);
        update(&mut silt, |c, v| *v -= cut[c]);
        let (mut sky, mut flow) = run(&z);
        let inlets = shores::inlets(grid, &z, &flow);
        if !inlets.is_empty() {
            for (c, height) in inlets {
                silt[c] += height - z[c];
                z[c] = height;
            }
            (sky, flow) = run(&z);
        }
        let glaciers = self
            .cold_land(&z, &flow)
            .glaciers(&sky.liquid, &self.summer(&z), &troughs);
        let tongues = fjords::cover(grid, &z, &flow.routes.sea, &glaciers, 0.0, &place);
        Waters {
            cut,
            troughs,
            glaciers,
            tongues,
            stored: flow.routes.depth.clone(),
            flow,
            climate: sky,
            recharge: Vec::new(),
            z,
            silt,
        }
    }

    /// The final waters once their rivers have built deltas in the lakes, and
    /// the swamps around these.
    pub fn shores(&self) -> (Waters, Vec<bool>) {
        let mut waters = self.waters();
        let built = shores::deltas(&self.grid, &waters.z, &waters.flow);
        for &(c, height) in &built {
            waters.silt[c] += height - waters.z[c];
            waters.z[c] = height;
        }
        let z = &waters.z;
        let loss = |c: usize| self.lake_loss(c, z[c], &waters.climate);
        waters.flow = Flow::balanced(&self.grid, z, &self.runoff, loss);
        waters.stored = waters.flow.routes.depth.clone();
        let swamps = shores::swamps(&self.grid, z, &waters.flow, &built);
        (waters, swamps)
    }

    /// Rivers and waves wear the land and lay it down again. Returns the volume
    /// lost to the deep sea.
    fn landscape(&mut self, flow: &Flow, kept: &mut [f64]) -> f64 {
        let n = self.z.len();
        let grid = self.grid;
        let routes = &flow.routes;
        let (sea, lake) = (&routes.sea, &routes.lake);
        let z = self.above_sea();
        self.waves = waves(&grid, &z, sea);
        let beside = grid.around(&each(n, |c| if sea[c] { 1.0 } else { 0.0 }));
        let shore = |c: usize| !sea[c] && beside[c] > 0.0;
        let around = embrace(&grid, sea);

        let coral = reefs::guard(self.seed, &grid, shore, &self.temp);
        let worn = each(n, |c| {
            if !shore(c) {
                return 0.0;
            }
            // The shore moves back by as many metres on every grid.
            let depth = 14.0 * grid.fineness();
            // Mangroves hold the warm shores that have no coral.
            let held = (coral[c] as f64).max(0.6 * reefs::warmth(self.temp[c]));
            let force = self.waves[c] * exposure(around[c], held);
            (force * rock::surf(self.erodibility[c]) * depth).min((z[c] + 0.2).max(0.0))
        });
        let power = each(n, |c| {
            // Against a river of 0.4 m of runoff a year.
            let hold = plants::hold(self.roots[c], flow.q[c] / YEAR)
                * geology::streams(self.geology.kind[c], flow.q[c] / YEAR);
            0.19 * (500.0 / grid.h) * (flow.q[c] / 400000.0).sqrt() * self.erodibility[c] * hold
        });
        let eroded = flow.incision(&grid, &z, &power, 60.0);
        add(&mut self.river_cut, &eroded);
        add(&mut self.wave_cut, &worn);
        update(&mut self.stock, |c, v| {
            *v = (*v - eroded[c] - worn[c]).max(0.0)
        });
        update(kept, |c, v| *v = v.min(self.stock[c]));
        update(&mut self.z, |c, v| *v -= eroded[c] + worn[c]);

        let slope = grid.gradient(&self.z);
        let room = each(n, |c| {
            if lake[c] {
                routes.depth[c].min(14.0)
            } else {
                8.0 * plants::trap(self.roots[c]) * (-slope[c].0.hypot(slope[c].1) / 0.012).exp()
            }
        });
        let mut load = eroded.clone();
        let mut settled = vec![0.0; n];
        let mut passed = vec![0.0; n];
        for &c in &flow.order {
            let c = c as usize;
            settled[c] = room[c].min(load[c]);
            passed[c] = load[c] - settled[c];
            let way = flow.split[c];
            load[way.main as usize] += passed[c] * (1.0 - way.share);
            if way.share > 0.0 {
                load[way.side as usize] += passed[c] * way.share;
            }
        }
        // Rivers mix what they carry with what they cut here.
        update(&mut self.local_debris, |c, v| {
            if !lake[c] && load[c] > 0.0 {
                *v += settled[c] * eroded[c] / load[c];
            }
        });
        for basin in basins(&grid, lake) {
            level_bed(&basin, &room, &mut settled);
        }
        add(&mut self.stock, &settled);
        add(&mut self.z, &settled);

        let rock = each(n, |c| self.z[c] - self.level - self.stock[c]);
        let river = each(n, |c| if sea[c] { load[c] } else { 0.0 });
        let open = each(n, |c| {
            sea[c] && (self.continent.mask[c] == 0.0 || flow.q[c] > 50.0 * YEAR)
        });
        // Banks and hollows, too low to notice, lead the rivers over new land.
        let [wide, small] =
            [(190, 13000.0), (191, 5000.0)].map(|(key, w)| grid.noise(self.seed, key, w));
        let plain = each(n, |c| (1.1 + 1.3 * wide[c] + 0.7 * small[c]).max(0.25));
        let warm = each(n, |c| reefs::warmth(self.temp[c]));
        let force = each(n, |c| self.waves[c] * (1.0 - 0.5 * warm[c]));
        let steep = each(n, |c| warm[c] < 0.5 && geology::steep(self.geology.kind[c]));
        // Land grows from the sea in calm water and in bays. On an open coast the
        // waves carry the sand off, down to where they no longer stir it. Drowned
        // valleys stay open between hard rocks.
        let top = each(n, |c| {
            let open = ramp((force[c] - 0.12) / 0.2) * (1.0 - bay(around[c]));
            if steep[c] {
                -12.0 - 14.0 * open
            } else if open < 0.35 {
                plain[c]
            } else {
                -14.0 * open
            }
        });
        let shelf = Shelf {
            plain: &plain,
            force: &force,
            flow: &each(n, |c| flow.q[c] / YEAR),
            top: &top,
            steep: &steep,
            rock: &rock,
            sea,
            open: &open,
            river: &river,
            worn: &worn,
            waves: &self.waves,
            years: DT,
        };
        let (beach, export) = shelf.settle(&grid, &mut self.stock);
        update(kept, |c, v| *v = v.min(self.stock[c] - beach[c]));
        update(&mut self.z, |c, v| {
            *v = rock[c] + self.stock[c] + self.level
        });
        add(&mut self.deposits, &settled);
        add(&mut self.deposits, &beach);
        // Recent averages. Local maps read what a river brings where it enters.
        let part = 1.0 / (self.epoch as f64).min(MEMORY);
        let cell = grid.h * grid.h;
        update(&mut self.sediment_flux, |c, v| {
            *v += (passed[c] * cell / DT - *v) * part
        });
        update(&mut self.settling, |c, v| {
            *v += ((settled[c] + beach[c]) / DT - *v) * part
        });
        export
    }

    /// How soaked the ground is, from 0 to 1.
    pub(crate) fn wetness(&self, c: usize, rain: f64) -> f64 {
        (self.ground[c] / capacity(self.perm[c]) + 0.25 * rain).clamp(0.0, 1.0)
    }

    fn slide(&mut self, sky: &Climate, kept: &mut [f64]) {
        let wet = each(self.z.len(), |c| self.wetness(c, sky.mean(c)));
        let before = self.stock.clone();
        let mut moved = vec![Moved::default(); self.z.len()];
        gravity(
            &self.grid,
            &mut self.z,
            &mut self.stock,
            &self.erodibility,
            &wet,
            self.level,
            &Slopes {
                steep: 1.0,
                creep: self.grid.fineness().powi(2),
            },
            |c| self.roots[c],
            &mut moved,
        );
        update(kept, |c, v| {
            *v = v.min(before[c] - moved[c].slides - moved[c].creep)
        });
        update(&mut self.falls, |c, v| *v += moved[c].falls);
        update(&mut self.slides, |c, v| *v += moved[c].slides);
        update(&mut self.creep, |c, v| *v += moved[c].creep);
        update(&mut self.colluvium, |c, v| *v += moved[c].received);
    }

    /// Water and frost weaken bare rock. Fresh rock has no such past.
    fn weather(&mut self, sky: &Climate, cut: &[f64]) {
        update(&mut self.weathered, |c, v| {
            let wet = sky.mean(c);
            let bare = if self.z[c] > self.level {
                (-self.stock[c] / 2.0 - self.ice.depth[c] / 5.0).exp()
            } else {
                0.0
            };
            let kind = &rock::KINDS[self.rock[c] as usize];
            let frost = (-((self.temp[c] - 0.006 * self.z[c]) / 5.0).powi(2)).exp();
            let rate = kind.chemical * plants::rot(self.roots[c]) + frost * kind.frost;
            *v += (1.0 - *v) * bare * 0.035 * wet / (1.0 + wet) * rate;
            *v *= (-cut[c].max(0.0) / 3.0).exp();
        });
    }

    fn record(&mut self, routes: &Routes, kept: &[f64], cut: &[f64]) {
        let source = each(self.z.len(), |c| {
            let depth = (self.level - self.z[c]).max(0.0);
            if routes.sea[c] {
                let stirred = self.waves[c] * (-depth / 12.0).exp() > 0.08;
                if depth < 20.0 || stirred {
                    beds::SHORE
                } else {
                    beds::OFFSHORE
                }
            } else if routes.lake[c] && self.water[c] > 1.5 {
                beds::LAKE
            } else {
                beds::LAND
            }
        });
        let kept: Vec<f64> = kept.iter().map(|v| v.max(0.0)).collect();
        self.beds
            .settle(self.epoch as u16, &mut self.stock, &kept, cut, &source);
    }
}

/// Volcanoes along the arcs, and one hot spot with the motion of its plate.
fn volcanoes(seed: u64, ground: &Grid, a: &Continent) -> (Vec<[f64; 2]>, [f64; 2], [f64; 2]) {
    // Chosen on the tuned grid, so that a finer one keeps the same places.
    let times = ground.detail();
    let grid = &ground.coarser(times);
    let n = grid.cells();
    let height = grid.average(times, |c| a.height[c]);
    let mask = grid.average(times, |c| a.mask[c]);
    let boundary = |c: usize| a.boundary[grid.block(times, c).next().unwrap()];
    let best = |score: &dyn Fn(usize) -> Option<f64>| {
        (0..n)
            .filter_map(|c| Some((score(c)?, c)))
            .rev()
            .max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let inland = |c: usize| mask[c] > 0.9 && height[c] > 0.0;
    let luck = grid.noise(seed, 81, 19000.0);
    let mut free = each(n, |c| inland(c) && boundary(c).arc);
    let mut vents = Vec::new();
    while vents.len() < HOT_SPOT as usize {
        let score =
            |c: usize| free[c].then(|| boundary(c).score + 0.22 * luck[c] + height[c] / 2400.0);
        let Some((_, c)) = best(&score) else { break };
        let (x, y) = grid.place(c);
        vents.push([x, y]);
        update(&mut free, |k, free| {
            let (px, py) = grid.place(k);
            *free &= (px - x).powi(2) + (py - y).powi(2) > 52000f64.powi(2);
        });
    }
    let luck = grid.noise(seed, 82, 32000.0);
    let quiet = |c: usize| (inland(c) && boundary(c).interior > 10000.0).then_some(luck[c]);
    let anywhere = |c: usize| (mask[c] > 0.9).then_some(luck[c]);
    let (_, c) = best(&quiet)
        .or_else(|| best(&anywhere))
        .expect("a world without land");
    let (x, y) = grid.place(c);
    (vents, [x, y], a.motion[boundary(c).owner as usize])
}

/// What floods and waves do to the hollows: mud fills those too shallow for a
/// lake, and the floor of the others sinks gently to the middle. On a flat and
/// bumpy floor, a lake would be a crowd of puddles.
fn floors(grid: &Grid, z: &[f64]) -> Vec<f64> {
    /// Least depth of a lasting hollow, in metres.
    const DEPTH: f64 = 4.0;
    /// Fall of the floor from the shore, and its greatest depth.
    const FALL: f64 = 0.0018;
    const BOWL: f64 = 14.0;
    /// Rises between neighbours that waves can level, in metres.
    const BUMP: f64 = 15.0;
    let n = z.len();
    let routes = Routes::new(grid, z);
    let mut silt = vec![0.0; n];
    let mut lasting = vec![false; n];
    for basin in basins(grid, &routes.lake) {
        let deep = basin.iter().any(|&c| routes.depth[c] >= DEPTH);
        for c in basin {
            lasting[c] = deep;
            silt[c] = if deep { 0.0 } else { routes.depth[c] };
        }
    }
    // Way to the shore, by a sweep from each corner.
    let mut far = each(n, |c| if lasting[c] { f64::INFINITY } else { 0.0 });
    let relax = |far: &mut [f64], c: usize, sides: std::ops::Range<usize>| {
        let (i, j) = (c / grid.cols, c % grid.cols);
        for k in sides {
            if let Some(other) = grid.near(i, j, AROUND[k]) {
                far[c] = far[c].min(far[other] + grid.reach(k));
            }
        }
    };
    (0..n).for_each(|c| relax(&mut far, c, 0..4));
    (0..n).rev().for_each(|c| relax(&mut far, c, 4..8));
    let mut floor = z.to_vec();
    for _ in 0..grid.steps_along(4) {
        let before = floor.clone();
        update(&mut floor, |c, v| {
            if !lasting[c] {
                return;
            }
            let near = grid.sides(c).map(|(_, k)| k).filter(|&k| lasting[k]);
            let (mut sum, mut all) = (*v, 1.0);
            for k in near.filter(|&k| (before[k] - *v).abs() < BUMP) {
                sum += before[k];
                all += 1.0;
            }
            *v = sum / all;
        });
    }
    each(n, |c| {
        if lasting[c] {
            floor[c] - z[c] - (FALL * far[c]).min(BOWL)
        } else {
            silt[c]
        }
    })
}

/// Bring the water of a lake to one level.
fn level_lake(z: &[f64], basin: &[usize], stored: &mut [f64]) {
    let volume: f64 = basin.iter().map(|&c| stored[c]).sum();
    if basin.len() < 2 || volume <= 0.0 {
        return;
    }
    let mut bed: Vec<f64> = basin.iter().map(|&c| z[c]).collect();
    bed.sort_unstable_by(f64::total_cmp);
    let mut below = volume;
    let mut level = f64::INFINITY;
    for (k, b) in bed.iter().enumerate() {
        below += b;
        level = level.min(below / (k + 1) as f64);
    }
    for &c in basin {
        stored[c] = (level - z[c]).max(0.0);
    }
}

/// Spread the sediment of a lake over its bed. The path across standing water
/// only finds the outlet, and must not leave a dam along it.
pub(crate) fn level_bed(basin: &[usize], room: &[f64], settled: &mut [f64]) {
    let total: f64 = basin.iter().map(|&c| room[c]).sum();
    if basin.len() < 2 || total <= 0.0 {
        return;
    }
    let share = basin.iter().map(|&c| settled[c]).sum::<f64>() / total;
    for &c in basin {
        settled[c] = room[c] * share;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lake_finds_its_level() {
        let z = [5.0, 1.0, 2.0, 9.0];
        let mut stored = vec![0.0, 0.0, 6.0, 0.0];
        level_lake(&z, &[0, 1, 2, 3], &mut stored);
        assert_eq!(stored, [0.0, 3.5, 2.5, 0.0]);
    }
}
