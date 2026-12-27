//! The finished world as named layers, saved in the `.npz` format of numpy.

use crate::beds::Export;
use crate::biomes::{
    COLD_DESERT, DRY_SCRUB, FLOODED_GRASSLAND, HOT_DESERT, Place, SALT_FLAT, SAND_SEA, SAVANNA,
    SEMI_DESERT, oases, shore,
};
use crate::dunes::{self, Desert, Sands};
use crate::flood::basins;
use crate::grid::{Grid, each};
use crate::life::{Life, Sky, Traits};
use crate::niches::{self, Niche, Water};
use crate::plants;
use crate::relief::Relief;
use crate::rivers::{Routes, section};
use crate::rock;
use crate::scars::{Ground, Meteor, Valley};
use crate::shores;
use crate::slopes::capacity;
use crate::towers::{Country, Towers, coastal_rain};
use crate::wonders::{self, Coast, Lagoons, PinkLake, Verdict};
use crate::world::{DT, World, YEAR};
use crate::zones;
use rayon::prelude::*;
use std::io::{self, Read, Write};
use std::path::Path;
use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

/// Depth from which standing water counts as a lake.
const POOL: f64 = 1.5;

pub enum Values {
    Bool(Vec<bool>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

pub struct Layer {
    pub name: &'static str,
    pub shape: Vec<usize>,
    pub values: Values,
}

pub struct Atlas {
    /// The map without its padding.
    pub grid: Grid,
    pub layers: Vec<Layer>,
    pub life: Life,
}

struct Builder<'a> {
    from: &'a Grid,
    grid: Grid,
    layers: Vec<Layer>,
}

impl Builder<'_> {
    fn put(&mut self, name: &'static str, shape: Vec<usize>, values: Values) {
        self.layers.push(Layer {
            name,
            shape,
            values,
        });
    }

    fn map(&mut self, name: &'static str, values: Values) {
        self.put(name, vec![self.grid.rows, self.grid.cols], values);
    }

    fn cut<T: Copy>(&self, v: &[T]) -> Vec<T> {
        self.from.core().map(|c| v[c]).collect()
    }

    fn real(&mut self, name: &'static str, v: &[f64]) {
        let v = self.from.core().map(|c| v[c] as f32).collect();
        self.map(name, Values::F32(v));
    }

    fn flag(&mut self, name: &'static str, v: &[bool]) {
        let v = self.cut(v);
        self.map(name, Values::Bool(v));
    }

    fn byte(&mut self, name: &'static str, v: &[u8]) {
        let v = self.cut(v);
        self.map(name, Values::U8(v));
    }
}

impl Atlas {
    pub fn new(world: &World) -> Self {
        let g = &world.grid;
        let n = g.cells();
        let (mut waters, swamps) = world.shores();
        // Damp air around the lakes.
        let maritime = shores::maritime(g, &waters.z, &waters.flow.routes.sea, &world.lat);
        let temp = each(n, |c| {
            world.temp[c] + zones::inland_warmth(world.lat[c], maritime[c])
        });
        let ground = each(n, |c| zones::at_ground(temp[c], waters.z[c], world.lat[c]));
        // The water of the inland delta is a marsh, not a lake.
        let hollows = &world.hollows;
        let delta = each(n, |c| hollows.spreads(g, c));
        let air = shores::air(g, &waters.z, &waters.flow, &world.lat, &ground, &delta);
        // Large lakes steady the seasons as well.
        let calm = each(n, |c| 1.0 - (1.0 - maritime[c]) * (1.0 - air.calm[c]));
        let temp = each(n, |c| {
            world.temp[c] + zones::inland_warmth(world.lat[c], calm[c])
        });
        let ground = each(n, |c| zones::at_ground(temp[c], waters.z[c], world.lat[c]));
        for season in &mut waters.climate.rain {
            crate::grid::add(season, &air.rain);
        }
        let patch = g.noise(world.seed, 154, 55000.0);
        let fresh = shores::outlets(g, &waters.z, &waters.flow, &world.lat);
        shores::mist(&mut waters.climate.rain, &maritime, &fresh, &patch, &ground);
        let flow = &waters.flow;
        let routes = &flow.routes;
        let stored = &waters.stored;
        let z = waters.z.clone();
        let sediment = each(n, |c| (world.stock[c] + waters.silt[c]).max(0.0));
        let hollow = Routes::new(g, &z).lake;
        let next = each(n, |c| flow.next(c).unwrap_or(c));
        let pool = each(n, |c| routes.lake[c] && stored[c] > POOL && !delta[c]);
        // A lake can be too shallow to draw near its inlets and outlet. The river
        // crosses it there.
        let river = each(n, |c| !routes.sea[c] && !pool[c] && flow.q[c] > YEAR);
        let bed = each(n, |c| {
            if !river[c] {
                return (0.0, 0.0);
            }
            let slope = ((z[c] - z[next[c]]) / g.h).clamp(0.0003, 0.08);
            section(flow.q[c] / YEAR, slope)
        });
        // Hollows whose lake evaporates. Desert rivers may end there. Salt gathers
        // on the bottom only, not on the flanks.
        let dry_bed = each(n, |c| hollow[c] && !pool[c] && !delta[c]);
        let mut salt = vec![false; n];
        for hollow in basins(g, &hollow) {
            let low = hollow.iter().map(|&c| z[c]).fold(f64::INFINITY, f64::min);
            let high = hollow
                .iter()
                .map(|&c| z[c])
                .fold(f64::NEG_INFINITY, f64::max);
            for c in hollow {
                salt[c] = dry_bed[c] && z[c] < low + 3.0 + 0.05 * (high - low);
            }
        }

        let stage = each(n, |c| {
            (world.ground[c] / capacity(world.perm[c])).clamp(0.0, 1.0)
        });
        let ice = each(n, |c| world.ice.depth[c].max(waters.tongues[c]));
        let slope = g.gradient(&z);
        let beach = shore(g, &routes.sea);
        let blend = [
            g.noise(world.seed, 152, 38000.0),
            g.noise(world.seed, 153, 13000.0),
        ];
        let strength = |c: usize| if river[c] { flow.q[c] / YEAR } else { 0.0 };
        let rain = &waters.climate.rain;
        // Water reaches as far from a river on every grid.
        let wide = g.fineness().round() as isize;
        let reach: Vec<(isize, isize)> = (-wide..=wide)
            .flat_map(|y| (-wide..=wide).map(move |x| (y, x)))
            .collect();
        let blend = each(n, |c| 0.28 * blend[0][c] + 0.16 * blend[1][c]);
        // Islands may rise from the sea on the fine relief.
        let falls = [0, 1].map(|k| coastal_rain(g, &routes.sea, &rain[k]));
        let sky = each(n, |c| Sky {
            temp: temp[c],
            lat: world.lat[c],
            rain: [falls[0][c], falls[1][c]],
            stage: stage[c],
            slope: slope[c].0.hypot(slope[c].1),
            lakeside: air.near[c],
            maritime: maritime[c],
            calm: calm[c],
            blend: blend[c],
            waves: world.waves[c],
        });
        let mean = each(n, |c| waters.climate.mean(c));
        let land = niches::Land {
            seed: world.seed,
            grid: g,
            kind: &world.geology.kind,
            z: &z,
            flow,
            pool: &pool,
            temp: &ground,
            rain: &mean,
            maritime: &maritime,
            lava: &world.fresh,
            taken: &each(n, |c| {
                world.tables.part[c] > 0.05 || ice[c] > 1.0 || hollows.holds(c)
            }),
        };
        let (niches, brine) = Niche::all(&land);
        // The lake of the giant crater belongs to that wonder.
        let other = each(n, |c| brine[c] && !hollows.holds(c));
        let pink = PinkLake::new(&land, &other);
        let mut salts = each(n, |c| if brine[c] { Water::Salt } else { Water::Fresh });
        pink.cells.iter().for_each(|&c| salts[c] = Water::Pink);
        let traits = each(n, |c| Traits {
            shore: beach[c],
            salt: salt[c],
            swamp: swamps[c],
            water: salts[c],
        });
        let mut biome = g.each(|i, j| {
            let c = i * g.cols + j;
            let sides = reach.iter().filter(|(y, x)| y.abs() + x.abs() <= wide);
            Place {
                z: z[c],
                slope: slope[c].0.hypot(slope[c].1),
                sea: routes.sea[c],
                lake: pool[c],
                shore: beach[c],
                ice: ice[c],
                glacier: waters.tongues[c] > 20.0 && waters.tongues[c] > world.ice.depth[c],
                temp: ground[c],
                rain: [rain[0][c], rain[1][c]],
                lat: world.lat[c],
                stage: stage[c],
                salt: salt[c],
                river: strength(c),
                beside: sides
                    .filter_map(|&side| g.near(i, j, side))
                    .map(strength)
                    .fold(0.0, f64::max),
                swamp: swamps[c],
                lakeside: air.near[c],
                maritime: maritime[c],
                calm: calm[c],
                blend: blend[c],
                water: salts[c],
                niche: niches[c],
            }
            .biome()
        });
        let wind = dunes::winds(world.seed, g, &world.lat);
        let sands = Sands::new(&Desert {
            seed: world.seed,
            grid: g,
            dry: &each(n, |c| [HOT_DESERT, COLD_DESERT].contains(&biome[c])),
            z: &z,
            flow,
            sediment: &sediment,
            bed: &dry_bed,
            tables: &each(n, |c| {
                let made = hollows.part.get(c).copied().unwrap_or(0.0);
                world.tables.part[c].max(if delta[c] { 1.0 } else { made })
            }),
            wind: &wind,
        });
        let part = &world.tables.part;
        let lagoons = Lagoons::new(&Coast {
            seed: world.seed,
            grid: g,
            z: &z,
            flow,
            temp: &ground,
            rain: &waters.climate.rain,
            maritime: &maritime,
            wind: &wind,
            taken: &each(n, |c| {
                pool[c] || sands.part[c] > 0.0 || part[c] > 0.05 || hollows.holds(c)
            }),
        });
        let plants = each(n, |c| {
            if routes.sea[c] || pool[c] {
                return 0.0;
            }
            plants::cover(mean[c], ground[c], world.lat[c]).0 * (-ice[c] / 5.0).exp()
        });
        let towers = Towers::new(&Country {
            seed: world.seed,
            grid: g,
            z: &z,
            sea: &routes.sea,
            q: &flow.q,
            temp: &ground,
            rain: &mean,
            rock: &world.rock,
            sediment: &sediment,
            taken: &each(n, |c| {
                pool[c]
                    || sands.part[c] > 0.0
                    || part[c] > 0.05
                    || lagoons.part[c] > 0.0
                    || hollows.holds(c)
            }),
        });
        let places = Ground {
            seed: world.seed,
            grid: g,
            z: &z,
            flow,
            lat: &world.lat,
            temp: &ground,
            rock: &world.rock,
            desert: &each(n, |c| [HOT_DESERT, COLD_DESERT].contains(&biome[c])),
            taken: &each(n, |c| {
                pool[c]
                    || sands.part[c] > 0.0
                    || part[c] > 0.05
                    || lagoons.part[c] > 0.0
                    || ice[c] > 1.0
                    || world.fjords.swell[c] > 0.3
                    || towers.part[c] > 0.0
                    || hollows.holds(c)
            }),
        };
        let valley = Valley::new(&places);
        let meteor = Meteor::new(&places);
        let cover = each(n, |c| {
            if sands.part[c] > 0.0 || lagoons.part[c] > 0.0 {
                return rock::SAND;
            }
            if sediment[c] < 0.05 {
                return world.rock[c];
            }
            let (all, local) = (world.deposits[c], world.local_debris[c]);
            if swamps[c] || hollow[c] || routes.sea[c] {
                rock::CLAY
            } else if river[c] {
                rock::ALLUVIUM
            } else if world.ice.wear[c] > 25.0 {
                rock::MORAINE
            } else if world.colluvium[c] > local.max(all - local) {
                rock::SCREE
            } else if world.lava[c] > 5.0 && world.lava[c] <= 35.0 {
                rock::ASH
            } else if local > all - local {
                rock::REGOLITH
            } else {
                rock::ALLUVIUM
            }
        });

        let grid = Grid {
            rows: g.rows - 2 * g.pad,
            cols: g.cols - 2 * g.pad,
            h: g.h,
            pad: 0,
        };
        let mut out = Builder {
            from: g,
            grid,
            layers: Vec::new(),
        };
        let springs = oases(
            world.seed,
            &grid,
            &out.cut(&biome),
            &out.cut(&z),
            &out.cut(&stage),
            &out.cut(&river),
        );
        // The springs rise between the dunes too.
        crate::grid::update(&mut biome, |c, v| {
            if sands.part[c] > 0.0 {
                *v = SAND_SEA;
            }
            *v = wonders::biome(*v, lagoons.part[c]);
            let (x, y) = g.place(c);
            if [HOT_DESERT, SEMI_DESERT, DRY_SCRUB, SALT_FLAT].contains(v)
                && hollows.grassy(x, y, *v == SALT_FLAT)
            {
                *v = SAVANNA;
            }
            if delta[c] && stored[c] > 0.0 {
                *v = FLOODED_GRASSLAND;
            }
        });
        out.byte("biome", &biome);
        out.byte("dunes", &each(n, |c| sands.kind(c)));
        out.real("sand", &each(n, |c| sands.depth(c) + lagoons.depth(c)));
        out.byte("lithology", &world.rock);
        out.byte("country", &world.geology.kind);
        out.real("strata", &world.geology.warp);
        out.byte("cover_type", &cover);
        let weathered = each(n, |c| (world.weathered[c] * 255.0).round_ties_even() as u8);
        out.byte("alteration", &weathered);
        out.flag("sea", &routes.sea);
        out.flag("lake", &pool);
        out.flag("dry_bed", &dry_bed);
        out.flag("salt_lake", &brine);
        out.real("badlands", &each(n, |c| niches[c].gullies));
        out.flag("river", &river);
        out.real("z", &z);
        out.real("initial", &world.initial);
        out.real("temperature", &ground);
        out.real("latitude", &world.lat);
        out.real("folds", &each(n, |c| world.all_folds(c)));
        out.real("karst", &towers.karst);
        out.real("rain", &each(n, |c| waters.climate.mean(c)));
        out.real("water", stored);
        out.real("q", &flow.q);
        out.real("area", &flow.area);
        out.real("width", &each(n, |c| bed[c].1));
        out.real("channel_depth", &each(n, |c| bed[c].0));
        for (name, v) in [
            ("rockfall", &world.falls),
            ("landslide", &world.slides),
            ("creep", &world.creep),
            ("colluvium", &world.colluvium),
            ("erodibility", &world.erodibility),
            ("permeability", &world.perm),
            ("aquifer", &world.ground),
            ("baseflow", &world.springs),
            ("exposure", &world.waves),
            ("plants", &plants),
            ("sediment", &sediment),
            ("lava", &world.lava),
            ("ice", &ice),
            ("ice_peak", &world.ice.peak),
            ("glacial_cut", &world.ice.wear),
            ("river_cut", &world.river_cut),
            ("wave_cut", &world.wave_cut),
            ("deposit", &world.deposits),
            ("uplift", &world.uplift),
            ("isostasy", &world.isostasy),
            ("sediment_flux", &world.sediment_flux),
            ("settling", &world.settling),
        ] {
            out.real(name, v);
        }
        let caps = out.cut(&world.beds.caps());
        out.map("volcanic_cap", Values::I16(caps));
        let last = out
            .cut(&world.last)
            .iter()
            .map(|&k| k as i32 * DT as i32)
            .collect();
        out.map("last", Values::I32(last));
        // Offset of the next cell on the padded grid.
        let step = g.core().map(|c| next[c] as i32 - c as i32).collect();
        out.map("step", Values::I32(step));

        let (rows, cols) = (grid.rows, grid.cols);
        let seasons = rain
            .iter()
            .flat_map(|r| g.core().map(|c| r[c] as f32))
            .collect();
        out.put("seasons", vec![2, rows, cols], Values::F32(seasons));
        let blow = (0..2)
            .flat_map(|k| g.core().map(move |c| (c, k)))
            .map(|(c, k)| wind[c][k] as f32)
            .collect();
        out.put("wind", vec![2, rows, cols], Values::F32(blow));
        // Kind, centre and area of each natural wonder.
        let mut wonders = Vec::new();
        if lagoons.area > 0.0 {
            let [east, north] = lagoons.at;
            wonders.extend([wonders::LAGOONS as f64, east, north, lagoons.area]);
        }
        if let Some([east, north]) = pink.verdict.at {
            wonders.extend([wonders::PINK_LAKE as f64, east, north, pink.area]);
        }
        for group in &towers.list {
            let [east, north] = group.at;
            wonders.extend([group.kind as f64, east, north, group.area]);
        }
        for hollow in &hollows.list {
            let [east, north] = hollow.at;
            wonders.extend([hollow.kind as f64, east, north, hollow.area]);
        }
        for (verdict, area) in [
            (&valley.verdict, valley.area),
            (&meteor.verdict, meteor.area),
        ] {
            if let Some([east, north]) = verdict.at {
                wonders.extend([verdict.kind as f64, east, north, area]);
            }
        }
        // Kinds that found no place.
        let mut out_of_place: Vec<u8> = towers
            .verdicts
            .iter()
            .chain([&pink.verdict, &valley.verdict, &meteor.verdict])
            .chain(&hollows.verdicts)
            .filter(|v| v.at.is_none())
            .map(|v| v.kind)
            .collect();
        if lagoons.area == 0.0 {
            out_of_place.push(wonders::LAGOONS);
        }
        out.put(
            "wonders_left_out",
            vec![out_of_place.len()],
            Values::U8(out_of_place),
        );
        out.put("wonders", vec![wonders.len() / 4, 4], Values::F64(wonders));
        // Centre, area, wind and kind of dunes of each sand sea.
        let seas = &sands.seas;
        let list = seas.iter().flat_map(|s| {
            [
                s.at[0],
                s.at[1],
                s.area,
                s.wind[0],
                s.wind[1],
                s.style as f64,
            ]
        });
        out.put(
            "sand_seas",
            vec![seas.len(), 6],
            Values::F64(list.collect()),
        );
        out.put(
            "oases",
            vec![springs.len(), 3],
            Values::F64(springs.concat()),
        );
        // Centre, radius and style of each tableland.
        let tables = &world.tables.list;
        let rows = tables
            .iter()
            .flat_map(|t| [t.at[0], t.at[1], t.radius, t.style as f64]);
        out.put(
            "tablelands",
            vec![tables.len(), 4],
            Values::F64(rows.collect()),
        );
        // Centre and radius of each highland coast.
        let coasts = &world.fjords.list;
        out.put(
            "fjords",
            vec![coasts.len(), 3],
            Values::F64(coasts.concat()),
        );
        let history: Vec<f64> = world
            .history
            .iter()
            .flat_map(|e| {
                [
                    e.year, e.level, e.peak, e.ice, e.lava, e.water, e.river, e.export,
                ]
            })
            .collect();
        out.put(
            "history",
            vec![world.history.len(), 8],
            Values::F64(history),
        );
        let Export {
            cell,
            epoch,
            source,
            height,
            motion,
        } = world.beds.export(g);
        let count = cell.len();
        out.put("bed_cell", vec![count], Values::U32(cell));
        out.put("bed_epoch", vec![count], Values::U32(epoch));
        out.put("bed_source", vec![count], Values::U8(source));
        out.put("bed_height", vec![count], Values::F32(height));
        out.put("bed_motion", vec![count, 3], Values::I8(motion));
        let whole = |v: u64| Values::I32(vec![v as i32]);
        for (name, v) in [
            ("spacing", (grid.h * 100.0).round() as u64),
            ("beds_version", 1),
            ("motion_version", 1),
            ("material_version", 1),
            ("strata_version", 2),
        ] {
            out.put(name, vec![], whole(v));
        }
        out.put("seed", vec![], Values::I32(vec![world.seed as i32]));
        out.put("level", vec![], Values::F64(vec![world.level]));
        Atlas {
            grid,
            layers: out.layers,
            life: Life {
                seed: world.seed,
                grid: *g,
                sky,
                traits,
                niches,
                oases: springs,
                sands,
                lagoons,
                pink,
                towers,
                hollows: hollows.outline(),
                valley,
                meteor,
            },
        }
    }

    /// Where the natural wonders are, and why some are missing.
    pub fn log(&self) -> String {
        let life = &self.life;
        let mut lines = vec![
            format!("Natural wonders of world {}", life.seed),
            String::new(),
        ];
        let lagoons = &life.lagoons;
        let first = Verdict {
            kind: wonders::LAGOONS,
            at: (lagoons.area > 0.0).then_some(lagoons.at),
            fits: Vec::new(),
        };
        let all = [&first, &life.pink.verdict].into_iter();
        let all = all
            .chain(&life.towers.verdicts)
            .chain(&life.hollows.verdicts)
            .chain([&life.valley.verdict, &life.meteor.verdict]);
        lines.extend(all.map(|v| v.to_string()));
        // Those of the fine relief.
        for kind in [wonders::FALL, wonders::BLUE_HOLE] {
            let Values::F64(list) = self.layer("wonders") else {
                continue;
            };
            let found = list.chunks(4).find(|w| w[0] == kind as f64);
            let missing =
                matches!(self.layer("wonders_left_out"), Values::U8(v) if v.contains(&kind));
            if found.is_some() || missing {
                let at = found.map(|w| [w[1], w[2]]);
                let fits = Vec::new();
                lines.push(Verdict { kind, at, fits }.to_string());
            }
        }
        lines.push(String::new());
        lines.join("\n")
    }

    /// Add one row to a list of numbers.
    fn extend(&mut self, name: &str, row: &[f64]) {
        let layer = self.layers.iter_mut().find(|l| l.name == name);
        if let Some(Layer {
            shape,
            values: Values::F64(list),
            ..
        }) = layer
        {
            list.extend(row);
            shape[0] += 1;
        }
    }

    /// Add the fine relief and its biomes, without their padding.
    pub fn refine(&mut self, relief: Relief, biome: &[u8]) {
        let g = relief.grid;
        let shape = vec![g.rows - 2 * g.pad, g.cols - 2 * g.pad];
        // The highest waterfall of the world is a wonder.
        let falls = &relief.falls;
        if let Some(fall) = falls.iter().max_by(|a, b| a[2].total_cmp(&b[2])) {
            self.extend("wonders", &[wonders::FALL as f64, fall[0], fall[1], 0.0]);
        }
        match relief.reefs.hole {
            Some([east, north]) => {
                self.extend("wonders", &[wonders::BLUE_HOLE as f64, east, north, 0.3]);
            }
            None => {
                let missing = self
                    .layers
                    .iter_mut()
                    .find(|l| l.name == "wonders_left_out");
                if let Some(Layer {
                    shape,
                    values: Values::U8(list),
                    ..
                }) = missing
                {
                    list.push(wonders::BLUE_HOLE);
                    shape[0] += 1;
                }
            }
        }
        let mut put = |name, shape: &[usize], values| {
            self.layers.push(Layer {
                name,
                shape: shape.to_vec(),
                values,
            })
        };
        // Steps of 1/64 m are finer than anyone sees, and pack twice as well.
        let metres = |v: Vec<f64>| {
            let v = g.core().map(|c| ((v[c] * 64.0).round() / 64.0) as f32);
            Values::F32(v.collect())
        };
        put("waterfalls", &[falls.len(), 4], Values::F64(falls.concat()));
        let atolls = &relief.reefs.atolls;
        put("atolls", &[atolls.len(), 3], Values::F64(atolls.concat()));
        put("fine_z", &shape, metres(relief.z));
        put("fine_sediment", &shape, metres(relief.sediment));
        put("fine_sand", &shape, metres(relief.sand));
        put("fine_water", &shape, metres(relief.water));
        put("fine_ice", &shape, metres(relief.ice));
        // Trickles are left out. The rest keeps three digits.
        let flow = g.core().map(|c| match relief.flow[c] {
            v if v < 0.05 => 0.0,
            v => {
                let unit = 10f64.powi(v.log10().floor() as i32 - 2);
                ((v / unit).round() * unit) as f32
            }
        });
        put("fine_flow", &shape, Values::F32(flow.collect()));
        let rock = g.core().map(|c| relief.rock[c]).collect();
        put("fine_rock", &shape, Values::U8(rock));
        let biome = g.core().map(|c| biome[c]).collect();
        put("fine_biome", &shape, Values::U8(biome));
        let sea = g.core().map(|c| relief.sea[c]).collect();
        put("fine_sea", &shape, Values::Bool(sea));
        put(
            "fine_spacing",
            &[],
            Values::I32(vec![(g.h * 100.0).round() as i32]),
        );
    }

    /// Values of a layer that every atlas has.
    pub fn layer(&self, name: &str) -> &Values {
        &self
            .layers
            .iter()
            .find(|l| l.name == name)
            .expect("missing layer")
            .values
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        save(path, &self.layers)
    }
}

/// Write layers in the `.npz` format.
pub fn save(path: &Path, layers: &[Layer]) -> io::Result<()> {
    let mut file = ZipWriter::new(io::BufWriter::new(std::fs::File::create(path)?));
    // Packing takes most of the time, so each layer is packed on its own.
    let packed: Vec<io::Result<Vec<u8>>> = layers.par_iter().map(Layer::pack).collect();
    for layer in packed {
        let mut layer = ZipArchive::new(io::Cursor::new(layer?))?;
        file.raw_copy_file(layer.by_index_raw(0)?)?;
    }
    file.finish()?.flush()
}

/// Read some layers of a saved atlas, in the order of `names`.
pub fn load(path: &Path, names: &[&'static str]) -> io::Result<Vec<Layer>> {
    let read = |&name: &&'static str| {
        let file = io::BufReader::new(std::fs::File::open(path)?);
        let mut file = ZipArchive::new(file)?;
        let mut data = Vec::new();
        file.by_name(&format!("{name}.npy"))?
            .read_to_end(&mut data)?;
        Layer::parse(name, &data)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("layer {name}")))
    };
    names.par_iter().map(read).collect()
}

impl Layer {
    /// An archive with this layer alone.
    fn pack(&self) -> io::Result<Vec<u8>> {
        let mut file = ZipWriter::new(io::Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default().large_file(true);
        file.start_file(format!("{}.npy", self.name), options)?;
        self.write(&mut file)?;
        Ok(file.finish()?.into_inner())
    }

    /// The opposite of `write`.
    fn parse(name: &'static str, data: &[u8]) -> Option<Self> {
        fn values<const N: usize, T>(data: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
            data.as_chunks().0.iter().map(|&v| f(v)).collect()
        }
        let start = 10 + u16::from_le_bytes(data.get(8..10)?.try_into().ok()?) as usize;
        let header = std::str::from_utf8(data.get(10..start)?).ok()?;
        let data = &data[start..];
        let kind = header.split("'descr': '").nth(1)?.split('\'').next()?;
        let sides = header.split("'shape': (").nth(1)?.split(')').next()?;
        let sides = sides.split(',').map(str::trim).filter(|v| !v.is_empty());
        let shape = sides.map(|v| v.parse().ok()).collect::<Option<Vec<_>>>()?;
        let values = match kind {
            "|b1" => Values::Bool(data.iter().map(|&v| v != 0).collect()),
            "|u1" => Values::U8(data.to_vec()),
            "|i1" => Values::I8(values(data, i8::from_le_bytes)),
            "<i2" => Values::I16(values(data, i16::from_le_bytes)),
            "<i4" => Values::I32(values(data, i32::from_le_bytes)),
            "<u4" => Values::U32(values(data, u32::from_le_bytes)),
            "<f4" => Values::F32(values(data, f32::from_le_bytes)),
            "<f8" => Values::F64(values(data, f64::from_le_bytes)),
            _ => return None,
        };
        Some(Layer {
            name,
            shape,
            values,
        })
    }

    fn write(&self, out: &mut impl Write) -> io::Result<()> {
        fn bytes<const N: usize, T: Copy>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
            v.iter().flat_map(|&v| f(v)).collect()
        }
        let (kind, data) = match &self.values {
            Values::Bool(v) => ("|b1", bytes(v, |v| [v as u8])),
            Values::U8(v) => ("|u1", v.clone()),
            Values::I8(v) => ("|i1", bytes(v, i8::to_le_bytes)),
            Values::I16(v) => ("<i2", bytes(v, i16::to_le_bytes)),
            Values::I32(v) => ("<i4", bytes(v, i32::to_le_bytes)),
            Values::U32(v) => ("<u4", bytes(v, u32::to_le_bytes)),
            Values::F32(v) => ("<f4", bytes(v, f32::to_le_bytes)),
            Values::F64(v) => ("<f8", bytes(v, f64::to_le_bytes)),
        };
        let sides: String = self.shape.iter().map(|n| format!("{n},")).collect();
        let mut header =
            format!("{{'descr': '{kind}', 'fortran_order': False, 'shape': ({sides}), }}");
        // The data starts at a multiple of 64 bytes.
        while (header.len() + 11) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        out.write_all(b"\x93NUMPY\x01\x00")?;
        out.write_all(&(header.len() as u16).to_le_bytes())?;
        out.write_all(header.as_bytes())?;
        out.write_all(&data)
    }
}
