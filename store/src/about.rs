//! What a reader has to know of a world before its tiles: a few lines of text.

use std::fmt;
use std::str::FromStr;

/// To be raised when tiles can no longer be read as before.
/// 2: mountains have their true height, and `Layer::Bare` tells where they are rock.
/// 3: shores follow the ground of the finest cells, and `Layer::Mud` tells how clear the water is.
/// 4: rivers are cells (`streams`) and no longer curves, and the ground is carved to fit them.
/// 5: rivers have valleys, and their spots tell how they bend and where they become the sea.
pub const FORMAT: u32 = 5;
/// The oldest that can still be read: a reader finds which one in `About::format`.
pub const OLDEST: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub struct Biome {
    pub name: String,
    pub rgb: [u8; 3],
}

/// A natural wonder, in metres and square kilometres.
#[derive(Clone, Debug, PartialEq)]
pub struct Wonder {
    pub name: String,
    pub at: [f64; 2],
    pub area: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct About {
    /// The format it was written in: `FORMAT` for a new one.
    pub format: u32,
    pub seed: u32,
    /// Cells of the atlas (`tiles::ATLAS`) to the east and the north.
    pub size: [usize; 2],
    /// Level of the finest tiles.
    pub finest: u32,
    /// Where a player starts: metres to the east and the north of the south-west corner.
    pub start: [f64; 2],
    /// What the numbers of `Layer::Biome` mean.
    pub biomes: Vec<Biome>,
    pub wonders: Vec<Wonder>,
}

impl fmt::Display for About {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "format {}", self.format)?;
        writeln!(f, "seed {}", self.seed)?;
        writeln!(f, "size {} {}", self.size[0], self.size[1])?;
        writeln!(f, "finest {}", self.finest)?;
        writeln!(f, "start {} {}", self.start[0], self.start[1])?;
        // The name comes last, as it may have spaces.
        for Biome {
            name,
            rgb: [r, g, b],
        } in &self.biomes
        {
            writeln!(f, "biome {r} {g} {b} {name}")?;
        }
        for Wonder { name, at, area } in &self.wonders {
            writeln!(f, "wonder {} {} {area} {name}", at[0], at[1])?;
        }
        Ok(())
    }
}

/// The first `N` words as numbers, and what follows them.
fn numbers<T: FromStr, const N: usize>(mut text: &str) -> Option<([T; N], &str)> {
    let mut out = Vec::with_capacity(N);
    for _ in 0..N {
        let (word, rest) = text.split_once(' ').unwrap_or((text, ""));
        out.push(word.parse().ok()?);
        text = rest;
    }
    Some((out.try_into().ok()?, text))
}

impl FromStr for About {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let mut out = About {
            format: 0,
            seed: 0,
            size: [0; 2],
            finest: 0,
            start: [0.0; 2],
            biomes: Vec::new(),
            wonders: Vec::new(),
        };
        for line in text.lines() {
            let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
            let read = match word {
                "format" => numbers::<_, 1>(rest).map(|v| out.format = v.0[0]),
                "seed" => numbers::<_, 1>(rest).map(|v| out.seed = v.0[0]),
                "size" => numbers(rest).map(|v| out.size = v.0),
                "finest" => numbers::<_, 1>(rest).map(|v| out.finest = v.0[0]),
                "start" => numbers(rest).map(|v| out.start = v.0),
                "biome" => numbers(rest).map(|(rgb, name)| {
                    let name = name.to_string();
                    out.biomes.push(Biome { name, rgb })
                }),
                "wonder" => numbers::<f64, 3>(rest).map(|([x, y, area], name)| {
                    let name = name.to_string();
                    let at = [x, y];
                    out.wonders.push(Wonder { name, at, area })
                }),
                // Of a later writer, that a reader may do without.
                _ => Some(()),
            };
            read.ok_or_else(|| {
                format!("the world's sheet has a line that makes no sense: {line}")
            })?;
        }
        match out.format {
            OLDEST..=FORMAT if out.size[0] > 0 && out.size[1] > 0 => Ok(out),
            0 | OLDEST..=FORMAT => Err("the world's sheet lacks its format or its size".into()),
            other => Err(format!(
                "the world is of format {other}, and this program reads formats {OLDEST} to {FORMAT}"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sheet_comes_back_and_another_format_is_refused() {
        let about = About {
            format: FORMAT,
            seed: u32::MAX,
            size: [2304, 3840],
            finest: 12,
            start: [1234.5, 77.0],
            biomes: vec![Biome {
                name: "hot desert".into(),
                rgb: [1, 2, 255],
            }],
            wonders: vec![Wonder {
                name: "blue hole".into(),
                at: [5.25, 6.0],
                area: 0.0,
            }],
        };
        let text = about.to_string();
        assert_eq!(text.parse(), Ok(about.clone()));
        assert_eq!(format!("{text}later 3\n").parse(), Ok(about));
        let other = |n: u32| {
            text.replace(&format!("format {FORMAT}"), &format!("format {n}"))
                .parse::<About>()
        };
        assert_eq!(other(1).map(|a| a.format), Ok(1));
        assert!(other(FORMAT + 1).is_err() && other(0).is_err());
        assert!(
            text.replace("size 2304", "size x")
                .parse::<About>()
                .is_err()
        );
        assert!("".parse::<About>().is_err());
    }
}
