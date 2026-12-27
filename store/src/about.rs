//! What a reader has to know of a world before its tiles: a few lines of text.

use std::fmt;
use std::str::FromStr;

/// To be raised when tiles can no longer be read as before.
pub const FORMAT: u32 = 1;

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
        writeln!(f, "format {FORMAT}")?;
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
            seed: 0,
            size: [0; 2],
            finest: 0,
            start: [0.0; 2],
            biomes: Vec::new(),
            wonders: Vec::new(),
        };
        let mut format = None;
        for line in text.lines() {
            let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
            let read = match word {
                "format" => numbers::<_, 1>(rest).map(|v| format = Some(v.0[0])),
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
        match format {
            Some(FORMAT) if out.size[0] > 0 && out.size[1] > 0 => Ok(out),
            Some(FORMAT) | None => Err("the world's sheet lacks its format or its size".into()),
            Some(other) => Err(format!(
                "the world is of format {other}, and this program reads format {FORMAT}"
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
        assert!(
            text.replace("format 1", "format 2")
                .parse::<About>()
                .is_err()
        );
        assert!(
            text.replace("size 2304", "size x")
                .parse::<About>()
                .is_err()
        );
        assert!("".parse::<About>().is_err());
    }
}
