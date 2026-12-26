//! How far the water of a hollow rises. It gathers at the lowest points. Each
//! lake grows until the air and the ground take as much as it receives, or
//! until it spills over its lowest side. Two full neighbours become one lake.

/// No lake: the water leaves the hollow.
const OUT: usize = usize::MAX;

/// The lowest way between two parts of a hollow.
#[derive(Clone, Copy)]
pub struct Join {
    pub height: f64,
    /// Cells on both sides.
    pub ends: [u32; 2],
}

/// A place in a hollow, below its brim.
#[derive(Clone, Copy)]
pub struct Spot {
    pub z: f64,
    /// The bottom it drains to.
    pub bottom: usize,
    /// Water it loses in a year when it is covered.
    pub loss: f64,
}

/// Where a lake sends its water.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Way {
    /// Nowhere. It dries up around this bottom.
    End(usize),
    /// To a lower part of the hollow, from one cell to the other.
    Over([u32; 2]),
    /// Out of the hollow.
    Out,
}

#[derive(Clone, Copy, Debug)]
pub struct Lake {
    pub surface: f64,
    pub way: Way,
    /// Water it loses in a year.
    pub lost: f64,
}

/// A lake that may form: at one bottom, or over two that have joined.
struct Node {
    /// Height from which it spills.
    brim: f64,
    /// Height where the two lakes below it have joined.
    floor: f64,
    /// What it loses when full, beyond what those two lose, and what it has.
    room: f64,
    taken: f64,
    full: bool,
    /// Its lowest bottom.
    low: usize,
    parent: usize,
    kids: [usize; 2],
    join: [u32; 2],
}

pub struct Lakes {
    /// Lowest first where one spills into another.
    pub lakes: Vec<Lake>,
    /// Lake of each bottom.
    pub of: Vec<usize>,
    /// Water that leaves the hollow in a year.
    pub out: f64,
}

impl Lakes {
    /// `spots` and `joins` go from the lowest up. `bottoms` have a height and
    /// receive some water. `bottom` finds the bottom that a cell drains to.
    pub fn new(
        spots: &[Spot],
        joins: &[Join],
        brim: f64,
        bottoms: &[(f64, f64)],
        bottom: impl Fn(u32) -> usize,
    ) -> Self {
        let count = bottoms.len();
        let mut nodes: Vec<Node> = (0..count)
            .map(|low| Node {
                brim,
                floor: bottoms[low].0,
                room: 0.0,
                taken: 0.0,
                full: false,
                low,
                parent: OUT,
                kids: [OUT; 2],
                join: [0; 2],
            })
            .collect();
        // Raise the water everywhere at once, and note who joins whom.
        let mut top: Vec<usize> = (0..count + joins.len()).collect();
        let mut rest = spots.iter().peekable();
        for join in joins {
            while let Some(s) = rest.next_if(|s| s.z < join.height) {
                nodes[find(&mut top, s.bottom)].room += s.loss;
            }
            let kids = join.ends.map(|c| find(&mut top, bottom(c)));
            let k = nodes.len();
            for kid in kids {
                nodes[kid].parent = k;
                nodes[kid].brim = join.height;
                top[kid] = k;
            }
            let [a, b] = kids.map(|kid| nodes[kid].low);
            nodes.push(Node {
                brim,
                floor: join.height,
                room: 0.0,
                taken: 0.0,
                full: false,
                low: if bottoms[b].0 < bottoms[a].0 { b } else { a },
                parent: OUT,
                kids,
                join: join.ends,
            });
        }
        for s in rest {
            nodes[find(&mut top, s.bottom)].room += s.loss;
        }
        // Where nothing is lost, any water fills the lake in time.
        for k in 0..nodes.len() {
            let below = nodes[k].kids;
            nodes[k].full =
                nodes[k].room <= 0.0 && (k < count || below.iter().all(|&kid| nodes[kid].full));
        }
        let mut out = 0.0;
        // Full parts of one lake lead straight to the whole.
        let mut whole: Vec<usize> = (0..nodes.len()).collect();
        for (b, &(_, inflow)) in bottoms.iter().enumerate() {
            out += pour(&mut nodes, &mut whole, b, inflow, &bottom);
        }

        // Each bottom lies in the highest lake whose parts are all full.
        let mut lake: Vec<usize> = (0..nodes.len()).collect();
        for k in (0..nodes.len()).rev() {
            let up = nodes[k].parent;
            if up != OUT && nodes[up].kids.iter().all(|&kid| nodes[kid].full) {
                lake[k] = lake[up];
            }
        }
        let mut lost = vec![0.0; nodes.len()];
        for k in 0..nodes.len() {
            lost[lake[k]] += nodes[k].taken;
        }
        // A lake that is not full covers its lowest places first.
        let mut covered = vec![0.0; nodes.len()];
        let mut highest = vec![0.0; nodes.len()];
        let mut surface: Vec<f64> = nodes
            .iter()
            .map(|n| if n.full { n.brim } else { n.floor })
            .collect();
        for s in spots {
            let k = lake[s.bottom];
            let node = &nodes[k];
            if node.full || s.z < node.floor || s.z >= node.brim {
                continue;
            }
            if covered[k] < node.taken {
                covered[k] += s.loss;
                highest[k] = s.z;
                surface[k] = f64::INFINITY;
            } else if surface[k] == f64::INFINITY {
                surface[k] = s.z;
            }
        }
        let mut order: Vec<usize> = lake[..count].to_vec();
        order.sort_unstable();
        order.dedup();
        order.sort_by_key(|&k| if nodes[k].full { nodes[k].parent } else { 0 });
        let mut number = vec![0; nodes.len()];
        let lakes = order.iter().enumerate().map(|(i, &k)| {
            number[k] = i;
            let node = &nodes[k];
            let way = match node.parent {
                _ if !node.full => Way::End(node.low),
                OUT => Way::Out,
                up => {
                    let [a, b] = nodes[up].join;
                    Way::Over(if nodes[up].kids[0] == k {
                        [a, b]
                    } else {
                        [b, a]
                    })
                }
            };
            Lake {
                // The last place is under water too, but the lake does not spill.
                surface: if surface[k] == f64::INFINITY {
                    (highest[k] + node.brim) / 2.0
                } else {
                    surface[k]
                },
                way,
                lost: lost[k],
            }
        });
        Lakes {
            lakes: lakes.collect(),
            of: lake[..count].iter().map(|&k| number[k]).collect(),
            out,
        }
    }
}

fn find(top: &mut [usize], mut a: usize) -> usize {
    while top[a] != a {
        top[a] = top[top[a]];
        a = top[a];
    }
    a
}

/// Bring water to a bottom. Returns what leaves the hollow.
fn pour(
    nodes: &mut [Node],
    whole: &mut [usize],
    mut at: usize,
    mut amount: f64,
    bottom: impl Fn(u32) -> usize,
) -> f64 {
    while amount > 0.0 {
        at = find(whole, at);
        let node = &mut nodes[at];
        let left = node.room - node.taken;
        if amount < left {
            node.taken += amount;
            return 0.0;
        }
        node.taken = node.room;
        node.full = true;
        amount -= left;
        let up = node.parent;
        if up == OUT {
            return amount;
        }
        let side = (nodes[up].kids[0] == at) as usize;
        at = if nodes[nodes[up].kids[side]].full {
            whole[at] = up;
            up
        } else {
            bottom(nodes[up].join[side])
        };
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two bottoms at 0 and 1 m, a pass at 5 m between them, an outlet at 9 m.
    /// Each metre of height adds one place on both sides, which loses 1.
    fn lakes(inflow: [f64; 2]) -> Lakes {
        let spots: Vec<Spot> = (0..9)
            .flat_map(|z| [(z, 0), (z, 1)])
            .filter(|&(z, bottom)| z >= bottom)
            .map(|(z, bottom)| Spot {
                z: z as f64,
                bottom,
                loss: 1.0,
            })
            .collect();
        let join = Join {
            height: 5.0,
            ends: [0, 1],
        };
        let bottoms = [(0.0, inflow[0]), (1.0, inflow[1])];
        Lakes::new(&spots, &[join], 9.0, &bottoms, |c| c as usize)
    }

    #[test]
    fn lakes_grow_spill_and_join() {
        let of = |l: &Lakes, b: usize| (l.lakes[l.of[b]].surface, l.lakes[l.of[b]].way);
        // Each keeps what it gets.
        let l = lakes([2.0, 1.0]);
        assert_eq!(of(&l, 0), (2.0, Way::End(0)));
        assert_eq!((of(&l, 1), l.out), ((2.0, Way::End(1)), 0.0));
        // The first is full with 5, and the rest runs to the second.
        let l = lakes([7.0, 0.0]);
        assert_eq!(of(&l, 0), (5.0, Way::Over([0, 1])));
        assert_eq!((of(&l, 1), l.out), ((3.0, Way::End(1)), 0.0));
        assert_eq!(l.of, [1, 0]);
        // Both are full with 9, and join.
        let l = lakes([12.0, 0.0]);
        assert_eq!((of(&l, 0), l.lakes.len()), ((6.0, Way::End(0)), 1));
        // The hollow loses 17 at most.
        let l = lakes([12.0, 8.0]);
        assert_eq!((of(&l, 1), l.out), ((9.0, Way::Out), 3.0));
        assert_eq!(l.lakes[0].lost, 17.0);
    }
}
