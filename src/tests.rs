use super::*;

use std::time::Instant;

use h26x::encode::{Config, Entropy, RateControl, h264::H264Encoder, h265::H265Encoder};
use h26x::h264::H264Decoder;
use h26x::hevc::{HevcDecoder, StRps};
use h26x::{Error, Picture};

/// Packed 4:2:0 pictures: texture that moves over a gradient, and a block that
/// moves the other way.
fn pictures(n: usize, (w, h): (usize, usize), depth: u32) -> Vec<Vec<u8>> {
    let max = (1u32 << depth) - 1;
    let sample = |t: usize, p: usize, x: usize, y: usize| {
        let texture = (((x + 3 * t) * 7) ^ ((y + t) * 13)) & 31;
        let moving = (x + 400 - 5 * t) % 160 < 40 && y % 90 < 40;
        let base = (x / 3 + y / 2 + 40 * p) % 180 + if moving { 40 } else { 0 };
        (base + texture) as u32 * max / 255
    };
    (0..n)
        .map(|t| {
            let mut out = Vec::new();
            for p in 0..3 {
                let by = if p == 0 { 1 } else { 2 };
                for y in 0..h.div_ceil(by) {
                    for x in 0..w.div_ceil(by) {
                        let v = sample(t, p, x * by, y * by);
                        if depth == 8 {
                            out.push(v as u8);
                        } else {
                            out.extend((v as u16).to_le_bytes());
                        }
                    }
                }
            }
            out
        })
        .collect()
}

struct Stream {
    name: String,
    codec: Codec,
    nals: Vec<u8>,
}

fn encoded(name: String, codec: Codec, config: Config, frames: &[Vec<u8>]) -> Option<Stream> {
    macro_rules! encode {
        ($encoder:ty) => {{
            <$encoder>::new(config).and_then(|mut e| {
                let mut nals = Vec::new();
                for p in frames {
                    nals.extend(e.push(p)?.into_iter().flat_map(|a| a.data));
                }
                nals.extend(e.flush()?.into_iter().flat_map(|a| a.data));
                Ok(nals)
            })
        }};
    }
    let nals = match codec {
        Codec::H264 => encode!(H264Encoder),
        Codec::Hevc => encode!(H265Encoder),
    };
    match nals {
        Ok(nals) => Some(Stream { name, codec, nals }),
        Err(e) => {
            eprintln!("{name}: not a stream: {e}");
            None
        }
    }
}

fn plain(codec: Codec, size: (usize, usize), depth: u32, bframes: u32) -> Stream {
    let config = Config {
        width: size.0 as u32,
        height: size.1 as u32,
        bit_depth: depth,
        gop: 10,
        bframes,
        rate: RateControl::ConstantQp(26),
        transform_8x8: true,
        ..Config::default()
    };
    let name = format!(
        "{} {}x{} {depth}-bit, {bframes} B",
        codec.name(),
        size.0,
        size.1
    );
    let stream = encoded(name, codec, config, &pictures(24, size, depth));
    stream.expect("a stream that its encoder takes")
}

/// A stream whose settings are drawn from its number.
fn drawn(case: u64) -> Option<Stream> {
    let mut state = (case + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut below = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) % n
    };
    let codec = [Codec::H264, Codec::Hevc][(case % 2) as usize];
    let size = (64 + 2 * below(500) as usize, 64 + 2 * below(300) as usize);
    let depth = match codec {
        Codec::H264 => 8,
        Codec::Hevc => [8, 10][below(2) as usize],
    };
    let config = Config {
        width: size.0 as u32,
        height: size.1 as u32,
        bit_depth: depth,
        gop: [0, 5, 30][below(3) as usize],
        bframes: below(4) as u32,
        max_refs: 1 + below(4) as u32,
        rate: RateControl::ConstantQp([8, 18, 27, 34, 45][below(5) as usize]),
        entropy: [Entropy::Cabac, Entropy::Cavlc][below(2) as usize],
        transform_8x8: below(2) == 1,
        subparts: below(2) == 1,
        sao: codec == Codec::Hevc && below(2) == 1,
        aq_strength: [0.0, 1.0][below(2) as usize],
        weighted_pred: below(2) == 1,
        pyramid: below(2) == 1,
        ..Config::default()
    };
    let name = format!(
        "case {case}: {} {size:?} {depth}-bit gop {} b {} refs {} {:?} {:?} 8x8 {} parts {} sao {} \
         aq {} wp {} pyramid {}",
        codec.name(),
        config.gop,
        config.bframes,
        config.max_refs,
        config.rate,
        config.entropy,
        config.transform_8x8,
        config.subparts,
        config.sao,
        config.aq_strength,
        config.weighted_pred,
        config.pyramid
    );
    encoded(name, codec, config, &pictures(12, size, depth))
}

/// The bits of a parameter set, to be read up to where some are put in.
struct Bits {
    all: Vec<bool>,
    at: usize,
}

impl Bits {
    fn of(nal: &[u8]) -> Self {
        let bytes = h26x::nal::unescape_rbsp(nal);
        let bit = |b: u8| (0..8).rev().map(move |i| b >> i & 1 == 1);
        Self {
            all: bytes.into_iter().flat_map(bit).collect(),
            at: 0,
        }
    }

    fn flag(&mut self) -> bool {
        self.at += 1;
        self.all[self.at - 1]
    }

    /// An Exp-Golomb number. Signed ones are as long.
    fn ue(&mut self) -> usize {
        let mut zeros = 0;
        while !self.flag() {
            zeros += 1;
        }
        (0..zeros).fold(1, |n, _| n << 1 | usize::from(self.flag())) - 1
    }

    fn nal(mut self) -> Vec<u8> {
        // From its last 1 on, what ends a set is made anew.
        let end = self.all.iter().rposition(|b| *b).expect("a stop bit");
        self.all.truncate(end + 1);
        while !self.all.len().is_multiple_of(8) {
            self.all.push(false);
        }
        let byte = |b: &[bool]| b.iter().fold(0, |n, b| n << 1 | u8::from(*b));
        let bytes: Vec<u8> = self.all.chunks(8).map(byte).collect();
        [&[0, 0, 0, 1][..], &h26x::nal::escape_rbsp(&bytes)].concat()
    }

    /// Sets the flag that comes next, and writes scaling lists behind it.
    fn lists(&mut self, codec: Codec, eights: usize) {
        assert!(!self.all[self.at], "lists already");
        self.all[self.at] = true;
        let mut out: Vec<bool> = Vec::new();
        let ue = |out: &mut Vec<bool>, n: usize| {
            let len = (n + 1).ilog2();
            out.extend((0..len).map(|_| false));
            out.extend((0..=len).rev().map(|i| (n + 1) >> i & 1 == 1));
        };
        let se = |out: &mut Vec<bool>, n: i32| {
            let n = if n > 0 { 2 * n - 1 } else { -2 * n };
            ue(out, n as usize);
        };
        let list = |out: &mut Vec<bool>, len: usize, seed: usize, from: i32| {
            let mut last = from;
            for i in 0..len {
                let next = 8 + ((i * (seed + 2)) ^ (seed * 5)) as i32 % 40 + i as i32 / 4;
                se(out, next - last);
                last = next;
            }
        };
        match codec {
            Codec::H264 => {
                for i in 0..6 + eights {
                    // One is left out, and takes another's place; one is the
                    // standard's.
                    out.push(i != 2);
                    match i {
                        2 => {}
                        4 => se(&mut out, -8),
                        _ => list(&mut out, if i < 6 { 16 } else { 64 }, i, 8),
                    }
                }
            }
            Codec::Hevc => {
                for size in 0..4 {
                    for i in 0..if size == 3 { 2 } else { 6 } {
                        // One is as the one before it; one is the standard's.
                        let own = i != 1 && i != 4;
                        out.push(own);
                        if !own {
                            ue(&mut out, usize::from(i == 1));
                            continue;
                        }
                        let mut from = 8;
                        if size > 1 {
                            from = 12 + i;
                            se(&mut out, from - 8);
                        }
                        let len = if size == 0 { 16 } else { 64 };
                        list(&mut out, len, (size * 6 + i) as usize, from);
                    }
                }
            }
        }
        self.all.splice(self.at + 1..=self.at, out);
    }
}

/// Where scaling lists are.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Lists {
    /// In the sequence's parameter set.
    Sequence,
    /// In the pictures'.
    Picture,
    /// In both, of which the pictures' count.
    Both,
    /// Those of the standard, H.265's way to have some and send none.
    Standard,
}

/// A stream with scaling lists that its encoder knew nothing of. Its pictures are
/// other ones, but not wrong ones.
fn scaled(mut s: Stream, lists: Lists) -> Stream {
    let mut out = Vec::new();
    for nal in h26x::nal::annexb_nals(&s.nals) {
        let kind = match s.codec {
            Codec::H264 => nal[0] & 31,
            Codec::Hevc => nal[0] >> 1,
        };
        let mut b = Bits::of(nal);
        match (s.codec, kind) {
            (Codec::H264, 7) if lists != Lists::Picture => {
                assert_eq!(nal[1], 100, "High");
                b.at = 32;
                (0..4).for_each(|_| _ = b.ue());
                b.flag();
                b.lists(Codec::H264, 2);
            }
            (Codec::H264, 8) if lists != Lists::Sequence => {
                b.at = 8;
                (0..2).for_each(|_| _ = b.ue());
                b.at += 2;
                assert_eq!(b.ue(), 0, "one slice group");
                (0..2).for_each(|_| _ = b.ue());
                b.at += 3;
                (0..3).for_each(|_| _ = b.ue());
                b.at += 3;
                let eights = if b.flag() { 2 } else { 0 };
                b.lists(Codec::H264, eights);
            }
            (Codec::Hevc, 33) => {
                assert_eq!(nal[2] & 0xE, 0, "one sub-layer");
                b.at = 16 + 8 + 96;
                (0..4).for_each(|_| _ = b.ue());
                if b.flag() {
                    (0..4).for_each(|_| _ = b.ue());
                }
                (0..3).for_each(|_| _ = b.ue());
                b.flag();
                (0..9).for_each(|_| _ = b.ue());
                // Enabled, and then whether there are any.
                assert!(!b.flag(), "lists already");
                b.all[b.at - 1] = true;
                b.all.insert(b.at, false);
                if matches!(lists, Lists::Sequence | Lists::Both) {
                    b.lists(Codec::Hevc, 0);
                }
            }
            (Codec::Hevc, 34) if matches!(lists, Lists::Picture | Lists::Both) => {
                b.at = 16;
                (0..2).for_each(|_| _ = b.ue());
                b.at += 7;
                (0..3).for_each(|_| _ = b.ue());
                b.at += 2;
                if b.flag() {
                    b.ue();
                }
                (0..2).for_each(|_| _ = b.ue());
                b.at += 4;
                assert!(!b.flag(), "tiles");
                b.at += 2;
                if b.flag() {
                    b.flag();
                    if !b.flag() {
                        (0..2).for_each(|_| _ = b.ue());
                    }
                }
                b.lists(Codec::Hevc, 0);
            }
            _ => {
                out.extend([0, 0, 0, 1]);
                out.extend(nal);
                continue;
            }
        }
        out.extend(b.nal());
    }
    s.nals = out;
    s.name = format!("{}, lists: {lists:?}", s.name);
    s
}

/// Streams of rivet's own, `RIVET_VULKAN_CASES` (4) that are drawn at random, and
/// every `.264` and `.265` file in `RIVET_VULKAN_STREAMS`. `RIVET_VULKAN_FROM` is
/// the first of the drawn ones, and leaves out the others.
fn streams() -> Vec<Stream> {
    let number = |name: &str| {
        let n = std::env::var(name).ok()?;
        Some(n.parse::<u64>().expect("a number"))
    };
    let from = number("RIVET_VULKAN_FROM");
    let cases = number("RIVET_VULKAN_CASES").unwrap_or(4);
    let drawn = (from.unwrap_or(0)..).take(cases as usize).filter_map(drawn);
    if from.is_some() {
        return drawn.collect();
    }
    let mut all: Vec<_> = drawn.collect();
    for size in [(640, 368), (1918, 1078)] {
        for bframes in [0, 2] {
            all.push(plain(Codec::H264, size, 8, bframes));
            all.push(plain(Codec::Hevc, size, 8, bframes));
            all.push(plain(Codec::Hevc, size, 10, bframes));
        }
    }
    for lists in [
        Lists::Sequence,
        Lists::Picture,
        Lists::Both,
        Lists::Standard,
    ] {
        if lists != Lists::Standard {
            all.push(scaled(plain(Codec::H264, (642, 370), 8, 2), lists));
        }
        for depth in [8, 10] {
            all.push(scaled(plain(Codec::Hevc, (642, 370), depth, 2), lists));
        }
    }
    let Some(dir) = std::env::var_os("RIVET_VULKAN_STREAMS") else {
        return all;
    };
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("RIVET_VULKAN_STREAMS")
        .map(|f| f.expect("a file").path())
        .collect();
    files.sort();
    for file in files {
        let codec = match file.extension().and_then(|e| e.to_str()) {
            Some("264" | "h264" | "jsv" | "avc" | "26l" | "jvt") => Codec::H264,
            Some("265" | "h265" | "hevc" | "bit" | "bin") => Codec::Hevc,
            _ => continue,
        };
        all.push(Stream {
            name: file.file_name().unwrap_or_default().display().to_string(),
            codec,
            nals: std::fs::read(&file).expect("a stream"),
        });
    }
    all
}

/// Decodes a stream, on `card` if there is one. The error is of what refuses it.
fn decode(
    s: &Stream,
    card: Option<Box<dyn FixedFunction>>,
    mut each: impl FnMut(Picture),
) -> Result<(), Error> {
    macro_rules! run {
        ($decoder:ident) => {{
            let mut d = match card {
                Some(card) => $decoder::with_fixed_function(card),
                None => $decoder::with_threads(8),
            };
            for nal in h26x::nal::annexb_nals(&s.nals) {
                match d.push_nal(nal) {
                    Err(e @ (Error::Unsupported(_) | Error::Device(_))) => return Err(e),
                    // Damage: a decoder goes on after it.
                    _ => {}
                }
                while let Some(p) = d.try_next_picture() {
                    each(p);
                }
            }
            d.flush()?;
            while let Some(p) = d.next_picture() {
                each(p);
            }
        }};
    }
    match s.codec {
        Codec::H264 => run!(H264Decoder),
        Codec::Hevc => run!(HevcDecoder),
    }
    Ok(())
}

/// The first card with a decoder, or nothing: a failure with
/// `RIVET_REQUIRE_CARD=1`.
fn a_card(codec: Codec) -> Option<Box<dyn FixedFunction>> {
    let why = match vulkan() {
        Ok(v) => match v.cards.iter().find(|c| c.family(codec).is_some()) {
            Some(card) => {
                let decoder = session::Decoder::on(v, card, codec).expect("a decoder");
                return Some(Box::new(decoder));
            }
            None => format!("no card has a decoder for {}", codec.name()),
        },
        Err(e) => format!("{e:#}"),
    };
    let required = std::env::var("RIVET_REQUIRE_CARD").is_ok_and(|v| v == "1");
    assert!(!required, "{why}");
    eprintln!("SKIPPED: {why}");
    None
}

#[test]
fn a_card_makes_the_pictures_that_the_cpu_makes() {
    // Before the streams, which take minutes to make in a debug build.
    if [Codec::H264, Codec::Hevc]
        .into_iter()
        .all(|c| a_card(c).is_none())
    {
        return;
    }
    let mut wrong = Vec::new();
    // Longer, for the speed.
    let times = std::env::var("RIVET_VULKAN_REPEAT");
    let times = times.map_or(1, |n| n.parse().expect("RIVET_VULKAN_REPEAT"));
    for mut s in streams() {
        s.nals = s.nals.repeat(times);
        let Some(card) = a_card(s.codec) else {
            continue;
        };
        let start = Instant::now();
        let mut ours: Vec<Picture> = Vec::new();
        let done = decode(&s, Some(card), |p| ours.push(p));
        let took = start.elapsed().as_secs_f64();
        if let Err(Error::Unsupported(why)) = &done {
            eprintln!("{:44} refused: {why}", s.name);
            continue;
        }
        let start = Instant::now();
        let mut theirs: Vec<Picture> = Vec::new();
        let software = decode(&s, None, |p| theirs.push(p));
        let software_took = start.elapsed().as_secs_f64();
        if let Err(e) = software {
            eprintln!("{:44} the CPU refuses it: {e}", s.name);
            continue;
        }
        let differs = ours.iter().zip(&theirs).position(|(a, b)| {
            (a.width, a.height, a.bit_depth, a.poc) != (b.width, b.height, b.bit_depth, b.poc)
                || a.data != b.data
        });
        let rate = |t: f64| theirs.len() as f64 / t;
        let result = match (done, differs) {
            (Err(e), _) => format!("FAILED: {e}"),
            (_, Some(i)) => {
                let (a, b) = (&ours[i], &theirs[i]);
                let at = a.data.iter().zip(&b.data).position(|(a, b)| a != b);
                format!(
                    "DIFFERS in picture {i} (poc {} and {}, decoded as {} and {}) at byte {at:?}",
                    a.poc, b.poc, a.decode_index, b.decode_index
                )
            }
            _ if theirs.is_empty() => "FAILED: nothing to compare".into(),
            _ if ours.len() != theirs.len() => {
                format!("DIFFERS: {} pictures, not {}", ours.len(), theirs.len())
            }
            _ => "the same".into(),
        };
        eprintln!(
            "{:44} {:4} pictures, card {:4.0} fps, 8 threads {:4.0} fps: {result}",
            s.name,
            theirs.len(),
            rate(took),
            rate(software_took)
        );
        if result != "the same" {
            wrong.push(s.name);
        }
    }
    assert!(wrong.is_empty(), "{} differ: {wrong:#?}", wrong.len());
}

#[test]
fn reference_sets_are_steps_from_one_picture_to_the_next() {
    let set = StRps {
        neg: vec![(-1, true), (-3, false), (-8, true)],
        pos: vec![(2, false), (3, true)],
    };
    let of = hevc::short_term(&set);
    assert_eq!((of.num_negative_pics, of.num_positive_pics), (3, 2));
    assert_eq!(of.delta_poc_s0_minus1[..4], [0, 1, 4, 0]);
    assert_eq!(of.delta_poc_s1_minus1[..3], [1, 0, 0]);
    assert_eq!(of.used_by_curr_pic_s0_flag, 0b101);
    assert_eq!(of.used_by_curr_pic_s1_flag, 0b10);
}

#[test]
fn lists_in_a_stream_are_the_ones_it_is_decoded_with() {
    for codec in [Codec::H264, Codec::Hevc] {
        let plain = || plain(codec, (130, 98), 8, 0);
        let pictures = |s: &Stream| {
            let mut out = Vec::new();
            decode(s, None, |p| out.push(p.data.clone())).expect("a stream");
            assert_eq!(out.len(), 24, "{}", s.name);
            out
        };
        let without = pictures(&plain());
        for lists in [
            Lists::Sequence,
            Lists::Picture,
            Lists::Both,
            Lists::Standard,
        ] {
            if (codec, lists) != (Codec::H264, Lists::Standard) {
                assert_ne!(pictures(&scaled(plain(), lists)), without, "{lists:?}");
            }
        }
    }
}
