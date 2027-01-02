# rivet-vulkan-video

Decodes H.264 and H.265 on a graphics card's own decoder, through Vulkan Video.
Imported as `vulkan_video`.

It is a `FixedFunction` of
[rivet-h26x](https://github.com/safewords/rivet-h26x-codecs): that crate reads the
headers, keeps the reference pictures and puts the output in order, and this one
has the card make the samples.

```rust
use vulkan_video::Codec;

let card = vulkan_video::open(&gpu, Codec::H264)?;
let mut decoder = h26x::h264::H264Decoder::with_fixed_function(card);
```

Every maker's graphics driver has Vulkan, so this needs none of AMF, NVDEC or
oneVPL. It needs a loader (`libvulkan1`) and the card's driver at run time, and
nothing at build time.

| Card | Driver | |
|---|---|---|
| AMD | RADV, of `mesa-vulkan-drivers` | proven on an RX 550 with Mesa 25.2.8 |
| Intel | ANV, of the same package | not run yet |
| NVIDIA | NVIDIA's own | not run yet |

Proven means that every picture of 600 streams with settings drawn at random is
what rivet's own decoder makes of it, bit for bit, and so are those of streams with
scaling lists of their own. Khronos's validation layer has nothing to say against
it. Long-term references have not been tried: no encoder here writes them.

It takes the work from the CPU; whether it is also faster depends on the card.
That RX 550 decodes 55 to 77 frames of 1080p a second, and spends 6 ms or more on
any picture, however small.

## What it takes

4:2:0 frames: H.264 of 8 bits (Baseline without its rarer tools, Main and High),
H.265 of 8 and 10 bits (Main and Main 10). Interlaced H.264 and everything else is
refused before the first picture, with the reason, and so is a size that the card
does not take. rivet then hands the stream to its next decoder.

For AMD's cards before the RX 6000, Mesa keeps the decoder to itself unless
`RADV_PERFTEST=video_decode` is in the environment. On Linux the process must be
able to open the card's `/dev/dri/renderD*`.

## Tests

`cargo test` compares the first card that has a decoder with the CPU, and skips
that if there is none; `RIVET_REQUIRE_CARD=1` makes it a failure.

| Variable | |
|---|---|
| `RIVET_VULKAN_CASES=600` | how many streams to draw at random (4) |
| `RIVET_VULKAN_FROM=87` | only those, from this one on |
| `RIVET_VULKAN_STREAMS=dir` | every `.264` and `.265` file in it as well |
| `RIVET_VULKAN_REPEAT=10` | each stream so many times over, for the speed |

## Committing

Formatting, clippy (with its pedantic lints) and the tests are checked before
a commit, so that what is pushed has passed them. Turn the hook on once in
each clone:

```sh
git config core.hooksPath .githooks
```

It runs the commands in [`.githooks/checks`](.githooks/checks) when a commit
stages something they could judge, and refuses the commit at the first that
fails.

## Licence

See [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE).
