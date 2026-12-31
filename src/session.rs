//! A decoder on a card: a session for the stream's size and profile, and the
//! pictures that are on their way through it.
//!
//! A picture is two commands: the decoder writes it to its slot, and a compute
//! queue copies it to memory that the host can read. Each waits for the one
//! before it on one timeline, so a slot that is copied is not yet written again.

use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::native as std_video;

use h26x::gpu::device::{DeviceError, DeviceResult};
use h26x::gpu::fixed::{
    Decoding, FixedFunction, H264Picture, H264Reference, HevcPicture, Samples, Slices,
};

use crate::{Card, Codec, Vulkan, h264, hevc, locked};

type Did<T = ()> = Result<T, vk::Result>;

/// How long a picture may take. The card is lost if it takes longer.
const PATIENCE: u64 = 10_000_000_000;
/// Parameter sets that are kept, for a stream that goes from one to another.
const SETS: usize = 16;

/// What a session is made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shape {
    codec: Codec,
    profile: u32,
    bits: u32,
    width: u32,
    height: u32,
}

/// What the card says about a shape.
struct Takes {
    slots: u32,
    references: u32,
    offset: u64,
    size: u64,
    granularity: vk::Extent2D,
    /// Pictures are shown from where they are kept.
    together: bool,
    header: vk::ExtensionProperties,
}

impl Shape {
    /// The shape of an H.264 stream, or why there can be no session for it.
    fn h264(sps: &h26x::h264::Sps) -> Result<Self, String> {
        if !sps.frame_mbs_only {
            return Err("interlaced H.264 is not for Vulkan Video here".into());
        }
        if (
            sps.chroma_format_idc,
            sps.bit_depth_luma,
            sps.chroma_bit_depth(),
        ) != (1, 8, 8)
        {
            return Err("only 8-bit 4:2:0 H.264 is for Vulkan Video here".into());
        }
        let profile = h264::profile(sps);
        Ok(Self {
            codec: Codec::H264,
            profile: profile
                .ok_or_else(|| format!("Vulkan has no H.264 profile {}", sps.profile_idc))?,
            bits: 8,
            width: sps.pic_width_in_mbs * 16,
            height: sps.frame_height_in_mbs() * 16,
        })
    }

    fn hevc(sps: &h26x::hevc::Sps) -> Result<Self, String> {
        match hevc::profile(sps) {
            Some(profile)
                if sps.chroma_format_idc == 1 && sps.bit_depth_luma == sps.bit_depth_chroma =>
            {
                Ok(Self {
                    codec: Codec::Hevc,
                    profile,
                    bits: sps.bit_depth_luma,
                    width: sps.width,
                    height: sps.height,
                })
            }
            _ => Err("only H.265 of Main and Main 10 is for Vulkan Video here".into()),
        }
    }

    /// Runs `f` with the profile's structs, which point to one another.
    fn profile<T>(self, f: impl FnOnce(&vk::VideoProfileInfoKHR<'_>) -> T) -> T {
        let depth = if self.bits == 8 {
            vk::VideoComponentBitDepthFlagsKHR::TYPE_8
        } else {
            vk::VideoComponentBitDepthFlagsKHR::TYPE_10
        };
        let mut avc = vk::VideoDecodeH264ProfileInfoKHR::default()
            .std_profile_idc(self.profile as _)
            .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
        let mut hevc =
            vk::VideoDecodeH265ProfileInfoKHR::default().std_profile_idc(self.profile as _);
        let info = vk::VideoProfileInfoKHR::default()
            .video_codec_operation(self.codec.operation())
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(depth)
            .chroma_bit_depth(depth);
        f(&match self.codec {
            Codec::H264 => info.push_next(&mut avc),
            Codec::Hevc => info.push_next(&mut hevc),
        })
    }

    fn format(self) -> vk::Format {
        if self.bits == 8 {
            vk::Format::G8_B8R8_2PLANE_420_UNORM
        } else {
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        }
    }

    /// Bytes from one row of a decoded picture to the next, and in all of it.
    fn size(self) -> (u64, u64) {
        let row = u64::from(self.width) * if self.bits == 8 { 1 } else { 2 };
        (row, row * u64::from(self.height) * 3 / 2)
    }

    /// What the card says about it, or why it does not take it.
    fn takes(self, vulkan: &Vulkan, card: &Card) -> Result<Takes, String> {
        let video = ash::khr::video_queue::Instance::new(&vulkan.entry, &vulkan.instance);
        let name = self.codec.name();
        let mut avc = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut hevc = vk::VideoDecodeH265CapabilitiesKHR::default();
        let mut decode = vk::VideoDecodeCapabilitiesKHR::default();
        let mut has = vk::VideoCapabilitiesKHR::default().push_next(&mut decode);
        has = match self.codec {
            Codec::H264 => has.push_next(&mut avc),
            Codec::Hevc => has.push_next(&mut hevc),
        };
        // SAFETY: a card of this instance, and structs that its driver knows.
        let asked = self.profile(|p| unsafe {
            (video.fp().get_physical_device_video_capabilities_khr)(card.raw, p, &raw mut has)
        });
        if asked != vk::Result::SUCCESS {
            return Err(format!(
                "the {} does not decode {}-bit {name} of profile {} ({asked})",
                card.name, self.bits, self.profile
            ));
        }
        let (min, max) = (has.min_coded_extent, has.max_coded_extent);
        let takes = Takes {
            slots: has.max_dpb_slots.min(17),
            references: has.max_active_reference_pictures.min(16),
            offset: has.min_bitstream_buffer_offset_alignment.max(1),
            size: has.min_bitstream_buffer_size_alignment.max(1),
            granularity: has.picture_access_granularity,
            header: has.std_header_version,
            together: false,
        };
        let together = decode
            .flags
            .contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE);
        let within = |n: u32, min: u32, max: u32| (min..=max).contains(&n);
        if !within(self.width, min.width, max.width) || !within(self.height, min.height, max.height)
        {
            return Err(format!(
                "the {} decodes {name} from {}x{} to {}x{}, not {}x{}",
                card.name, min.width, min.height, max.width, max.height, self.width, self.height
            ));
        }
        let takes = Takes { together, ..takes };
        for usage in takes.usages() {
            if !self.has_format(&video, card, usage) {
                return Err(format!(
                    "the {} has no image to decode {name} to that can be copied",
                    card.name
                ));
            }
        }
        Ok(takes)
    }

    fn has_format(
        self,
        video: &ash::khr::video_queue::Instance,
        card: &Card,
        usage: vk::ImageUsageFlags,
    ) -> bool {
        self.profile(|p| {
            let mut list = vk::VideoProfileListInfoKHR::default().profiles(std::slice::from_ref(p));
            let info = vk::PhysicalDeviceVideoFormatInfoKHR::default()
                .image_usage(usage)
                .push_next(&mut list);
            let ask = video.fp().get_physical_device_video_format_properties_khr;
            let mut count = 0;
            // SAFETY: as in `takes`; then `all` has room for `count`.
            unsafe {
                if ask(
                    card.raw,
                    &raw const info,
                    &raw mut count,
                    std::ptr::null_mut(),
                ) != vk::Result::SUCCESS
                {
                    return false;
                }
                let mut all = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
                let _ = ask(card.raw, &raw const info, &raw mut count, all.as_mut_ptr());
                (all.iter().take(count as usize)).any(|f| {
                    f.format == self.format() && f.image_tiling == vk::ImageTiling::OPTIMAL
                })
            }
        })
    }
}

impl Takes {
    /// What the images are for: the slots', then the output's if it has its own.
    fn usages(&self) -> Vec<vk::ImageUsageFlags> {
        let (dpb, dst, copied) = (
            vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR,
            vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR,
            vk::ImageUsageFlags::TRANSFER_SRC,
        );
        if self.together {
            vec![dpb | dst | copied]
        } else {
            vec![dpb, dst | copied]
        }
    }
}

/// The device, for as long as anything of it is in use.
struct Device {
    raw: ash::Device,
    card: &'static Card,
    vulkan: &'static Vulkan,
    codec: Codec,
    family: u32,
    /// The decoder's queue and the copier's, which may be one.
    queues: Mutex<(vk::Queue, vk::Queue)>,
    video: ash::khr::video_queue::Device,
    decode: ash::khr::video_decode_queue::Device,
    sync: ash::khr::synchronization2::Device,
    /// Counts the commands that are done.
    clock: vk::Semaphore,
    /// Those that no picture uses now.
    spare: Mutex<Vec<Flight>>,
}

/// Memory that the host sees.
#[derive(Default)]
struct Host {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    at: usize,
    len: u64,
}

struct Image {
    raw: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

/// What a picture has while it is on its way.
struct Flight {
    pools: [vk::CommandPool; 2],
    lists: [vk::CommandBuffer; 2],
    status: vk::QueryPool,
    slices: Host,
    samples: Host,
}

struct Session {
    shape: Shape,
    takes: Takes,
    raw: vk::VideoSessionKHR,
    memory: Vec<vk::DeviceMemory>,
    slots: Image,
    output: Option<Image>,
    /// Whose picture each slot has.
    holds: Vec<Option<u64>>,
    sets: Vec<(Sets, vk::VideoSessionParametersKHR)>,
    begun: bool,
}

/// Parameter sets that a session has.
#[derive(PartialEq)]
enum Sets {
    H264(Box<(h26x::h264::Sps, h26x::h264::Pps)>),
    Hevc(Box<(h26x::hevc::Sps, h26x::hevc::Pps)>),
}

/// A card's decoder for one stream.
pub struct Decoder {
    device: Arc<Device>,
    /// The session, and the clock when all that was given is done.
    state: Mutex<(Option<Session>, u64)>,
}

/// A reference picture's numbers, as its codec writes them.
#[derive(Clone, Copy)]
enum Marks {
    H264(std_video::StdVideoDecodeH264ReferenceInfo),
    Hevc(std_video::StdVideoDecodeH265ReferenceInfo),
}

/// A picture to decode.
#[derive(Clone, Copy)]
enum Picture<'a> {
    H264(&'a H264Picture<'a>),
    Hevc(&'a HevcPicture<'a>),
}

/// What the card is asked to do.
struct Work<'a> {
    params: vk::VideoSessionParametersKHR,
    slices: &'a Slices,
    about: About,
    /// The slots of the reference pictures, and this one's.
    references: Vec<(usize, Marks)>,
    own: (usize, Marks),
}

/// A picture, as its codec writes it.
enum About {
    H264(std_video::StdVideoDecodeH264PictureInfo),
    Hevc(std_video::StdVideoDecodeH265PictureInfo),
}

impl<'a> Picture<'a> {
    fn id(self) -> u64 {
        match self {
            Self::H264(p) => p.id,
            Self::Hevc(p) => p.id,
        }
    }

    fn slices(self) -> &'a Slices {
        match self {
            Self::H264(p) => p.slices,
            Self::Hevc(p) => p.slices,
        }
    }

    fn shape(self) -> Result<Shape, String> {
        match self {
            Self::H264(p) => Shape::h264(p.sps),
            Self::Hevc(p) => Shape::hevc(p.sps),
        }
    }

    /// Every picture that is kept, those that this one refers to first.
    ///
    /// AMD's decoder needs the others too: without them, some pictures with
    /// weights come out wrong.
    fn references(self) -> Vec<(u64, Marks)> {
        match self {
            Self::H264(p) => (p.references.iter())
                .map(|r| (r.id, Marks::H264(h264::reference(r))))
                .collect(),
            Self::Hevc(p) => {
                let mut all: Vec<_> = (p.references.iter())
                    .map(|r| (r.id, Marks::Hevc(hevc::reference(r.poc, r.long_term))))
                    .collect();
                all.sort_by_key(|(id, _)| !p.sets.iter().any(|set| set.contains(id)));
                all
            }
        }
    }

    fn own(self) -> Marks {
        match self {
            Self::H264(p) => Marks::H264(h264::reference(&H264Reference {
                id: p.id,
                frame_num: p.header.frame_num,
                long_term: false,
                poc: p.poc,
            })),
            Self::Hevc(p) => Marks::Hevc(hevc::reference(p.poc, false)),
        }
    }

    fn about(self, slot: &dyn Fn(u64) -> Option<u8>) -> About {
        match self {
            Self::H264(p) => About::H264(h264::picture(p)),
            Self::Hevc(p) => About::Hevc(hevc::picture(p, slot)),
        }
    }

    /// Whether `sets` are its parameter sets.
    fn is_of(self, sets: &Sets) -> bool {
        match (self, sets) {
            (Self::H264(p), Sets::H264(s)) => s.0 == *p.sps && s.1 == *p.pps,
            (Self::Hevc(p), Sets::Hevc(s)) => s.0 == *p.sps && s.1 == *p.pps,
            _ => false,
        }
    }

    /// Gives a session its parameter sets.
    ///
    /// # Safety
    ///
    /// The session is a live one of the device.
    unsafe fn sets(
        self,
        device: &Device,
        session: vk::VideoSessionKHR,
    ) -> Did<(Sets, vk::VideoSessionParametersKHR)> {
        let info = vk::VideoSessionParametersCreateInfoKHR::default().video_session(session);
        match self {
            Self::H264(p) => {
                let of = h264::Sets::new(p.sps, p.scaling);
                let (sps, pps) = ([of.sps(p.sps)], [of.pps(p.pps)]);
                let add = vk::VideoDecodeH264SessionParametersAddInfoKHR::default()
                    .std_sp_ss(&sps)
                    .std_pp_ss(&pps);
                let mut all = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default()
                    .max_std_sps_count(1)
                    .max_std_pps_count(1)
                    .parameters_add_info(&add);
                let known = Sets::H264(Box::new((p.sps.clone(), p.pps.clone())));
                // SAFETY: the session is live, and the sets live through the call.
                Ok((known, unsafe {
                    device.parameters(&info.push_next(&mut all))
                }?))
            }
            Self::Hevc(p) => {
                let of = hevc::Sets::new(p.sps, p.scaling);
                let (vps, sps) = ([of.vps(p.sps)], [of.sps(p.sps)]);
                let pps = [of.pps(p.pps, p.sps.vps_id)];
                let add = vk::VideoDecodeH265SessionParametersAddInfoKHR::default()
                    .std_vp_ss(&vps)
                    .std_sp_ss(&sps)
                    .std_pp_ss(&pps);
                let mut all = vk::VideoDecodeH265SessionParametersCreateInfoKHR::default()
                    .max_std_vps_count(1)
                    .max_std_sps_count(1)
                    .max_std_pps_count(1)
                    .parameters_add_info(&add);
                let known = Sets::Hevc(Box::new((p.sps.clone(), p.pps.clone())));
                // SAFETY: as above.
                Ok((known, unsafe {
                    device.parameters(&info.push_next(&mut all))
                }?))
            }
        }
    }
}

impl Decoder {
    pub fn on(vulkan: &'static Vulkan, card: &'static Card, codec: Codec) -> anyhow::Result<Self> {
        let family = card.family(codec);
        let family = family.ok_or_else(|| anyhow::anyhow!("it has no such decoder"))?;
        let device = Device::on(vulkan, card, codec, family)?;
        Ok(Self {
            device: Arc::new(device),
            state: Mutex::new((None, 0)),
        })
    }

    fn refuses(&self, shape: Result<Shape, String>) -> Option<String> {
        let shape = match shape {
            Ok(shape) if shape.codec == self.device.codec => shape,
            Ok(_) => return Some("a decoder of the other codec".into()),
            Err(why) => return Some(why),
        };
        shape.takes(self.device.vulkan, self.device.card).err()
    }

    fn give(&self, p: Picture<'_>) -> DeviceResult<Box<dyn Decoding>> {
        let shape = p.shape().map_err(DeviceError)?;
        let mut state = locked(&self.state);
        let (session, now) = &mut *state;
        let device = &self.device;
        let fail = |e| failed(device, e);
        // SAFETY: all of it is this device's, and what is replaced has been
        // waited for.
        let flight = unsafe {
            if session.as_ref().is_none_or(|s| s.shape != shape) {
                device.wait(*now).map_err(fail)?;
                if let Some(old) = session.take() {
                    old.destroy(device);
                }
                *session = Some(Session::new(device, shape)?);
            }
            let Some(session) = session else {
                return Err(DeviceError("no session".into()));
            };
            let (slot, references) = session.places(&p).ok_or_else(|| {
                DeviceError(format!(
                    "the {} keeps {} pictures, and the stream needs more",
                    device.card.name,
                    session.holds.len()
                ))
            })?;
            let params = session.params(device, &p, *now).map_err(fail)?;
            let work = Work {
                params,
                slices: p.slices(),
                about: p.about(&|id| session.slot(id)),
                references,
                own: (slot, p.own()),
            };
            let mut flight = device.flight().map_err(fail)?;
            if let Err(e) = flight.fly(device, session, &work, *now) {
                // If only one of the two is on its way, the clock stops, and the
                // next wait says that the card is lost.
                locked(&device.spare).push(flight);
                return Err(fail(e));
            }
            session.holds[slot] = Some(p.id());
            session.begun = true;
            *now += 2;
            flight
        };
        let (stride, bytes) = shape.size();
        Ok(Box::new(Going {
            device: self.device.clone(),
            flight: Some(flight),
            done: *now,
            stride: stride as usize,
            luma: (stride * u64::from(shape.height)) as usize,
            bytes: bytes as usize,
        }))
    }
}

fn failed(device: &Device, e: vk::Result) -> DeviceError {
    let name = &device.card.name;
    DeviceError(format!("the decoder of the {name} failed: {e}"))
}

impl FixedFunction for Decoder {
    fn refuses_h264(&self, sps: &h26x::h264::Sps) -> Option<String> {
        self.refuses(Shape::h264(sps))
    }

    fn refuses_hevc(&self, sps: &h26x::hevc::Sps) -> Option<String> {
        self.refuses(Shape::hevc(sps))
    }

    fn h264(&self, p: &H264Picture<'_>) -> DeviceResult<Box<dyn Decoding>> {
        self.give(Picture::H264(p))
    }

    fn hevc(&self, p: &HevcPicture<'_>) -> DeviceResult<Box<dyn Decoding>> {
        self.give(Picture::Hevc(p))
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let (session, now) = &mut *locked(&self.state);
        if let Some(session) = session.take() {
            // SAFETY: waited for, as far as the card answers; it is ours.
            unsafe {
                let _ = self.device.wait(*now);
                session.destroy(&self.device);
            }
        }
    }
}

impl Device {
    fn on(vulkan: &'static Vulkan, card: &'static Card, codec: Codec, family: u32) -> Did<Self> {
        let first = [1.0];
        let mut queues = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&first),
        ];
        if card.copies != family {
            queues.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(card.copies)
                    .queue_priorities(&first),
            );
        }
        let extensions = [
            ash::khr::video_queue::NAME.as_ptr(),
            ash::khr::video_decode_queue::NAME.as_ptr(),
            ash::khr::synchronization2::NAME.as_ptr(),
            codec.extension().as_ptr(),
        ];
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut sync2 =
            vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .push_next(&mut v12)
            .push_next(&mut sync2);
        // SAFETY: the card has the extensions (`Card::of`), and what comes of it is
        // this device's.
        unsafe {
            let raw = vulkan.instance.create_device(card.raw, &info, None)?;
            let mut kind =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
            let clock = match raw.create_semaphore(&info, None) {
                Ok(clock) => clock,
                Err(e) => {
                    raw.destroy_device(None);
                    return Err(e);
                }
            };
            let queues = (
                raw.get_device_queue(family, 0),
                raw.get_device_queue(card.copies, 0),
            );
            Ok(Self {
                video: ash::khr::video_queue::Device::new(&vulkan.instance, &raw),
                decode: ash::khr::video_decode_queue::Device::new(&vulkan.instance, &raw),
                sync: ash::khr::synchronization2::Device::new(&vulkan.instance, &raw),
                raw,
                card,
                vulkan,
                codec,
                family,
                queues: Mutex::new(queues),
                clock,
                spare: Mutex::default(),
            })
        }
    }

    unsafe fn wait(&self, until: u64) -> Did {
        let (clocks, values) = ([self.clock], [until]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&clocks)
            .values(&values);
        unsafe { self.raw.wait_semaphores(&info, PATIENCE) }
    }

    unsafe fn parameters(
        &self,
        info: &vk::VideoSessionParametersCreateInfoKHR<'_>,
    ) -> Did<vk::VideoSessionParametersKHR> {
        let mut made = vk::VideoSessionParametersKHR::null();
        let make = self.video.fp().create_video_session_parameters_khr;
        unsafe { make(self.raw.handle(), info, std::ptr::null(), &raw mut made) }
            .result_with_success(made)
    }

    /// Memory of a kind that `needs` allows, with as much of `wants` as there is:
    /// its first entry is best.
    unsafe fn memory(
        &self,
        needs: vk::MemoryRequirements,
        wants: &[vk::MemoryPropertyFlags],
    ) -> Did<vk::DeviceMemory> {
        let types = self.card.memory.memory_types_as_slice();
        let kind = wants.iter().find_map(|w| {
            (0u32..).zip(types).find(|(i, t)| {
                needs.memory_type_bits >> i & 1 == 1 && t.property_flags.contains(*w)
            })
        });
        let Some((kind, _)) = kind else {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        };
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind);
        unsafe { self.raw.allocate_memory(&info, None) }
    }

    /// Host memory for `len` bytes, in place of `old` if that is too small.
    unsafe fn host(
        &self,
        old: &mut Host,
        len: u64,
        shape: Shape,
        usage: vk::BufferUsageFlags,
    ) -> Did {
        if old.len >= len {
            return Ok(());
        }
        unsafe {
            self.drop_host(old);
            let video = usage.contains(vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR);
            let buffer = shape.profile(|p| {
                let mut list =
                    vk::VideoProfileListInfoKHR::default().profiles(std::slice::from_ref(p));
                let mut info = vk::BufferCreateInfo::default().size(len).usage(usage);
                if video {
                    info = info.push_next(&mut list);
                }
                self.raw.create_buffer(&info, None)
            })?;
            let mut new = Host {
                buffer,
                ..Host::default()
            };
            let seen =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // What the host only writes need not be cached.
            let cached = seen | vk::MemoryPropertyFlags::HOST_CACHED;
            let wants = [if video { seen } else { cached }, seen];
            let made = self
                .memory(self.raw.get_buffer_memory_requirements(buffer), &wants)
                .and_then(|memory| {
                    new.memory = memory;
                    self.raw.bind_buffer_memory(buffer, memory, 0)?;
                    let flags = vk::MemoryMapFlags::empty();
                    self.raw.map_memory(memory, 0, vk::WHOLE_SIZE, flags)
                });
            match made {
                Ok(at) => {
                    new.at = at as usize;
                    new.len = len;
                    *old = new;
                    Ok(())
                }
                Err(e) => {
                    self.drop_host(&mut new);
                    Err(e)
                }
            }
        }
    }

    unsafe fn drop_host(&self, h: &mut Host) {
        unsafe {
            self.raw.destroy_buffer(h.buffer, None);
            self.raw.free_memory(h.memory, None);
        }
        *h = Host::default();
    }

    unsafe fn image(&self, shape: Shape, takes: &Takes, usage: vk::ImageUsageFlags) -> Did<Image> {
        let layers = if usage.contains(vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR) {
            takes.slots
        } else {
            1
        };
        let up = |n: u32, to: u32| n.next_multiple_of(to.max(2));
        let families = [self.family, self.card.copies];
        let shared = families[0] != families[1];
        unsafe {
            let image = shape.profile(|p| {
                let mut list =
                    vk::VideoProfileListInfoKHR::default().profiles(std::slice::from_ref(p));
                let mut info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(shape.format())
                    .extent(vk::Extent3D {
                        width: up(shape.width, takes.granularity.width),
                        height: up(shape.height, takes.granularity.height),
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(layers)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .push_next(&mut list);
                if shared {
                    info = info
                        .sharing_mode(vk::SharingMode::CONCURRENT)
                        .queue_family_indices(&families);
                }
                self.raw.create_image(&info, None)
            })?;
            let mut out = Image {
                raw: image,
                memory: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
            };
            let own = [
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            ];
            let made = self
                .memory(self.raw.get_image_memory_requirements(image), &own)
                .and_then(|memory| {
                    out.memory = memory;
                    self.raw.bind_image_memory(image, memory, 0)?;
                    // A view may be for less than the image is.
                    let mut only = vk::ImageViewUsageCreateInfo::default()
                        .usage(usage & !vk::ImageUsageFlags::TRANSFER_SRC);
                    let info = vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(shape.format())
                        .subresource_range(layers_of(0, layers))
                        .push_next(&mut only);
                    self.raw.create_image_view(&info, None)
                });
            match made {
                Ok(view) => {
                    out.view = view;
                    Ok(out)
                }
                Err(e) => {
                    self.drop_image(&out);
                    Err(e)
                }
            }
        }
    }

    unsafe fn drop_image(&self, i: &Image) {
        unsafe {
            self.raw.destroy_image_view(i.view, None);
            self.raw.destroy_image(i.raw, None);
            self.raw.free_memory(i.memory, None);
        }
    }

    unsafe fn flight(&self) -> Did<Flight> {
        if let Some(f) = locked(&self.spare).pop() {
            return Ok(f);
        }
        let mut new = Flight {
            pools: Default::default(),
            lists: Default::default(),
            status: vk::QueryPool::null(),
            slices: Host::default(),
            samples: Host::default(),
        };
        let made = (|| {
            for (i, family) in [self.family, self.card.copies].into_iter().enumerate() {
                let info = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT);
                unsafe {
                    new.pools[i] = self.raw.create_command_pool(&info, None)?;
                    let info = vk::CommandBufferAllocateInfo::default()
                        .command_pool(new.pools[i])
                        .command_buffer_count(1);
                    new.lists[i] = self.raw.allocate_command_buffers(&info)?[0];
                }
            }
            Ok(())
        })();
        match made {
            Ok(()) => Ok(new),
            Err(e) => {
                unsafe { self.drop_flight(&mut new) };
                Err(e)
            }
        }
    }

    unsafe fn drop_flight(&self, f: &mut Flight) {
        unsafe {
            for pool in f.pools {
                self.raw.destroy_command_pool(pool, None);
            }
            self.raw.destroy_query_pool(f.status, None);
            self.drop_host(&mut f.slices);
            self.drop_host(&mut f.samples);
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: nothing else has it, and nothing of it is running.
        unsafe {
            let _ = self.raw.device_wait_idle();
            let mut spare = std::mem::take(&mut *locked(&self.spare));
            for f in &mut spare {
                self.drop_flight(f);
            }
            self.raw.destroy_semaphore(self.clock, None);
            self.raw.destroy_device(None);
        }
    }
}

fn layers_of(first: u32, count: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .base_array_layer(first)
        .layer_count(count)
}

impl Session {
    unsafe fn new(device: &Device, shape: Shape) -> DeviceResult<Self> {
        let takes = shape
            .takes(device.vulkan, device.card)
            .map_err(DeviceError)?;
        unsafe { Self::make(device, shape, takes) }.map_err(|e| failed(device, e))
    }

    unsafe fn make(device: &Device, shape: Shape, takes: Takes) -> Did<Self> {
        let mut raw = vk::VideoSessionKHR::null();
        let fp = device.video.fp();
        let handle = device.raw.handle();
        unsafe {
            shape
                .profile(|p| {
                    let info = vk::VideoSessionCreateInfoKHR::default()
                        .queue_family_index(device.family)
                        .video_profile(p)
                        .picture_format(shape.format())
                        .reference_picture_format(shape.format())
                        .max_coded_extent(vk::Extent2D {
                            width: shape.width,
                            height: shape.height,
                        })
                        .max_dpb_slots(takes.slots)
                        .max_active_reference_pictures(takes.references)
                        .std_header_version(&takes.header);
                    (fp.create_video_session_khr)(
                        handle,
                        &raw const info,
                        std::ptr::null(),
                        &raw mut raw,
                    )
                })
                .result()?;
            let slots = takes.slots as usize;
            let nothing = Image {
                raw: vk::Image::null(),
                memory: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
            };
            let mut new = Self {
                shape,
                takes,
                raw,
                memory: Vec::new(),
                slots: nothing,
                output: None,
                holds: vec![None; slots],
                sets: Vec::new(),
                begun: false,
            };
            match new.furnish(device) {
                Ok(()) => Ok(new),
                Err(e) => {
                    new.destroy(device);
                    Err(e)
                }
            }
        }
    }

    /// The memory that the session asks for, and the images.
    unsafe fn furnish(&mut self, device: &Device) -> Did {
        let fp = device.video.fp();
        let handle = device.raw.handle();
        unsafe {
            let mut count = 0;
            let ask = fp.get_video_session_memory_requirements_khr;
            ask(handle, self.raw, &raw mut count, std::ptr::null_mut()).result()?;
            let mut needs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); count as usize];
            ask(handle, self.raw, &raw mut count, needs.as_mut_ptr()).result()?;
            let own = [
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            ];
            let mut binds = Vec::new();
            for need in needs.iter().take(count as usize) {
                let of = need.memory_requirements;
                let memory = device.memory(of, &own)?;
                self.memory.push(memory);
                binds.push(
                    vk::BindVideoSessionMemoryInfoKHR::default()
                        .memory_bind_index(need.memory_bind_index)
                        .memory(memory)
                        .memory_size(of.size),
                );
            }
            (fp.bind_video_session_memory_khr)(
                handle,
                self.raw,
                binds.len() as u32,
                binds.as_ptr(),
            )
            .result()?;
            let usages = self.takes.usages();
            self.slots = device.image(self.shape, &self.takes, usages[0])?;
            if let Some(&usage) = usages.get(1) {
                self.output = Some(device.image(self.shape, &self.takes, usage)?);
            }
        }
        Ok(())
    }

    /// Where a picture is.
    fn slot(&self, id: u64) -> Option<u8> {
        let at = self.holds.iter().position(|h| *h == Some(id))?;
        Some(at as u8)
    }

    /// A free slot for `p` and those of its references, once what is no longer
    /// one has left its own. None if there is no free one.
    fn places(&mut self, p: &Picture<'_>) -> Option<(usize, Vec<(usize, Marks)>)> {
        let references = p.references();
        for h in &mut self.holds {
            if h.is_some_and(|h| references.iter().all(|(id, _)| *id != h)) {
                *h = None;
            }
        }
        let free = self.holds.iter().position(Option::is_none)?;
        let mut slots: Vec<(usize, Marks)> = Vec::with_capacity(references.len());
        for (id, marks) in references {
            if let Some(at) = self.slot(id).map(usize::from)
                && slots.iter().all(|(had, _)| *had != at)
            {
                slots.push((at, marks));
            }
        }
        slots.truncate(self.takes.references as usize);
        Some((free, slots))
    }

    /// The parameter sets of `p`, made if they are new.
    unsafe fn params(
        &mut self,
        device: &Device,
        p: &Picture<'_>,
        now: u64,
    ) -> Did<vk::VideoSessionParametersKHR> {
        if let Some((_, had)) = self.sets.iter().find(|(s, _)| p.is_of(s)) {
            return Ok(*had);
        }
        unsafe {
            if self.sets.len() >= SETS {
                device.wait(now)?;
                let (_, old) = self.sets.remove(0);
                Self::forget(device, old);
            }
            let new = p.sets(device, self.raw)?;
            let params = new.1;
            self.sets.push(new);
            Ok(params)
        }
    }

    unsafe fn forget(device: &Device, sets: vk::VideoSessionParametersKHR) {
        let drop = device.video.fp().destroy_video_session_parameters_khr;
        unsafe { drop(device.raw.handle(), sets, std::ptr::null()) };
    }

    /// Once nothing of it is running.
    unsafe fn destroy(mut self, device: &Device) {
        unsafe {
            for (_, sets) in std::mem::take(&mut self.sets) {
                Self::forget(device, sets);
            }
            let drop = device.video.fp().destroy_video_session_khr;
            drop(device.raw.handle(), self.raw, std::ptr::null());
            for memory in self.memory {
                device.raw.free_memory(memory, None);
            }
            device.drop_image(&self.slots);
            if let Some(o) = &self.output {
                device.drop_image(o);
            }
        }
    }
}

impl Flight {
    /// Records a picture and gives it to the queues.
    unsafe fn fly(&mut self, device: &Device, session: &Session, work: &Work<'_>, now: u64) -> Did {
        let slices = work.slices;
        let shape = session.shape;
        let raw = &device.raw;
        let len = (slices.data.len() as u64).next_multiple_of(session.takes.size);
        // Room for the next ones too, as pictures differ.
        let room = len.max(self.slices.len).max(1 << 16).next_power_of_two();
        unsafe {
            device.host(
                &mut self.slices,
                room.next_multiple_of(session.takes.size.max(session.takes.offset)),
                shape,
                vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR,
            )?;
            device.host(
                &mut self.samples,
                shape.size().1,
                shape,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let to = self.slices.at as *mut u8;
            to.copy_from_nonoverlapping(slices.data.as_ptr(), slices.data.len());
            to.add(slices.data.len())
                .write_bytes(0, len as usize - slices.data.len());
            if self.status == vk::QueryPool::null() && device.card.reports[device.family as usize] {
                self.status = shape.profile(|p| {
                    let mut p = *p;
                    let info = vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::RESULT_STATUS_ONLY_KHR)
                        .query_count(1)
                        .push_next(&mut p);
                    raw.create_query_pool(&info, None)
                })?;
            }
            let once = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for (pool, list) in self.pools.into_iter().zip(self.lists) {
                raw.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
                raw.begin_command_buffer(list, &once)?;
            }
            self.decode(device, session, work, len);
            self.copy(device, session, work.own.0);
            for list in self.lists {
                raw.end_command_buffer(list)?;
            }
            let queues = locked(&device.queues);
            for (i, queue) in [queues.0, queues.1].into_iter().enumerate() {
                let (after, then) = ([now + i as u64], [now + i as u64 + 1]);
                let clocks = [device.clock];
                let mut times = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&after)
                    .signal_semaphore_values(&then);
                let lists = [self.lists[i]];
                let all = [vk::PipelineStageFlags::ALL_COMMANDS];
                let work = vk::SubmitInfo::default()
                    .wait_semaphores(&clocks)
                    .wait_dst_stage_mask(&all)
                    .command_buffers(&lists)
                    .signal_semaphores(&clocks)
                    .push_next(&mut times);
                raw.queue_submit(queue, &[work], vk::Fence::null())?;
            }
        }
        Ok(())
    }

    /// `len` is of the slices, with what the card wants behind them.
    unsafe fn decode(&self, device: &Device, session: &Session, work: &Work<'_>, len: u64) {
        let list = self.lists[0];
        let shape = session.shape;
        let extent = vk::Extent2D {
            width: shape.width,
            height: shape.height,
        };
        let (dpb, dst) = (
            vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
            vk::ImageLayout::VIDEO_DECODE_DST_KHR,
        );
        let mut changes = vec![
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
                .dst_access_mask(
                    vk::AccessFlags2::VIDEO_DECODE_READ_KHR
                        | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                )
                .old_layout(if session.begun {
                    dpb
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .new_layout(dpb)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(session.slots.raw)
                .subresource_range(layers_of(0, session.takes.slots)),
        ];
        if let Some(output) = &session.output {
            changes.push(
                changes[0]
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(dst)
                    .image(output.raw)
                    .subresource_range(layers_of(0, 1)),
            );
        }
        let at = |slot: usize| {
            vk::VideoPictureResourceInfoKHR::default()
                .coded_extent(extent)
                .base_array_layer(slot as u32)
                .image_view_binding(session.slots.view)
        };
        // Each slot's picture and its codec's numbers, then the slots that point
        // to them: this picture's is the last.
        let all: Vec<_> = work.references.iter().chain([&work.own]).collect();
        let places: Vec<_> = all.iter().map(|(s, _)| at(*s)).collect();
        let mut avc = vec![vk::VideoDecodeH264DpbSlotInfoKHR::default(); all.len()];
        let mut hevc = vec![vk::VideoDecodeH265DpbSlotInfoKHR::default(); all.len()];
        let mut slots = Vec::with_capacity(all.len());
        for (((place, (slot, marks)), avc), hevc) in
            places.iter().zip(&all).zip(&mut avc).zip(&mut hevc)
        {
            let info = vk::VideoReferenceSlotInfoKHR::default()
                .slot_index(*slot as i32)
                .picture_resource(place);
            slots.push(match marks {
                Marks::H264(m) => {
                    avc.p_std_reference_info = m;
                    info.push_next(avc)
                }
                Marks::Hevc(m) => {
                    hevc.p_std_reference_info = m;
                    info.push_next(hevc)
                }
            });
        }
        // A slot that is given to a picture has no number until it has it.
        let mut bound = slots.clone();
        if let Some(own) = bound.last_mut() {
            own.slot_index = -1;
        }
        let begin = vk::VideoBeginCodingInfoKHR::default()
            .video_session(session.raw)
            .video_session_parameters(work.params)
            .reference_slots(&bound);
        let (own, others) = slots.split_last().expect("the picture's own");
        let offsets = &work.slices.at;
        let mut avc = vk::VideoDecodeH264PictureInfoKHR::default().slice_offsets(offsets);
        let mut hevc = vk::VideoDecodeH265PictureInfoKHR::default().slice_segment_offsets(offsets);
        let mut info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(self.slices.buffer)
            .src_buffer_range(len)
            .dst_picture_resource(match &session.output {
                Some(o) => vk::VideoPictureResourceInfoKHR::default()
                    .coded_extent(extent)
                    .image_view_binding(o.view),
                None => at(work.own.0),
            })
            .setup_reference_slot(own)
            .reference_slots(others);
        info = match &work.about {
            About::H264(p) => {
                avc.p_std_picture_info = p;
                info.push_next(&mut avc)
            }
            About::Hevc(p) => {
                hevc.p_std_picture_info = p;
                info.push_next(&mut hevc)
            }
        };
        let raw = &device.raw;
        let video = device.video.fp();
        unsafe {
            if self.status != vk::QueryPool::null() {
                raw.cmd_reset_query_pool(list, self.status, 0, 1);
            }
            let barrier = vk::DependencyInfo::default().image_memory_barriers(&changes);
            device.sync.cmd_pipeline_barrier2(list, &barrier);
            (video.cmd_begin_video_coding_khr)(list, &raw const begin);
            if !session.begun {
                let reset = vk::VideoCodingControlInfoKHR::default()
                    .flags(vk::VideoCodingControlFlagsKHR::RESET);
                (video.cmd_control_video_coding_khr)(list, &raw const reset);
            }
            if self.status != vk::QueryPool::null() {
                raw.cmd_begin_query(list, self.status, 0, vk::QueryControlFlags::empty());
            }
            (device.decode.fp().cmd_decode_video_khr)(list, &raw const info);
            if self.status != vk::QueryPool::null() {
                raw.cmd_end_query(list, self.status, 0);
            }
            let end = vk::VideoEndCodingInfoKHR::default();
            (video.cmd_end_video_coding_khr)(list, &raw const end);
        }
    }

    /// Copies the picture out of its slot, or out of the output's image.
    unsafe fn copy(&self, device: &Device, session: &Session, slot: usize) {
        let list = self.lists[1];
        let shape = session.shape;
        let (image, layer, layout) = match &session.output {
            Some(o) => (o.raw, 0, vk::ImageLayout::VIDEO_DECODE_DST_KHR),
            None => (
                session.slots.raw,
                slot as u32,
                vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
            ),
        };
        let from = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let to = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(layout)
            .new_layout(from)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(layers_of(layer, 1))];
        let back = [to[0]
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(from)
            .new_layout(layout)];
        let seen = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let plane = |aspect, at: u64, by: u32| {
            vk::BufferImageCopy::default()
                .buffer_offset(at)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .base_array_layer(layer)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: shape.width / by,
                    height: shape.height / by,
                    depth: 1,
                })
        };
        let luma = shape.size().0 * u64::from(shape.height);
        let planes = [
            plane(vk::ImageAspectFlags::PLANE_0, 0, 1),
            plane(vk::ImageAspectFlags::PLANE_1, luma, 2),
        ];
        unsafe {
            let first = vk::DependencyInfo::default().image_memory_barriers(&to);
            device.sync.cmd_pipeline_barrier2(list, &first);
            device
                .raw
                .cmd_copy_image_to_buffer(list, image, from, self.samples.buffer, &planes);
            let last = vk::DependencyInfo::default()
                .image_memory_barriers(&back)
                .memory_barriers(&seen);
            device.sync.cmd_pipeline_barrier2(list, &last);
        }
    }
}

/// A picture on its way.
struct Going {
    device: Arc<Device>,
    /// There until it is dropped.
    flight: Option<Flight>,
    done: u64,
    stride: usize,
    luma: usize,
    bytes: usize,
}

impl Decoding for Going {
    fn finish(self: Box<Self>, take: &mut dyn FnMut(Samples<'_>)) -> DeviceResult<()> {
        let device = &self.device;
        let flight = self.flight.as_ref().expect("until it is dropped");
        // SAFETY: the memory is this picture's, and the card is done with it.
        let (damaged, all) = unsafe {
            device.wait(self.done).map_err(|e| failed(device, e))?;
            let mut status = [0i32];
            let damaged = flight.status != vk::QueryPool::null()
                && device
                    .raw
                    .get_query_pool_results(
                        flight.status,
                        0,
                        &mut status,
                        vk::QueryResultFlags::WITH_STATUS_KHR,
                    )
                    .is_ok()
                && status[0] < 0;
            let all = std::slice::from_raw_parts(flight.samples.at as *const u8, self.bytes);
            (damaged, all)
        };
        take(Samples {
            luma: &all[..self.luma],
            chroma: &all[self.luma..],
            stride: self.stride,
            damaged,
        });
        Ok(())
    }
}

impl Drop for Going {
    fn drop(&mut self) {
        let Some(flight) = self.flight.take() else {
            return;
        };
        // SAFETY: a number to wait for. If that fails, the card is lost, and
        // the memory with it: it is kept until the device goes.
        let _ = unsafe { self.device.wait(self.done) };
        locked(&self.device.spare).push(flight);
    }
}
