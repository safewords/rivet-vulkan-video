//! H.264 and H.265 on a graphics card's own decoder, through Vulkan Video.
//!
//! The card gets a picture's slices as they are in the stream. The rest is
//! `rivet-h26x`'s: it reads the headers, keeps the reference pictures and puts the
//! output in order, and asks this crate ([`open`]) for the samples of each
//! picture, as a [`FixedFunction`].
//!
//! It needs the Vulkan loader (`libvulkan.so.1`, found at run time) and a driver
//! that has a queue for decoding. Mesa's for AMD's cards keeps it to itself for
//! cards before the RX 6000 unless `RADV_PERFTEST=video_decode` is set.
//!
//! 4:2:0 frames of 8 bits, and of 10 in H.265. Interlaced H.264 is refused, and
//! so is what the card itself does not take; the stream then goes to another
//! decoder.

mod h264;
mod hevc;
mod session;
#[cfg(test)]
mod tests;

use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use anyhow::{Context as _, Result};
use ash::vk;

use gpu::cards::{GpuDevice, GpuVendor};
pub use h26x::gpu::fixed::FixedFunction;

/// A codec that this crate has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Codec {
    /// H.264.
    H264,
    /// H.265.
    Hevc,
}

impl Codec {
    fn operation(self) -> vk::VideoCodecOperationFlagsKHR {
        match self {
            Self::H264 => h264::OPERATION,
            Self::Hevc => hevc::OPERATION,
        }
    }

    fn extension(self) -> &'static std::ffi::CStr {
        match self {
            Self::H264 => ash::khr::video_decode_h264::NAME,
            Self::Hevc => ash::khr::video_decode_h265::NAME,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Hevc => "H.265",
        }
    }
}

fn locked<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Vulkan, and its cards.
struct Vulkan {
    instance: ash::Instance,
    cards: Vec<Card>,
    // Dropped last: the functions above are in it.
    entry: ash::Entry,
}

/// A card, as Vulkan has it.
struct Card {
    raw: vk::PhysicalDevice,
    vendor: u32,
    name: String,
    /// Where it is, as Linux writes it.
    slot: Option<String>,
    /// The codecs with a decoder and the queue family it is in.
    decodes: Vec<(Codec, u32)>,
    /// The queue family that copies what was decoded.
    copies: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// The families that say whether a picture was damaged.
    reports: Vec<bool>,
}

/// Loaded once. A failure is not kept: it costs a file lookup.
fn vulkan() -> Result<&'static Vulkan> {
    static VULKAN: OnceLock<Vulkan> = OnceLock::new();
    static LOADING: Mutex<()> = Mutex::new(());
    let _loading = locked(&LOADING);
    if let Some(v) = VULKAN.get() {
        return Ok(v);
    }
    let loaded = Vulkan::load()?;
    Ok(VULKAN.get_or_init(|| loaded))
}

impl Vulkan {
    fn load() -> Result<Self> {
        // SAFETY: the loader's initialisers are its own.
        let entry = unsafe { ash::Entry::load() }
            .context("loading the Vulkan loader, libvulkan.so.1 (is libvulkan1 installed?)")?;
        let application = vk::ApplicationInfo::default()
            .application_name(c"rivet")
            .engine_name(c"rivet")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&application);
        // SAFETY: the structs are ash's, and live through the call.
        let instance = unsafe { entry.create_instance(&info, None) }
            .context("starting Vulkan (is the card's driver installed?)")?;
        // SAFETY: a live instance.
        let all = unsafe { instance.enumerate_physical_devices() };
        match all {
            Ok(all) => Ok(Self {
                cards: all.into_iter().map(|c| Card::of(&instance, c)).collect(),
                instance,
                entry,
            }),
            Err(e) => {
                // SAFETY: nothing else has it.
                unsafe { instance.destroy_instance(None) };
                Err(e).context("listing the cards that Vulkan knows")
            }
        }
    }
}

impl Card {
    fn of(instance: &ash::Instance, raw: vk::PhysicalDevice) -> Self {
        // SAFETY: a card of this instance, here and below.
        let extensions = unsafe { instance.enumerate_device_extension_properties(raw) };
        let extensions = extensions.unwrap_or_default();
        let has = |name| {
            let same = |e: &vk::ExtensionProperties| e.extension_name_as_c_str() == Ok(name);
            extensions.iter().any(same)
        };
        let located = has(ash::ext::pci_bus_info::NAME);
        let mut at = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut about = vk::PhysicalDeviceProperties2::default();
        if located {
            about = about.push_next(&mut at);
        }
        // SAFETY: as above; the chain is of structs that the card's driver knows.
        unsafe { instance.get_physical_device_properties2(raw, &mut about) };
        let of = about.properties;
        let slot = located.then(|| {
            format!(
                "{:04x}:{:02x}:{:02x}.{:x}",
                at.pci_domain, at.pci_bus, at.pci_device, at.pci_function
            )
        });
        let name = of.device_name_as_c_str().unwrap_or(c"a card");
        let name = name.to_string_lossy().into_owned();

        // SAFETY: as above.
        let count = unsafe { instance.get_physical_device_queue_family_properties2_len(raw) };
        let video = [
            ash::khr::video_queue::NAME,
            ash::khr::video_decode_queue::NAME,
            ash::khr::synchronization2::NAME,
        ];
        let video = of.api_version >= vk::API_VERSION_1_2 && video.into_iter().all(has);
        let mut codecs = vec![vk::QueueFamilyVideoPropertiesKHR::default(); count];
        let mut status = vec![vk::QueueFamilyQueryResultStatusPropertiesKHR::default(); count];
        let mut families: Vec<_> = codecs
            .iter_mut()
            .zip(&mut status)
            .map(|(c, s)| {
                let family = vk::QueueFamilyProperties2::default();
                if video {
                    family.push_next(c).push_next(s)
                } else {
                    family
                }
            })
            .collect();
        // SAFETY: as above.
        unsafe { instance.get_physical_device_queue_family_properties2(raw, &mut families) };
        let flags: Vec<_> = families
            .iter()
            .map(|f| f.queue_family_properties.queue_flags)
            .collect();
        drop(families);
        let copies = (0u32..)
            .zip(&flags)
            .filter(|(_, f)| f.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .min_by_key(|(_, f)| f.contains(vk::QueueFlags::GRAPHICS))
            .map_or(0, |(i, _)| i);
        let decodes = [Codec::H264, Codec::Hevc].into_iter().filter_map(|codec| {
            let takes = |&(i, f): &(usize, &vk::QueueFlags)| {
                video
                    && has(codec.extension())
                    && f.contains(vk::QueueFlags::VIDEO_DECODE_KHR)
                    && codecs[i].video_codec_operations.contains(codec.operation())
            };
            let family = flags.iter().enumerate().find(takes)?.0;
            Some((codec, family as u32))
        });
        let decodes = decodes.collect();
        Self {
            raw,
            vendor: of.vendor_id,
            name,
            slot,
            decodes,
            copies,
            // SAFETY: as above.
            memory: unsafe { instance.get_physical_device_memory_properties(raw) },
            reports: (status.iter())
                .map(|s| s.query_result_status_support == vk::TRUE)
                .collect(),
        }
    }

    fn family(&self, codec: Codec) -> Option<u32> {
        let has = self.decodes.iter().find(|(c, _)| *c == codec);
        has.map(|&(_, family)| family)
    }
}

/// The card that decodes `codec`: by its slot, or for want of one by its place
/// among its vendor's.
fn card(gpu: &GpuDevice, codec: Codec) -> Result<(&'static Vulkan, &'static Card)> {
    let vulkan = vulkan()?;
    let pci = &gpu.host_pci_address;
    let (vendor, who, hint) = match gpu.vendor {
        GpuVendor::Nvidia => (0x10DE, "NVIDIA", ""),
        GpuVendor::Amd => (
            0x1002,
            "AMD",
            " (does RADV_PERFTEST=video_decode need to be set?)",
        ),
        GpuVendor::Intel => (0x8086, "Intel", ""),
        #[allow(unreachable_patterns, reason = "if there are more one day")]
        _ => (0, "this", ""),
    };
    let ours = vulkan.cards.iter().filter(|c| c.vendor == vendor);
    let here = |(i, c): &(u32, &'static Card)| match &c.slot {
        Some(at) if !pci.is_empty() => gpu::cards::same_slot(at, pci),
        _ => *i == gpu.vendor_index,
    };
    // A card may be there more than once, for each of its drivers.
    let found: Vec<_> = (0u32..).zip(ours).filter(here).map(|(_, c)| c).collect();
    if let Some(card) = found.iter().find(|c| c.family(codec).is_some()) {
        return Ok((vulkan, card));
    }
    match found.first() {
        Some(card) => anyhow::bail!(
            "Vulkan's driver of the {} has no {} decoder{hint}",
            card.name,
            codec.name()
        ),
        None => anyhow::bail!(
            "Vulkan does not know the {who} GPU at {pci} (is its driver installed, and may this \
             process open /dev/dri/renderD*?)"
        ),
    }
}

/// Whether a card has a decoder for `codec`.
///
/// # Errors
///
/// Why it has none.
pub fn supports(gpu: &GpuDevice, codec: Codec) -> Result<()> {
    card(gpu, codec).map(drop)
}

/// A card's own decoder, for one stream of `codec`.
///
/// # Errors
///
/// If the card has none, or it cannot be opened.
pub fn open(gpu: &GpuDevice, codec: Codec) -> Result<Box<dyn FixedFunction>> {
    let (vulkan, card) = card(gpu, codec)?;
    tracing::debug!(card = %card.name, codec = codec.name(), "Vulkan Video decoder");
    let decoder = session::Decoder::on(vulkan, card, codec);
    let decoder = decoder.with_context(|| format!("opening the {}", card.name))?;
    Ok(Box::new(decoder))
}
